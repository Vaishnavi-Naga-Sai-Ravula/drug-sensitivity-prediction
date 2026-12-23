"""Executable methods and limitation-solving extensions from all 5 reference research papers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, mannwhitneyu, pearsonr, rankdata, spearmanr

from .research_workflows import expression_upload


def compare_pathway_scores(expression_raw, gmt_raw):
    """Compare 4 pathway scoring methods across Wang et al. (2019) & PASO (2025):
    DiffRank, Pathway Z-Score, PLAGE (SVD PC1), and Mann-Whitney U + Rank-Biserial + BH-FDR.
    """
    frame = expression_upload(expression_raw)
    if not gmt_raw or len(gmt_raw) > 20_000_000:
        raise ValueError("Supply a GMT file of at most 20 MB.")
    pathways = {}
    for line in gmt_raw.decode("utf-8-sig").splitlines():
        fields = line.split("\t")
        if len(fields) < 3 or not fields[0].strip() or fields[0] in pathways:
            raise ValueError("GMT requires unique pathway names, descriptions and member genes.")
        pathways[fields[0]] = set(fields[2:])
    if len(pathways) > 2000:
        raise ValueError("Compare at most 2,000 pathways per run.")

    values = frame.to_numpy(dtype=float)
    ranks = rankdata(-values, axis=0, method="average")
    # Standardized per-gene expression across samples (for Wang et al. Pathway Z-score & PLAGE)
    gene_mean = values.mean(axis=1, keepdims=True)
    gene_sd = values.std(axis=1, keepdims=True)
    gene_z = np.where(gene_sd > 1e-12, (values - gene_mean) / np.where(gene_sd > 1e-12, gene_sd, 1.0), 0.0)
    # Within-sample standardized expression fallback when only 1 sample is uploaded
    samp_mean = values.mean(axis=0, keepdims=True)
    samp_sd = np.where(values.std(axis=0, keepdims=True) > 1e-12, values.std(axis=0, keepdims=True), 1.0)
    within_z = (values - samp_mean) / samp_sd

    records = []
    for name, genes in pathways.items():
        inside = frame.index.isin(genes)
        k_in = int(inside.sum())
        k_out = int((~inside).sum())
        if k_in < 5 or k_out < 5:
            continue
        # PLAGE (Tomfohr et al. / Wang et al.): first right singular vector of pathway gene matrix
        if values.shape[1] >= 2:
            sub_z = gene_z[inside, :]
            try:
                _, _, vt = np.linalg.svd(sub_z, full_matrices=False)
                plage_scores = vt[0]
                if np.corrcoef(plage_scores, sub_z.mean(axis=0))[0, 1] < 0:
                    plage_scores = -plage_scores
            except np.linalg.LinAlgError:
                plage_scores = sub_z.mean(axis=0)
            z_scores = sub_z.sum(axis=0) / np.sqrt(k_in)
        else:
            z_scores = within_z[inside, :].sum(axis=0) / np.sqrt(k_in)
            plage_scores = within_z[inside, :].mean(axis=0)

        for index, sample in enumerate(frame.columns):
            members, outside = values[inside, index], values[~inside, index]
            statistic = mannwhitneyu(members, outside, alternative="two-sided", method="asymptotic")
            records.append(
                {
                    "pathway": name,
                    "sample": sample,
                    "member_genes": k_in,
                    "nonmember_genes": k_out,
                    "diffrank": float(ranks[inside, index].mean() - ranks[~inside, index].mean()),
                    "pathway_zscore": float(z_scores[index]),
                    "plage_svd_score": float(plage_scores[index]),
                    "mann_whitney_u": float(statistic.statistic),
                    "mann_whitney_p": float(statistic.pvalue),
                    "rank_biserial": float(2 * statistic.statistic / (len(members) * len(outside)) - 1),
                }
            )
    if not records:
        raise ValueError("Each eligible pathway needs at least five measured member and nonmember genes.")
    result = pd.DataFrame(records)
    result["mann_whitney_fdr"] = 1.0
    for _, rows in result.groupby("sample"):
        indices = rows.sort_values("mann_whitney_p").index
        p = result.loc[indices, "mann_whitney_p"].to_numpy()
        result.loc[indices, "mann_whitney_fdr"] = np.minimum(
            1, np.minimum.accumulate((p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        )
    return result


def pathway_mutation_gtest(altered_genes: set[str] | list[str], pathways: dict[str, set[str]], universe_size: int = 20000) -> pd.DataFrame:
    """PASO (Wu et al., 2025) log-likelihood G-test for mutation/CNV enrichment across pathways."""
    altered = {str(g).strip().upper() for g in altered_genes if str(g).strip()}
    if not altered:
        raise ValueError("Provide at least one altered gene symbol for the PASO G-test.")
    n_total = max(int(universe_size), len(altered) + 50)
    rows = []
    for pname, raw_genes in pathways.items():
        pset = {str(g).strip().upper() for g in raw_genes if str(g).strip()}
        if not pset:
            continue
        a = len(altered & pset)
        b = max(0, len(pset) - a)
        c = max(0, len(altered) - a)
        d = max(0, n_total - a - b - c)
        obs = np.array([[a, b], [c, d]], dtype=float)
        row_s = obs.sum(axis=1, keepdims=True)
        col_s = obs.sum(axis=0, keepdims=True)
        exp = (row_s @ col_s) / max(obs.sum(), 1.0)
        mask = (obs > 0) & (exp > 0)
        g_stat = float(2.0 * np.sum(obs[mask] * np.log(obs[mask] / exp[mask])))
        pval = float(chi2.sf(max(g_stat, 0.0), df=1))
        rows.append(
            {
                "pathway": pname,
                "altered_in_pathway": a,
                "pathway_size": len(pset),
                "g_statistic": g_stat,
                "p_value": pval,
                "enrichment_ratio": float((a / max(len(pset), 1)) / max(len(altered) / n_total, 1e-12)),
            }
        )
    if not rows:
        raise ValueError("No valid pathways supplied for PASO G-test.")
    df = pd.DataFrame(rows).sort_values("p_value", ascending=True).reset_index(drop=True)
    p = df["p_value"].to_numpy()
    df["bh_fdr"] = np.minimum(1.0, np.minimum.accumulate((p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return df


def scale_bridge_conversion(neglog10_ic50: float) -> dict[str, float]:
    """Unified response scale converter bridging PathDSP (-log10 IC50), PASO (ln IC50), and uM concentration."""
    y = float(neglog10_ic50)
    ic50_um = float(10.0 ** (-np.clip(y, -20, 20)))
    ln_ic50 = float(-y * np.log(10.0))
    return {
        "pathdsp_neglog10_ic50": y,
        "paso_ln_ic50": ln_ic50,
        "ic50_uM": ic50_um,
        "ic50_nM": ic50_um * 1000.0,
    }


def compare_ig_vs_shap(ig_table: pd.DataFrame, shap_frame: pd.DataFrame) -> dict[str, float]:
    """Cross-method explainability audit (DeepCCDS IG vs PathDSP SHAP) to verify attribution consistency."""
    merged = ig_table[["feature", "integrated_gradients"]].merge(
        shap_frame[["feature", "shap_value"]], on="feature", how="inner"
    )
    if len(merged) < 5:
        raise ValueError("At least 5 shared features are required to compare IG and SHAP.")
    ig_v = merged["integrated_gradients"].to_numpy(float)
    sh_v = merged["shap_value"].to_numpy(float)
    pcc = float(pearsonr(ig_v, sh_v).statistic) if np.std(ig_v) > 0 and np.std(sh_v) > 0 else 0.0
    rho = float(spearmanr(ig_v, sh_v).statistic) if np.std(ig_v) > 0 and np.std(sh_v) > 0 else 0.0
    top20_ig = set(merged.assign(a=np.abs(ig_v)).nlargest(20, "a")["feature"])
    top20_sh = set(merged.assign(a=np.abs(sh_v)).nlargest(20, "a")["feature"])
    return {
        "shared_features": int(len(merged)),
        "pearson_r": pcc,
        "spearman_rho": rho,
        "top20_overlap_count": int(len(top20_ig & top20_sh)),
    }


def integrated_gradients(model, scaled, feature_names, *, target_scale=1.0, steps=256):
    """Gauss-Legendre integration from the standardized zero reference (DeepCCDS, Wu et al., 2025)."""
    import copy
    import torch

    values = np.asarray(scaled, dtype=np.float32).reshape(1, -1)
    if values.shape[1] != len(feature_names) or not np.isfinite(values).all():
        raise ValueError("Feature names must match one finite scaled feature vector.")
    if not 16 <= steps <= 1024 or not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("Use 16–1,024 integration points and a positive response scale.")
    network = copy.deepcopy(model).cpu().eval()
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    total = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, steps, 32):
        alpha = torch.tensor((nodes[start : start + 32] + 1) / 2, dtype=torch.float32)[:, None]
        inputs = (alpha * torch.from_numpy(values)).requires_grad_(True)
        gradients = torch.autograd.grad(network(inputs).sum(), inputs)[0].detach().numpy()
        total += (gradients * (weights[start : start + 32] / 2)[:, None]).sum(axis=0)
    contributions = values[0] * total * target_scale
    with torch.no_grad():
        difference = (
            float((network(torch.from_numpy(values)) - network(torch.zeros_like(torch.from_numpy(values)))).item())
            * target_scale
        )
    table = pd.DataFrame(
        {
            "feature": feature_names,
            "integrated_gradients": contributions,
            "absolute_contribution": np.abs(contributions),
        }
    )
    table["ic50_direction"] = np.where(
        contributions > 0,
        "Lower estimated IC50",
        np.where(contributions < 0, "Higher estimated IC50", "Zero"),
    )
    diagnostics = {
        "integration_points": steps,
        "baseline": "Standardized zero feature vector",
        "prediction_minus_baseline": difference,
        "attribution_sum": float(contributions.sum()),
        "completeness_residual": difference - float(contributions.sum()),
    }
    return table.sort_values("absolute_contribution", ascending=False), diagnostics
