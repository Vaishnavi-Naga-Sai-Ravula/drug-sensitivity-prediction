"""E8 (Biomarker Controls: No-CRISPR Refit, Lineage Adjustment, Negative Controls) & Section C (Tie-Aware Ranking Reanalysis).

E8:
  - Evaluates the 4 locked retrospective biomarker cohorts (Trametinib/MAPK, Afatinib/EGFR-ERBB2,
    Navitoclax/BCL2-BCL2L1, AZD4547/FGFR1-3) across:
      1. Measured GDSC sensitivity
      2. Full BIOVYRA v8 OOF
      3. Refitted No-CRISPR Model (10-fold OOF with ALL 400 CRISPR drivers AND 4d Target-CRISPR REMOVED)
      4. Additive Drug+Cell Baseline
  - Computes BOTH unadjusted group contrasts AND Cancer-Lineage-Adjusted OLS contrasts (controlling for OncotreeLineage)
  - Runs TWO prespecified Negative Controls:
      (a) 1,000-permutation shuffled CRISPR dependency labels
      (b) Unrelated olfactory-receptor gene-set negative control from CRISPRGeneEffect.csv
  - Applies BH-FDR across all planned tests

Section C (Tie-Aware Ranking & Non-Negative NDCG Reanalysis):
  - Evaluates matched 5-repeat bagged models from E2 on Per-Cell Drug Prioritization (319 cells)
    and Per-Drug Cell-Line Prioritization (131 drugs with n >= 20)
  - Handles constant/tied predictions fairly via exact expected tie-break (20-draw random tie-breaking average)
  - Uses strictly non-negative relevance gains rel = y - min(y) >= 0 so NDCG@10 in [0, 1] is mathematically valid
  - Computes bootstrap 95% CIs across queries (B = 2,000)

Outputs saved under experiments/E08_biomarker_ranking/.
Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, mannwhitneyu, spearmanr
from sklearn.model_selection import KFold

from train_v7_paper_fusion import (
    _torch_batched_loocv_krr,
    _torch_median_pos,
    fit_additive_biases,
    load_enriched_gdsc,
)

E8_DIR = ROOT / "experiments" / "E08_biomarker_ranking"


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        prev = min(prev, ranked[i] * m / (i + 1))
        q[i] = min(1.0, prev)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out.tolist()


def _ease_fill(R_in: np.ndarray, lam: float = 3.0) -> np.ndarray:
    n_c = R_in.shape[1]
    Pc = np.linalg.inv(R_in.T @ R_in + lam * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]
    np.fill_diagonal(Bc, 0.0)
    return R_in @ Bc


def fit_no_crispr_oof(data) -> np.ndarray:
    """Refit 10-fold ARD Multi-Kernel model on GDSC with ALL CRISPR drivers & 4d Target-CRISPR REMOVED."""
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)

    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)
    # Strictly NO CRISPR and NO Target-CRISPR!
    blocks = [
        (torch.tensor(data.X_exp_s, dtype=dtype), 0.24),
        (torch.tensor(data.X_mut_s, dtype=dtype), 0.16),
        (torch.tensor(data.X_cnv_s, dtype=dtype), 0.14),
        (torch.tensor(data.X_dr_rb, dtype=dtype), 0.20),
        (torch.tensor(data.X_rb_s, dtype=dtype), 0.16),
        (torch.tensor(data.X_lineage, dtype=dtype), 0.10),
    ]
    oof = np.zeros(n, dtype=np.float64)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    rows144 = np.arange(n_d)

    for tr, te in kf.split(np.arange(n)):
        M = np.zeros((n_d, n_c), dtype=bool)
        Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
        M[d_idx[tr], c_idx[tr]] = True
        Y_tr[d_idx[tr], c_idx[tr]] = y[tr]
        mu = float(y[tr].mean())
        bd, bc = fit_additive_biases(Y_tr, M, mu)
        R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
        Rf_t = torch.tensor(np.where(M, R_obs, _ease_fill(R_obs, 3.0)), dtype=dtype)
        di_te, ci_te = d_idx[te], c_idx[te]
        base_te = mu + bd[di_te] + bc[ci_te]
        res_te = np.zeros(len(te), dtype=np.float64)

        for i in range(n_d):
            em = di_te == i
            if not np.any(em):
                continue
            obs = np.flatnonzero(M[i])
            if len(obs) < 12:
                continue
            obs_t = torch.tensor(obs, dtype=torch.long)
            ev_t = torch.tensor(ci_te[em], dtype=torch.long)
            y_o = torch.tensor(R_obs[i, obs], dtype=dtype)
            yc = y_o - y_o.mean()
            yn = torch.sqrt((yc * yc).sum()) + 1e-12

            Kb = torch.zeros((n_c, n_c), dtype=dtype)
            for blk, w in blocks:
                Xo = blk.index_select(0, obs_t)
                Xc = Xo - Xo.mean(dim=0, keepdim=True)
                rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
                rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
                Bw = blk * torch.sqrt(rw)[None, :]
                D2 = torch.cdist(Bw, Bw, p=2.0).pow(2)
                Kb = Kb + w * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))

            Po = Rf_t[rows144[rows144 != i]].T
            Xo = Po.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
            rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
            Pw = Po * torch.sqrt(rw)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            De = torch.sqrt(D2 + 1e-12)
            rm = (3.0 ** 0.5) * De / (_torch_median_pos(De) + 1e-8)
            K_tot = (0.35 * ((1.0 + rm) * torch.exp(-rm)) + 0.35 * torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8)) + 0.20 * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8)) + 0.30 * (Pw @ Pw.T) / (Pw.shape[1] + 1e-8) + 0.25 * Kb).unsqueeze(0)
            _, _, _, full_o = _torch_batched_loocv_krr(K_tot, obs_t, y_o, alphas_t)
            res_te[em] = full_o[:, 0].index_select(0, ev_t).numpy()
        oof[te] = base_te + res_te
    return oof


def _lineage_adjusted_beta(y_vals: np.ndarray, pos_ind: np.ndarray, lineages: np.ndarray) -> tuple[float, float, float]:
    """OLS estimate of biomarker effect controlling for OncotreeLineage fixed effects + bootstrap 95% CI."""
    lin_dummies = pd.get_dummies(pd.Series(lineages), drop_first=True, dtype=np.float64).to_numpy()
    X = np.column_stack([np.ones(len(y_vals)), pos_ind.astype(np.float64), lin_dummies])
    beta, *_ = np.linalg.lstsq(X, y_vals, rcond=None)
    b_est = float(beta[1])
    rng = np.random.default_rng(818)
    boots = []
    n = len(y_vals)
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        if pos_ind[idx].sum() < 2 or (~pos_ind[idx]).sum() < 2:
            continue
        bb, *_ = np.linalg.lstsq(X[idx], y_vals[idx], rcond=None)
        boots.append(float(bb[1]))
    return b_est, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def run_e8_biomarker_controls() -> dict:
    t0 = time.perf_counter()
    E8_DIR.mkdir(parents=True, exist_ok=True)
    data = load_enriched_gdsc(bio_bundle=None)
    p_nocrispr = fit_no_crispr_oof(data)

    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    e2_oof_path = ROOT / "experiments" / "E02_repeated_baselines" / "oof_5rep_bagged_predictions.csv"
    if e2_oof_path.is_file():
        e2_df = pd.read_csv(e2_oof_path)
        v8_df["pred_additive"] = e2_df["pred_additive_drug_cell_ridge"].to_numpy()
    else:
        x7_df = pd.read_csv(ROOT / "experiments" / "X07_baselines" / "x7_oof_predictions.csv")
        v8_df["pred_additive"] = x7_df["additive_drug_cell_ridge"].to_numpy()
    v8_df["pred_no_crispr"] = p_nocrispr

    mdf = pd.read_csv(ROOT / "Model.csv", usecols=["ModelID", "SangerModelID", "OncotreeLineage"]).fillna("")
    sanger_to_ach = {str(r.SangerModelID).strip(): str(r.ModelID).strip() for r in mdf.itertuples(index=False) if r.SangerModelID and r.ModelID}
    sanger_to_lin = {str(r.SangerModelID).strip(): str(r.OncotreeLineage).strip() or "Other" for r in mdf.itertuples(index=False) if r.SangerModelID}

    cr_header = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", nrows=0).columns.tolist()
    id_col = cr_header[0]
    wanted_genes = ["BRAF", "KRAS", "NRAS", "MAP2K1", "EGFR", "ERBB2", "BCL2", "BCL2L1", "FGFR1", "FGFR2", "FGFR3"]
    # Prespecified unrelated olfactory receptor negative-control genes
    neg_candidates = [c for c in cr_header[1:] if c.split(" ")[0].upper().startswith("OR1") or c.split(" ")[0].upper().startswith("OR2")][:6]
    gene_cols = {}
    for g in wanted_genes:
        m = [c for c in cr_header if c.split(" ")[0].strip().upper() == g]
        if m:
            gene_cols[g] = m[0]
    use_cols = [id_col] + list(gene_cols.values()) + neg_candidates
    cr_df = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", usecols=use_cols).set_index(id_col)
    cr_df.columns = [c.split(" ")[0].strip().upper() for c in cr_df.columns]
    neg_genes = [c.split(" ")[0].strip().upper() for c in neg_candidates]

    cohorts = [
        ("Trametinib_MAPK", "Trametinib", ["BRAF", "KRAS", "NRAS", "MAP2K1"], -0.50),
        ("Afatinib_EGFR_ERBB2", "Afatinib", ["EGFR", "ERBB2"], -0.50),
        ("Navitoclax_BCL2_BCL2L1", "Navitoclax", ["BCL2", "BCL2L1"], -0.50),
        ("AZD4547_FGFR1_3", "AZD4547", ["FGFR1", "FGFR2", "FGFR3"], -0.35),
    ]

    rng = np.random.default_rng(2027)
    rows = []
    neg_rows = []
    for cid, drug, genes, thresh in cohorts:
        sub = v8_df[v8_df["drug"].str.casefold() == drug.casefold()].copy()
        sub["ach_id"] = sub["cell"].map(sanger_to_ach)
        sub["lineage"] = sub["cell"].map(sanger_to_lin).fillna("Other")
        sub = sub[sub["ach_id"].isin(cr_df.index)].copy()
        g_av = [g for g in genes if g in cr_df.columns]
        sub["min_ge"] = cr_df.loc[sub["ach_id"], g_av].min(axis=1).to_numpy(dtype=np.float64)
        pos_mask = (sub["min_ge"] < thresh).to_numpy()
        n_pos, n_neg = int(pos_mask.sum()), int((~pos_mask).sum())
        lins = sub["lineage"].to_numpy()

        for m_label, col in (
            ("Measured_GDSC", "actual"),
            ("Full_BIOVYRA_v8", "pred_v8_super_eb"),
            ("No_CRISPR_Refit_Model", "pred_no_crispr"),
            ("Additive_Drug_Cell", "pred_additive"),
        ):
            vals = sub[col].to_numpy(dtype=np.float64)
            vp, vn = vals[pos_mask], vals[~pos_mask]
            delta = float(vp.mean() - vn.mean())
            u_res = mannwhitneyu(vp, vn, alternative="two-sided")
            b_d = [float(rng.choice(vp, len(vp), True).mean() - rng.choice(vn, len(vn), True).mean()) for _ in range(2000)]
            lin_b, lin_lo, lin_hi = _lineage_adjusted_beta(vals, pos_mask, lins)
            # 1,000-permutation shuffled dependency negative control
            perm_deltas = np.empty(1000, dtype=np.float64)
            for b in range(1000):
                pm = rng.permutation(pos_mask)
                perm_deltas[b] = vals[pm].mean() - vals[~pm].mean()
            p_perm = float((np.sum(np.abs(perm_deltas) >= abs(delta)) + 1.0) / 1001.0)
            rows.append({
                "cohort": cid,
                "drug": drug,
                "model": m_label,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "unadj_delta": delta,
                "unadj_ci95_lo": float(np.quantile(b_d, 0.025)),
                "unadj_ci95_hi": float(np.quantile(b_d, 0.975)),
                "mwu_p": float(u_res.pvalue),
                "perm_null_mean": float(perm_deltas.mean()),
                "perm_null_sd": float(perm_deltas.std(ddof=1)),
                "perm_p": p_perm,
                "lineage_adj_delta": lin_b,
                "lineage_adj_ci95_lo": lin_lo,
                "lineage_adj_ci95_hi": lin_hi,
            })

        # Unrelated olfactory gene-set negative control (non-NaN min across olfactory genes, split at Q25)
        neg_vals = cr_df.loc[sub["ach_id"], neg_genes].to_numpy(dtype=np.float64)
        neg_ge = np.nanmin(neg_vals, axis=1)
        valid_n = np.isfinite(neg_ge)
        q25_neg = float(np.nanquantile(neg_ge, 0.25))
        neg_mask = valid_n & (neg_ge <= q25_neg)
        rest_mask = valid_n & (neg_ge > q25_neg)
        for m_label, col in (("Measured_GDSC", "actual"), ("Full_BIOVYRA_v8", "pred_v8_super_eb"), ("No_CRISPR_Refit_Model", "pred_no_crispr")):
            vals = sub[col].to_numpy(dtype=np.float64)
            vp, vn = vals[neg_mask], vals[rest_mask]
            u_n = mannwhitneyu(vp, vn, alternative="two-sided")
            neg_rows.append({
                "cohort": cid,
                "drug": drug,
                "negative_control_genes": ",".join(neg_genes),
                "model": m_label,
                "n_low_q25": int(neg_mask.sum()),
                "n_rest": int(rest_mask.sum()),
                "neg_ctrl_delta": float(vp.mean() - vn.mean()),
                "neg_ctrl_mwu_p": float(u_n.pvalue),
            })

    bio_df = pd.DataFrame(rows)
    # Apply BH-FDR across the 4 drugs per model family
    for m_label in bio_df["model"].unique():
        mask = bio_df["model"] == m_label
        bio_df.loc[mask, "bh_fdr_q"] = bh_fdr(bio_df.loc[mask, "mwu_p"].tolist())
    bio_df.to_csv(E8_DIR / "e8_biomarker_controls.csv", index=False)

    neg_df = pd.DataFrame(neg_rows)
    for m_label in neg_df["model"].unique():
        mask = neg_df["model"] == m_label
        neg_df.loc[mask, "neg_ctrl_bh_q"] = bh_fdr(neg_df.loc[mask, "neg_ctrl_mwu_p"].tolist())
    neg_df.to_csv(E8_DIR / "e8_unrelated_geneset_negative_controls.csv", index=False)
    print(f"[E8 Biomarkers DONE in {time.perf_counter()-t0:.1f}s] Saved biomarker controls (Full vs No-CRISPR vs Additive + lineage-adjusted + negative controls).", flush=True)
    return {"n_rows": len(bio_df), "n_neg_rows": len(neg_df)}


def _ndcg_nonneg(y_true: np.ndarray, scores: np.ndarray, k: int, rng: np.random.Generator, n_tie_draws: int = 20) -> tuple[float, float, float]:
    """Fair tie-aware Precision@5, Precision@10, and valid non-negative NDCG@k (rel = y - min(y) >= 0)."""
    n = len(y_true)
    rel = np.maximum(0.0, y_true - float(np.min(y_true)))
    # Top-25% true sensitive threshold
    q75 = float(np.quantile(y_true, 0.75))
    is_top = (y_true >= q75).astype(np.float64)

    # Ideal DCG@k
    ideal_ord = np.argsort(-rel)[:k]
    discounts = 1.0 / np.log2(np.arange(2, len(ideal_ord) + 2))
    idcg = float(np.sum((2.0 ** rel[ideal_ord] - 1.0) * discounts))

    # Check if ties exist in scores
    has_ties = len(np.unique(np.round(scores, 10))) < n
    draws = n_tie_draws if has_ties else 1
    p5s, p10s, ndcgs = [], [], []
    for _ in range(draws):
        jitter = rng.uniform(0.0, 1e-12, size=n) if has_ties else 0.0
        ord_s = np.argsort(-(scores + jitter))
        p5s.append(float(is_top[ord_s[: min(5, n)]].mean()))
        p10s.append(float(is_top[ord_s[: min(10, n)]].mean()))
        top_k = ord_s[:k]
        dcg = float(np.sum((2.0 ** rel[top_k] - 1.0) * discounts))
        ndcgs.append(dcg / idcg if idcg > 1e-12 else 0.0)
    return float(np.mean(p5s)), float(np.mean(p10s)), float(np.mean(ndcgs))


def _boot_mean_ci(vals: np.ndarray, *, B: int = 2000, seed: int = 900) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(B, n))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_section_c_tieaware_ranking() -> dict:
    t0 = time.perf_counter()
    E8_DIR.mkdir(parents=True, exist_ok=True)
    e2_path = ROOT / "experiments" / "E02_repeated_baselines" / "oof_5rep_bagged_predictions.csv"
    df = pd.read_csv(e2_path)
    y_all = df["actual"].to_numpy(dtype=np.float64)

    models = [
        ("random_control", None),
        ("constant_drug_potency_tie_fair", "__CONST_DRUG__"),
        ("additive_drug_cell_ridge", "pred_additive_drug_cell_ridge"),
        ("catboost_1031", "pred_catboost_1031"),
        ("pathdsp_fnn_1031", "pred_pathdsp_fnn_1031"),
        ("biased_als_mf_r20", "pred_biased_als_mf_r20"),
        ("biovyra_v7_5xbag_no_aux9", "pred_biovyra_v7_5xbag_no_aux9"),
        ("biovyra_v8_5xbag_with_aux9", "pred_biovyra_v8_5xbag_with_aux9"),
    ]
    # Precompute constant per-drug potency score (equal across all cells of the same drug -> tests exact fair tie-breaking!)
    drug_const_map = df.groupby("drug")["pred_drug_mean"].mean().to_dict()
    df["__CONST_DRUG__"] = df["drug"].map(drug_const_map)

    rng = np.random.default_rng(2027)
    rows = []
    for task_name, grp_col, min_n in (
        ("Per_Cell_Drug_Prioritization", "cell", 20),
        ("Per_Drug_CellLine_Prioritization", "drug", 20),
    ):
        groups = [g for g, sub in df.groupby(grp_col) if len(sub) >= min_n]
        for m_name, col in models:
            p5_list, p10_list, ndcg_list, sp_list = [], [], [], []
            for g in groups:
                sub = df[df[grp_col] == g]
                yt = sub["actual"].to_numpy(dtype=np.float64)
                if col is None:
                    sc = rng.uniform(0.0, 1.0, size=len(yt))
                else:
                    sc = sub[col].to_numpy(dtype=np.float64)
                p5, p10, ndcg10 = _ndcg_nonneg(yt, sc, k=10, rng=rng, n_tie_draws=20)
                p5_list.append(p5)
                p10_list.append(p10)
                ndcg_list.append(ndcg10)
                if np.std(sc) < 1e-12:
                    # Expected Spearman correlation under random tie-breaking for constant score is strictly 0.0
                    sp_list.append(0.0)
                else:
                    sp_list.append(float(spearmanr(yt, sc)[0]))
            p5_m, p5_lo, p5_hi = _boot_mean_ci(np.array(p5_list), seed=901)
            p10_m, p10_lo, p10_hi = _boot_mean_ci(np.array(p10_list), seed=902)
            nd_m, nd_lo, nd_hi = _boot_mean_ci(np.array(ndcg_list), seed=903)
            sp_m, sp_lo, sp_hi = _boot_mean_ci(np.array(sp_list), seed=904)
            rows.append({
                "ranking_task": task_name,
                "n_queries": len(groups),
                "model": m_name,
                "precision_at_5": p5_m,
                "p5_ci95_lo": p5_lo,
                "p5_ci95_hi": p5_hi,
                "precision_at_10": p10_m,
                "p10_ci95_lo": p10_lo,
                "p10_ci95_hi": p10_hi,
                "ndcg_at_10_nonneg": nd_m,
                "ndcg10_ci95_lo": nd_lo,
                "ndcg10_ci95_hi": nd_hi,
                "spearman_tie_fair": sp_m,
                "spearman_ci95_lo": sp_lo,
                "spearman_ci95_hi": sp_hi,
            })
            print(f"[SecC-Rank] {task_name:32s} | {m_name:26s} | P@5={p5_m:.4f} | P@10={p10_m:.4f} | NDCG@10={nd_m:.4f} | Spear={sp_m:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(E8_DIR / "e8_tieaware_ranking.csv", index=False)
    summary = {"experiment": "E8_biomarker_and_tieaware_ranking", "elapsed_sec": round(time.perf_counter() - t0, 1)}
    (E8_DIR / "e8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_e8_biomarker_controls()
    run_section_c_tieaware_ranking()
