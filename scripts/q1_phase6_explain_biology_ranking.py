"""Q1 Revision Phase 6: X11 Attribution Fidelity & Sanity, X12 4 Pre-Registered Biomarker Cohorts,
X13 In Silico Drug-Ranking Validation, & X16 Exploratory Cross-Compound Residual Audit (C8 Withdrawal).

Saves auditable artifacts under:
  - experiments/X11_explain/
  - experiments/X12_biology/
  - experiments/X13_ranking/
  - experiments/X16_sister/

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, mannwhitneyu, pearsonr, spearmanr

from pathdsp.cell_context import annotation_catalogue
from pathdsp.data import build_dataset
from pathdsp.model import load_model_bundle, split_indices, standardize_transform

X11_DIR = ROOT / "experiments" / "X11_explain"
X12_DIR = ROOT / "experiments" / "X12_biology"
X13_DIR = ROOT / "experiments" / "X13_ranking"
X16_DIR = ROOT / "experiments" / "X16_sister"


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = min(1.0, val)
        prev = q[i]
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out.tolist()


def integrated_gradients_batch(
    model: torch.nn.Module,
    X: np.ndarray,
    baseline: np.ndarray,
    steps: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Integrated Gradients on serving FNN + completeness residuals."""
    model.eval()
    x_t = torch.from_numpy(X.astype(np.float32))
    b_t = torch.from_numpy(baseline.astype(np.float32))
    if b_t.ndim == 1:
        b_t = b_t.unsqueeze(0).expand_as(x_t)
    diff = x_t - b_t

    total_grad = torch.zeros_like(x_t)
    alphas = torch.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps)
    for alpha in alphas:
        inp = (b_t + alpha * diff).detach().requires_grad_(True)
        out = model(inp).sum()
        grad = torch.autograd.grad(out, inp)[0]
        total_grad += grad.detach()
    ig = (diff * (total_grad / float(steps))).cpu().numpy().astype(np.float64)

    with torch.no_grad():
        fx = model(x_t).squeeze(1).cpu().numpy().astype(np.float64)
        fb = model(b_t).squeeze(1).cpu().numpy().astype(np.float64)
    completeness_err = np.abs(ig.sum(axis=1) - (fx - fb))
    return ig, completeness_err


def run_x11_explainability() -> None:
    t0 = time.perf_counter()
    X11_DIR.mkdir(parents=True, exist_ok=True)
    gdsc = build_dataset("GDSC")
    model, meta = load_model_bundle(ROOT / "artifacts")
    tr_idx, te_idx = split_indices(gdsc.meta, test_size=0.20, seed=int(meta["split_seed"]), mode="pair")
    s_med = np.asarray(meta["imputation_medians"], dtype=np.float32)
    s_mean = np.asarray(meta["scaler_means"], dtype=np.float32)
    s_scale = np.asarray(meta["scaler_scales"], dtype=np.float32)
    X_tr_s = standardize_transform(gdsc.X[tr_idx], s_med, s_mean, s_scale)
    X_te_s = standardize_transform(gdsc.X[te_idx], s_med, s_mean, s_scale)

    # Stratified sample of 200 held-out test pairs across response quantiles
    y_te = gdsc.y[te_idx]
    order_y = np.argsort(y_te)
    pick_pos = np.linspace(0, len(te_idx) - 1, 200, dtype=np.int64)
    sample_idx = order_y[pick_pos]
    X_sub = X_te_s[sample_idx]
    n_s, n_f = X_sub.shape

    base_zero = np.zeros(n_f, dtype=np.float32)  # training mean in z-space
    base_med = np.median(X_tr_s, axis=0).astype(np.float32)
    rng = np.random.default_rng(2026)
    base_rand_avg = X_tr_s[rng.choice(len(X_tr_s), size=64, replace=False)].mean(axis=0).astype(np.float32)

    # 1. Exact IG + completeness
    ig_zero, comp_err = integrated_gradients_batch(model, X_sub, base_zero, steps=32)
    ig_med, _ = integrated_gradients_batch(model, X_sub, base_med, steps=32)
    ig_rand, _ = integrated_gradients_batch(model, X_sub, base_rand_avg, steps=32)

    # 2. Multi-baseline stability (Spearman r & Top-20 Jaccard)
    sp_zm, sp_zr, jac_zm, jac_zr = [], [], [], []
    for i in range(n_s):
        a0, am, ar = np.abs(ig_zero[i]), np.abs(ig_med[i]), np.abs(ig_rand[i])
        sp_zm.append(float(spearmanr(a0, am)[0]))
        sp_zr.append(float(spearmanr(a0, ar)[0]))
        t0_20 = set(np.argsort(a0)[-20:].tolist())
        tm_20 = set(np.argsort(am)[-20:].tolist())
        tr_20 = set(np.argsort(ar)[-20:].tolist())
        jac_zm.append(len(t0_20 & tm_20) / len(t0_20 | tm_20))
        jac_zr.append(len(t0_20 & tr_20) / len(t0_20 | tr_20))

    # 3. Top-k Perturbation Fidelity (Top-k vs Random-k vs Bottom-k masking)
    model.eval()
    with torch.no_grad():
        f_orig = model(torch.from_numpy(X_sub.astype(np.float32))).squeeze(1).cpu().numpy().astype(np.float64)

    pert_rows = []
    for k in (10, 25, 50, 100):
        X_top = X_sub.copy()
        X_bot = X_sub.copy()
        for i in range(n_s):
            ord_i = np.argsort(np.abs(ig_zero[i]))
            X_top[i, ord_i[-k:]] = 0.0
            X_bot[i, ord_i[:k]] = 0.0
        with torch.no_grad():
            f_top = model(torch.from_numpy(X_top.astype(np.float32))).squeeze(1).cpu().numpy()
            f_bot = model(torch.from_numpy(X_bot.astype(np.float32))).squeeze(1).cpu().numpy()
        # 5 random masks averaged
        rand_deltas = []
        for _ in range(5):
            X_rnd = X_sub.copy()
            for i in range(n_s):
                X_rnd[i, rng.choice(n_f, size=k, replace=False)] = 0.0
            with torch.no_grad():
                f_rnd = model(torch.from_numpy(X_rnd.astype(np.float32))).squeeze(1).cpu().numpy()
            rand_deltas.append(np.abs(f_orig - f_rnd))
        d_top = np.abs(f_orig - f_top)
        d_bot = np.abs(f_orig - f_bot)
        d_rnd = np.mean(rand_deltas, axis=0)
        p_val = float(mannwhitneyu(d_top, d_rnd, alternative="greater").pvalue)
        pert_rows.append({
            "k_features_masked": k,
            "top_k_mean_abs_delta": float(d_top.mean()),
            "top_k_median_abs_delta": float(np.median(d_top)),
            "random_k_mean_abs_delta": float(d_rnd.mean()),
            "bottom_k_mean_abs_delta": float(d_bot.mean()),
            "fidelity_ratio_top_over_random": float(d_top.mean() / max(d_rnd.mean(), 1e-8)),
            "mannwhitney_p_top_gt_random": p_val,
        })
    pert_df = pd.DataFrame(pert_rows)
    pert_df.to_csv(X11_DIR / "x11_perturbation_fidelity.csv", index=False)

    # 4. Adebayo-Style Weight-Randomization Sanity Checks
    sanity_rows = []
    # (a) Last-layer randomization
    m_last = copy.deepcopy(model)
    torch.manual_seed(999)
    linear_layers = [m for m in m_last.modules() if isinstance(m, torch.nn.Linear)]
    torch.nn.init.xavier_uniform_(linear_layers[-1].weight)
    torch.nn.init.zeros_(linear_layers[-1].bias)
    ig_last, _ = integrated_gradients_batch(m_last, X_sub, base_zero, steps=24)

    # (b) Full-network randomization
    m_full = copy.deepcopy(model)
    torch.manual_seed(1000)
    for m in m_full.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.zeros_(m.bias)
    ig_full, _ = integrated_gradients_batch(m_full, X_sub, base_zero, steps=24)

    for label, ig_r in (("Last_Layer_Randomized", ig_last), ("Full_Network_Randomized", ig_full)):
        rs_signed = [float(spearmanr(ig_zero[i], ig_r[i])[0]) for i in range(n_s)]
        rs_abs = [float(spearmanr(np.abs(ig_zero[i]), np.abs(ig_r[i]))[0]) for i in range(n_s)]
        sanity_rows.append({
            "sanity_test": label,
            "mean_signed_spearman_vs_trained": float(np.mean(rs_signed)),
            "median_signed_spearman_vs_trained": float(np.median(rs_signed)),
            "mean_abs_spearman_vs_trained": float(np.mean(rs_abs)),
            "median_abs_spearman_vs_trained": float(np.median(rs_abs)),
        })
    sanity_df = pd.DataFrame(sanity_rows)
    sanity_df.to_csv(X11_DIR / "x11_weight_randomization_sanity.csv", index=False)

    summary = {
        "n_stratified_heldout_pairs": n_s,
        "ig_steps": 32,
        "ig_completeness_mean_abs_err": float(comp_err.mean()),
        "ig_completeness_max_abs_err": float(comp_err.max()),
        "baseline_stability_zero_vs_median": {
            "spearman_median": float(np.median(sp_zm)),
            "spearman_mean": float(np.mean(sp_zm)),
            "top20_jaccard_mean": float(np.mean(jac_zm)),
        },
        "baseline_stability_zero_vs_random_avg": {
            "spearman_median": float(np.median(sp_zr)),
            "spearman_mean": float(np.mean(sp_zr)),
            "top20_jaccard_mean": float(np.mean(jac_zr)),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (X11_DIR / "x11_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[X11 DONE in {summary['elapsed_seconds']}s] IG completeness mean err={summary['ig_completeness_mean_abs_err']:.5f}; "
          f"top-10 fidelity ratio={pert_rows[0]['fidelity_ratio_top_over_random']:.2f}x; "
          f"full-random sanity signed Spearman={sanity_rows[1]['mean_signed_spearman_vs_trained']:.4f}.", flush=True)


def run_x12_biology() -> None:
    X12_DIR.mkdir(parents=True, exist_ok=True)
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")

    # Map SIDM -> ACH via Model.csv & load CRISPRGeneEffect.csv for exact pre-registered biomarker cohorts!
    mdf = pd.read_csv(ROOT / "Model.csv", usecols=["ModelID", "SangerModelID", "CellLineName", "OncotreeLineage"]).fillna("")
    sanger_to_ach = {str(r.SangerModelID).strip(): str(r.ModelID).strip() for r in mdf.itertuples(index=False) if r.SangerModelID and r.ModelID}
    sanger_to_name = {str(r.SangerModelID).strip(): str(r.CellLineName).strip() for r in mdf.itertuples(index=False) if r.SangerModelID}
    sanger_to_lin = {str(r.SangerModelID).strip(): str(r.OncotreeLineage).strip() for r in mdf.itertuples(index=False) if r.SangerModelID}

    # Read header of CRISPRGeneEffect.csv and pick exact target biomarker genes
    cr_header = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", nrows=0).columns.tolist()
    id_col = cr_header[0]
    wanted_genes = ["BRAF", "KRAS", "NRAS", "MAP2K1", "EGFR", "ERBB2", "BCL2", "BCL2L1", "FGFR1", "FGFR2", "FGFR3"]
    gene_col_map = {}
    for g in wanted_genes:
        matches = [c for c in cr_header if c.split(" ")[0].strip().upper() == g]
        if matches:
            gene_col_map[g] = matches[0]
    cr_df = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", usecols=[id_col] + list(gene_col_map.values()))
    cr_df = cr_df.set_index(id_col)
    cr_df.columns = [c.split(" ")[0].strip().upper() for c in cr_df.columns]

    # Pre-registered 4 drug-biomarker cohorts on held-out GDSC v8 OOF predictions
    cohorts = [
        {
            "cohort_id": "C1_Trametinib_MAPK_Dependency",
            "drug": "Trametinib",
            "biomarker_genes": ["BRAF", "KRAS", "NRAS", "MAP2K1"],
            "threshold_gene_effect": -0.50,
            "mechanism": "MEK1/2 inhibitor vs. MAPK driver (BRAF/KRAS/NRAS/MAP2K1) CRISPR dependency (< -0.5)",
        },
        {
            "cohort_id": "C2_Afatinib_EGFR_ERBB2_Dependency",
            "drug": "Afatinib",
            "biomarker_genes": ["EGFR", "ERBB2"],
            "threshold_gene_effect": -0.50,
            "mechanism": "Pan-ERBB inhibitor vs. EGFR/ERBB2 CRISPR dependency (< -0.5)",
        },
        {
            "cohort_id": "C3_Navitoclax_BCL2_BCL2L1_Dependency",
            "drug": "Navitoclax",
            "biomarker_genes": ["BCL2", "BCL2L1"],
            "threshold_gene_effect": -0.50,
            "mechanism": "BCL-2/BCL-XL inhibitor vs. BCL2/BCL2L1 CRISPR dependency (< -0.5)",
        },
        {
            "cohort_id": "C4_AZD4547_FGFR_Dependency",
            "drug": "AZD4547",
            "biomarker_genes": ["FGFR1", "FGFR2", "FGFR3"],
            "threshold_gene_effect": -0.35,
            "mechanism": "FGFR1-3 inhibitor vs. FGFR1/2/3 CRISPR dependency (< -0.35)",
        },
    ]

    rng = np.random.default_rng(2026)
    rows = []
    p_pred_list = []
    p_meas_list = []
    for spec in cohorts:
        sub = v8_df[v8_df["drug"].str.casefold() == spec["drug"].casefold()].copy()
        sub["ach_id"] = sub["cell"].map(sanger_to_ach)
        sub = sub[sub["ach_id"].isin(cr_df.index)].copy()
        genes_avail = [g for g in spec["biomarker_genes"] if g in cr_df.columns]
        min_ge = cr_df.loc[sub["ach_id"], genes_avail].min(axis=1).to_numpy(dtype=np.float64)
        sub["min_crispr_ge"] = min_ge
        pos = sub[sub["min_crispr_ge"] < spec["threshold_gene_effect"]]
        neg = sub[sub["min_crispr_ge"] >= spec["threshold_gene_effect"]]

        # Measured & Predicted group contrasts
        p_pos = pos["pred_v8_super_eb"].to_numpy()
        p_neg = neg["pred_v8_super_eb"].to_numpy()
        m_pos = pos["actual"].to_numpy()
        m_neg = neg["actual"].to_numpy()

        u_pred = mannwhitneyu(p_pos, p_neg, alternative="two-sided")
        u_meas = mannwhitneyu(m_pos, m_neg, alternative="two-sided")
        # Bootstrap 95% CI on difference in means (pos - neg)
        b_pred = [float(rng.choice(p_pos, len(p_pos), replace=True).mean() - rng.choice(p_neg, len(p_neg), replace=True).mean()) for _ in range(2000)]
        b_meas = [float(rng.choice(m_pos, len(m_pos), replace=True).mean() - rng.choice(m_neg, len(m_neg), replace=True).mean()) for _ in range(2000)]
        # Rank-biserial correlation effect size: 2*U / (n1*n2) - 1
        rb_pred = float(2.0 * u_pred.statistic / (len(p_pos) * len(p_neg)) - 1.0)
        rb_meas = float(2.0 * u_meas.statistic / (len(m_pos) * len(m_neg)) - 1.0)

        p_pred_list.append(float(u_pred.pvalue))
        p_meas_list.append(float(u_meas.pvalue))
        rows.append({
            "cohort_id": spec["cohort_id"],
            "drug": spec["drug"],
            "mechanism": spec["mechanism"],
            "n_total_with_crispr": int(len(sub)),
            "n_biomarker_pos": int(len(pos)),
            "n_biomarker_neg": int(len(neg)),
            "pred_mean_pos": float(p_pos.mean()),
            "pred_mean_neg": float(p_neg.mean()),
            "pred_delta_mean": float(p_pos.mean() - p_neg.mean()),
            "pred_delta_ci95_lo": float(np.percentile(b_pred, 2.5)),
            "pred_delta_ci95_hi": float(np.percentile(b_pred, 97.5)),
            "pred_rank_biserial_r": rb_pred,
            "pred_mwu_p": float(u_pred.pvalue),
            "meas_mean_pos": float(m_pos.mean()),
            "meas_mean_neg": float(m_neg.mean()),
            "meas_delta_mean": float(m_pos.mean() - m_neg.mean()),
            "meas_delta_ci95_lo": float(np.percentile(b_meas, 2.5)),
            "meas_delta_ci95_hi": float(np.percentile(b_meas, 97.5)),
            "meas_rank_biserial_r": rb_meas,
            "meas_mwu_p": float(u_meas.pvalue),
            "crispr_vs_pred_spearman": float(spearmanr(sub["min_crispr_ge"], sub["pred_v8_super_eb"])[0]),
            "crispr_vs_meas_spearman": float(spearmanr(sub["min_crispr_ge"], sub["actual"])[0]),
        })

    q_pred = bh_fdr(p_pred_list)
    q_meas = bh_fdr(p_meas_list)
    for r, qp, qm in zip(rows, q_pred, q_meas):
        r["pred_bh_fdr_q"] = qp
        r["meas_bh_fdr_q"] = qm

    bio_df = pd.DataFrame(rows)
    bio_df.to_csv(X12_DIR / "x12_preregistered_biomarker_cohorts.csv", index=False)

    # Honest single-case audit of HSC-39 (SIDM00525) + AZD4547
    hsc = v8_df[(v8_df["drug"].str.casefold() == "azd4547") & (v8_df["cell"] == "SIDM00525")]
    hsc_audit = {}
    if len(hsc) == 1:
        r0 = hsc.iloc[0]
        ach = sanger_to_ach.get("SIDM00525", "")
        fgfr2_ge = float(cr_df.loc[ach, "FGFR2"]) if ach in cr_df.index and "FGFR2" in cr_df.columns else None
        hsc_audit = {
            "drug": "AZD4547",
            "cell": "SIDM00525",
            "cell_line_name": sanger_to_name.get("SIDM00525", "HSC-39"),
            "lineage": sanger_to_lin.get("SIDM00525", ""),
            "ach_id": ach,
            "fgfr2_crispr_gene_effect": fgfr2_ge,
            "measured_neglog10_ic50": float(r0["actual"]),
            "measured_ic50_uM": float(10.0 ** (-float(r0["actual"]))),
            "v8_oof_pred_neglog10_ic50": float(r0["pred_v8_super_eb"]),
            "v8_oof_pred_ic50_uM": float(10.0 ** (-float(r0["pred_v8_super_eb"]))),
            "note": "Single-case illustrative audit paired with full cohort-level FGFR biomarker test C4.",
        }
    (X12_DIR / "x12_hsc39_audit.json").write_text(json.dumps(hsc_audit, indent=2), encoding="utf-8")
    print("\n[X12 BIOMARKER COHORTS]\n" + bio_df[["cohort_id", "n_biomarker_pos", "n_biomarker_neg", "pred_delta_mean", "pred_bh_fdr_q", "meas_delta_mean", "meas_bh_fdr_q"]].to_string(index=False), flush=True)


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    order_p = np.argsort(-y_pred)[:k]
    order_t = np.argsort(-y_true)[:k]
    # Shift relevance strictly positive by min within group
    shift = float(y_true.min())
    rel_p = np.maximum(0.0, y_true[order_p] - shift)
    rel_t = np.maximum(0.0, y_true[order_t] - shift)
    discounts = 1.0 / np.log2(np.arange(2, len(rel_p) + 2))
    dcg = float(np.sum(rel_p * discounts))
    idcg = float(np.sum(rel_t * discounts))
    return dcg / idcg if idcg > 1e-12 else 0.0


def precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    top_p = set(np.argsort(-y_pred)[:k].tolist())
    top_t = set(np.argsort(-y_true)[:k].tolist())
    return len(top_p & top_t) / float(k)


def run_x13_ranking() -> None:
    X13_DIR.mkdir(parents=True, exist_ok=True)
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv").sort_values("pair_id").reset_index(drop=True)
    x7_df = pd.read_csv(ROOT / "experiments" / "X07_baselines" / "x7_oof_predictions.csv").sort_values("pair_id").reset_index(drop=True)

    y = v8_df["actual"].to_numpy()
    cells = v8_df["cell"].astype(str).to_numpy()
    drugs = v8_df["drug"].astype(str).to_numpy()
    rng = np.random.default_rng(2026)

    models = {
        "random_baseline": rng.normal(0.0, 1.0, size=len(y)),
        "drug_mean": x7_df["pred_drug_mean"].to_numpy(),
        "additive_drug_cell_ridge": x7_df["pred_additive_drug_cell_ridge"].to_numpy(),
        "biased_als_mf_r20": x7_df["pred_biased_als_mf_r20"].to_numpy(),
        "catboost_1031": x7_df["pred_catboost_1031"].to_numpy(),
        "biovyra_v7_5xbag": v8_df["pred_v7_repbag_eb"].to_numpy(),
        "biovyra_v8_5xbag": v8_df["pred_v8_super_eb"].to_numpy(),
    }

    # 1. Per-Cell Drug Ranking (prioritizing candidate drugs within each cancer cell line)
    cell_rows = []
    for mname, pred in models.items():
        sps, kts, p5s, p10s, n5s, n10s = [], [], [], [], [], []
        for cid in np.unique(cells):
            sel = cells == cid
            if sel.sum() < 20:
                continue
            yt, yp = y[sel], pred[sel]
            sps.append(float(spearmanr(yt, yp)[0]))
            kts.append(float(kendalltau(yt, yp)[0]))
            p5s.append(precision_at_k(yt, yp, 5))
            p10s.append(precision_at_k(yt, yp, 10))
            n5s.append(ndcg_at_k(yt, yp, 5))
            n10s.append(ndcg_at_k(yt, yp, 10))
        cell_rows.append({
            "ranking_task": "Per_Cell_Drug_Prioritization",
            "model": mname,
            "n_groups": len(sps),
            "spearman_mean": float(np.mean(sps)),
            "spearman_median": float(np.median(sps)),
            "kendall_tau_mean": float(np.mean(kts)),
            "precision_at_5": float(np.mean(p5s)),
            "precision_at_10": float(np.mean(p10s)),
            "ndcg_at_5": float(np.mean(n5s)),
            "ndcg_at_10": float(np.mean(n10s)),
        })

    # 2. Per-Drug Cell-Line Ranking (prioritizing sensitive cancer cell lines for a given drug — ZERO drug-potency confounding!)
    drug_rows = []
    for mname, pred in models.items():
        sps, kts, p5s, p10s, n5s, n10s = [], [], [], [], [], []
        for did in np.unique(drugs):
            sel = drugs == did
            if sel.sum() < 20:
                continue
            yt, yp = y[sel], pred[sel]
            if np.std(yp) < 1e-12:
                sps.append(0.0)
                kts.append(0.0)
                p5s.append(5.0 / len(yt))
                p10s.append(10.0 / len(yt))
                n5s.append(0.5)
                n10s.append(0.5)
                continue
            sps.append(float(spearmanr(yt, yp)[0]))
            kts.append(float(kendalltau(yt, yp)[0]))
            p5s.append(precision_at_k(yt, yp, 5))
            p10s.append(precision_at_k(yt, yp, 10))
            n5s.append(ndcg_at_k(yt, yp, 5))
            n10s.append(ndcg_at_k(yt, yp, 10))
        drug_rows.append({
            "ranking_task": "Per_Drug_CellLine_Prioritization",
            "model": mname,
            "n_groups": len(sps),
            "spearman_mean": float(np.mean(sps)),
            "spearman_median": float(np.median(sps)),
            "kendall_tau_mean": float(np.mean(kts)),
            "precision_at_5": float(np.mean(p5s)),
            "precision_at_10": float(np.mean(p10s)),
            "ndcg_at_5": float(np.mean(n5s)),
            "ndcg_at_10": float(np.mean(n10s)),
        })

    rank_df = pd.DataFrame(cell_rows + drug_rows)
    rank_df.to_csv(X13_DIR / "x13_insilico_ranking_validation.csv", index=False)
    print("\n[X13 IN SILICO RANKING VALIDATION]\n" + rank_df[["ranking_task", "model", "spearman_mean", "kendall_tau_mean", "precision_at_5", "precision_at_10", "ndcg_at_10"]].to_string(index=False), flush=True)


def run_x16_sister_drugs() -> None:
    X16_DIR.mkdir(parents=True, exist_ok=True)
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    v8_df["resid"] = v8_df["actual"] - v8_df["pred_v8_super_eb"]

    pairs_to_audit = [
        ("I-BET-762", "OTX015", "BET bromodomain inhibitors"),
        ("PD0325901", "Trametinib", "MEK1/2 inhibitors"),
        ("PD-0325901", "Trametinib", "MEK1/2 inhibitors"),
        ("Vinblastine", "Vinorelbine", "Vinca alkaloid microtubule destabilizers"),
        ("Docetaxel", "Paclitaxel", "Taxane microtubule stabilizers"),
        ("Camptothecin", "Irinotecan", "Topoisomerase I inhibitors"),
        ("ABT737", "Navitoclax", "BCL-2/BCL-XL BH3 mimetics"),
        ("Dabrafenib", "PLX-4720", "BRAF inhibitors"),
        ("Afatinib", "Lapatinib", "EGFR/ERBB2 inhibitors"),
        ("Olaparib", "Talazoparib", "PARP inhibitors"),
    ]
    avail_drugs = {d.casefold(): d for d in v8_df["drug"].unique()}

    rows = []
    p_res_list = []
    for d1_raw, d2_raw, mech in pairs_to_audit:
        d1 = avail_drugs.get(d1_raw.casefold())
        d2 = avail_drugs.get(d2_raw.casefold())
        if not d1 or not d2:
            continue
        s1 = v8_df[v8_df["drug"] == d1][["cell", "actual", "pred_v8_super_eb", "resid"]].rename(
            columns={"actual": "y1", "pred_v8_super_eb": "p1", "resid": "r1"}
        )
        s2 = v8_df[v8_df["drug"] == d2][["cell", "actual", "pred_v8_super_eb", "resid"]].rename(
            columns={"actual": "y2", "pred_v8_super_eb": "p2", "resid": "r2"}
        )
        m = s1.merge(s2, on="cell", how="inner")
        n_shared = len(m)
        if n_shared < 10:
            continue
        r_meas, p_meas = pearsonr(m["y1"], m["y2"])
        r_res, p_res = pearsonr(m["r1"], m["r2"])

        def fisher_ci(r: float, n_val: int) -> tuple[float, float]:
            r_c = max(-0.9999, min(0.9999, r))
            z = 0.5 * math.log((1.0 + r_c) / (1.0 - r_c))
            se = 1.0 / math.sqrt(max(n_val - 3, 1))
            lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
            return float(lo), float(hi)

        rm_lo, rm_hi = fisher_ci(r_meas, n_shared)
        rr_lo, rr_hi = fisher_ci(r_res, n_shared)
        p_res_list.append(float(p_res))
        rows.append({
            "drug_a": d1,
            "drug_b": d2,
            "shared_target_class": mech,
            "n_shared_cells": int(n_shared),
            "measured_pearson_r": float(r_meas),
            "measured_r_ci95_lo": rm_lo,
            "measured_r_ci95_hi": rm_hi,
            "residual_pearson_r": float(r_res),
            "residual_r_ci95_lo": rr_lo,
            "residual_r_ci95_hi": rr_hi,
            "residual_p_raw": float(p_res),
        })

    q_res = bh_fdr(p_res_list)
    for r, qv in zip(rows, q_res):
        r["residual_bh_fdr_q"] = qv

    sis_df = pd.DataFrame(rows)
    sis_df.to_csv(X16_DIR / "x16_exploratory_sister_drug_residuals.csv", index=False)
    (X16_DIR / "x16_c8_withdrawal_note.txt").write_text(
        "FORMAL WITHDRAWAL OF ASSAY NOISE-FLOOR SATURATION CLAIM (C8):\n"
        "Sister-drug pairs are distinct chemical compounds with different off-target profiles, pharmacokinetics, and assay variance; "
        "they are NOT technical replicate assays of the same drug-cell pair and cannot establish an irreducible experimental noise floor. "
        "All 'noise-floor saturation' claims have been removed from the manuscript. These correlations are reported strictly as an "
        "exploratory cross-compound residual correlation analysis suggesting shared unmodeled pathway or assay variance.\n",
        encoding="utf-8",
    )
    print("\n[X16 EXPLORATORY SISTER-DRUG RESIDUALS (NOISE-FLOOR CLAIM WITHDRAWN)]\n" +
          sis_df[["drug_a", "drug_b", "n_shared_cells", "measured_pearson_r", "residual_pearson_r", "residual_bh_fdr_q"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    run_x11_explainability()
    run_x12_biology()
    run_x13_ranking()
    run_x16_sister_drugs()
