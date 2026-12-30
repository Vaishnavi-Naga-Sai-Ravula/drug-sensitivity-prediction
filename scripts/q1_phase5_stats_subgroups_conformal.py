"""Q1 Revision Phase 5: X8 Two-Way Cluster Bootstrap, X9 Within-Drug & Lineage Subgroups, X10 Disjoint Split-Conformal Calibration.

Saves auditable artifacts under:
  - experiments/X08_stats/
  - experiments/X09_subgroups/
  - experiments/X10_conformal/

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
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pathdsp.cell_context import annotation_catalogue
from pathdsp.data import build_dataset
from pathdsp.model import load_model_bundle, split_indices, standardize_transform

X8_DIR = ROOT / "experiments" / "X08_stats"
X9_DIR = ROOT / "experiments" / "X09_subgroups"
X10_DIR = ROOT / "experiments" / "X10_conformal"


def two_way_cluster_bootstrap(
    y: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray,
    drugs: np.ndarray,
    cells: np.ndarray,
    *,
    B: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Two-way Pigeonhole (drug x cell) cluster bootstrap for paired Delta-RMSE and Delta-MAE.

    In each replicate b, draws n_drugs drugs with replacement AND n_cells cells with replacement;
    pair (d, c) gets weight w = count_b(d) * count_b(c). Accounts for both within-drug and within-cell
    error correlation simultaneously.
    """
    y = np.asarray(y, dtype=np.float64)
    pm = np.asarray(p_model, dtype=np.float64)
    pr = np.asarray(p_ref, dtype=np.float64)

    _, d_inv = np.unique(drugs, return_inverse=True)
    _, c_inv = np.unique(cells, return_inverse=True)
    n_d = int(d_inv.max()) + 1
    n_c = int(c_inv.max()) + 1

    se_m = (y - pm) ** 2
    se_r = (y - pr) ** 2
    ae_m = np.abs(y - pm)
    ae_r = np.abs(y - pr)

    pt_d_rmse = float(np.sqrt(se_m.mean()) - np.sqrt(se_r.mean()))
    pt_d_mae = float(ae_m.mean() - ae_r.mean())

    rng = np.random.default_rng(seed)
    d_rmse_boot = np.empty(B, dtype=np.float64)
    d_mae_boot = np.empty(B, dtype=np.float64)

    # Vectorized chunked bootstrap for speed
    for b in range(B):
        wd = np.bincount(rng.integers(0, n_d, size=n_d), minlength=n_d)
        wc = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c)
        w = (wd[d_inv] * wc[c_inv]).astype(np.float64)
        ws = w.sum()
        if ws <= 0:
            d_rmse_boot[b] = pt_d_rmse
            d_mae_boot[b] = pt_d_mae
            continue
        rm_m = np.sqrt(np.dot(w, se_m) / ws)
        rm_r = np.sqrt(np.dot(w, se_r) / ws)
        d_rmse_boot[b] = rm_m - rm_r
        d_mae_boot[b] = (np.dot(w, ae_m) - np.dot(w, ae_r)) / ws

    rmse_lo, rmse_hi = np.percentile(d_rmse_boot, [2.5, 97.5])
    mae_lo, mae_hi = np.percentile(d_mae_boot, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: delta = 0
    p_rmse = float(2.0 * min(np.mean(d_rmse_boot <= 0.0), np.mean(d_rmse_boot >= 0.0)))
    p_mae = float(2.0 * min(np.mean(d_mae_boot <= 0.0), np.mean(d_mae_boot >= 0.0)))

    return {
        "n_pairs": int(len(y)),
        "n_drugs": n_d,
        "n_cells": n_c,
        "model_rmse": float(np.sqrt(se_m.mean())),
        "ref_rmse": float(np.sqrt(se_r.mean())),
        "delta_rmse": pt_d_rmse,
        "delta_rmse_ci95_lo": float(rmse_lo),
        "delta_rmse_ci95_hi": float(rmse_hi),
        "delta_rmse_p_twoway": min(1.0, max(p_rmse, 1.0 / (B + 1))),
        "model_mae": float(ae_m.mean()),
        "ref_mae": float(ae_r.mean()),
        "delta_mae": pt_d_mae,
        "delta_mae_ci95_lo": float(mae_lo),
        "delta_mae_ci95_hi": float(mae_hi),
        "delta_mae_p_twoway": min(1.0, max(p_mae, 1.0 / (B + 1))),
    }


def run_x8_cluster_stats() -> None:
    t0 = time.perf_counter()
    X8_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv").sort_values("pair_id").reset_index(drop=True)
    x7_df = pd.read_csv(ROOT / "experiments" / "X07_baselines" / "x7_oof_predictions.csv").sort_values("pair_id").reset_index(drop=True)
    x2_abl = pd.read_csv(ROOT / "experiments" / "X02_ablation" / "x2_ablation_oof.csv").sort_values("pair_id").reset_index(drop=True)
    x2_stk = pd.read_csv(ROOT / "experiments" / "X02_ablation" / "x2_stacking_loco_oof.csv").sort_values("pair_id").reset_index(drop=True)

    y = v8_df["actual"].to_numpy()
    d = v8_df["drug"].astype(str).to_numpy()
    c = v8_df["cell"].astype(str).to_numpy()
    p_v8 = v8_df["pred_v8_super_eb"].to_numpy()
    p_v7 = v8_df["pred_v7_repbag_eb"].to_numpy()

    gdsc_pairs = [
        ("X1_GDSC", "BIOVYRA_v8_5xBag vs BIOVYRA_v7_5xBag", p_v8, p_v7),
        ("X7_GDSC", "BIOVYRA_v8_5xBag vs Additive_Drug_Cell_Ridge", p_v8, x7_df["pred_additive_drug_cell_ridge"].to_numpy()),
        ("X7_GDSC", "BIOVYRA_v8_5xBag vs Biased_ALS_MF_r20", p_v8, x7_df["pred_biased_als_mf_r20"].to_numpy()),
        ("X7_GDSC", "BIOVYRA_v8_5xBag vs Ridge_1031", p_v8, x7_df["pred_ridge_1031"].to_numpy()),
        ("X7_GDSC", "BIOVYRA_v8_5xBag vs XGBoost_1031", p_v8, x7_df["pred_xgboost_1031"].to_numpy()),
        ("X7_GDSC", "BIOVYRA_v8_5xBag vs CatBoost_1031", p_v8, x7_df["pred_catboost_1031"].to_numpy()),
        ("X2_Ablation", "A4_Inductive_FullBio vs A1_Inductive_Base5", x2_abl["pred_A4_inductive_plus_rebuilt_lin"].to_numpy(), x2_abl["pred_A1_inductive_base5"].to_numpy()),
        ("X2_Ablation", "A6_MultiKernel_Base5 vs A5_RBF_Base5", x2_abl["pred_A6_ard_multikernel_base5"].to_numpy(), x2_abl["pred_A5_ard_rbf_base5"].to_numpy()),
        ("X2_Ablation", "A7_MultiKernel_EnrichedBio vs A6_MultiKernel_Base5", x2_abl["pred_A7_ard_multikernel_enriched_bio"].to_numpy(), x2_abl["pred_A6_ard_multikernel_base5"].to_numpy()),
        ("X2_Ablation", "A8_MultiKernel_EnrichedBio_Aux9 vs A7_NoAux9", x2_abl["pred_A8_ard_multikernel_enriched_bio_aux9"].to_numpy(), x2_abl["pred_A7_ard_multikernel_enriched_bio"].to_numpy()),
        ("X2_Stacking", "A12_BiLevel_EB vs A10_Simple_Avg", x2_stk["pred_A12_v8_bilevel_eb"].to_numpy(), x2_stk["pred_A10_simple_avg"].to_numpy()),
        ("X2_Stacking", "A12_BiLevel_EB vs A11_Global_Simplex", x2_stk["pred_A12_v8_bilevel_eb"].to_numpy(), x2_stk["pred_A11_global_simplex"].to_numpy()),
    ]
    for grp, label, pm, pr in gdsc_pairs:
        st = two_way_cluster_bootstrap(y, pm, pr, d, c, B=2000, seed=2026)
        rows.append({"experiment": grp, "comparison": label, **st})

    # X4 Matched Strict 74-cell CCLE Comparisons (1,641 pairs)
    x4_path = ROOT / "experiments" / "X04_ccle_transfer" / "x4_ccle_test_predictions.csv"
    if x4_path.is_file():
        c_df = pd.read_csv(x4_path)
        cs = c_df[c_df["is_strict_disjoint_74cells"]].copy()
        yc = cs["actual"].to_numpy()
        dc = cs["drug"].astype(str).to_numpy()
        cc = cs["cell"].astype(str).to_numpy()
        p_prop = cs["pred_6a_source_calibrated_joint_wG75_wC25_saved"].to_numpy()
        for ref_col, ref_name in (
            ("pred_1_zero_shot_gdsc_fnn", "ZeroShot_GDSC_FNN"),
            ("pred_2_ccle_drug_mean", "CCLE_Drug_Mean"),
            ("pred_3_ccle_only_fnn", "CCLE_Only_FNN"),
            ("pred_4_naive_pooled_fnn", "Naive_Pooled_FNN"),
            ("pred_5_gdsc_finetuned_on_ccle", "GDSC_FineTuned_on_CCLE"),
            ("pred_6b_source_calibrated_joint_wG50_wC50", "Joint_wG50_wC50"),
            ("pred_6c_source_calibrated_joint_wG25_wC75", "Joint_wG25_wC75"),
        ):
            st = two_way_cluster_bootstrap(yc, p_prop, cs[ref_col].to_numpy(), dc, cc, B=2000, seed=2026)
            rows.append({"experiment": "X4_CCLE_Strict74", "comparison": f"Joint_SourceCal_75_25 vs {ref_name}", **st})

    # X6 Cold-Start Regimes
    for reg in ("cell_blind", "drug_blind", "both_blind", "chemical_cluster_blind", "cancer_lineage_blind"):
        rp = ROOT / "experiments" / "X06_coldstart" / f"x6_{reg}_predictions.csv"
        if not rp.is_file():
            continue
        rdf = pd.read_csv(rp)
        yr = rdf["actual"].to_numpy()
        dr = rdf["drug"].astype(str).to_numpy()
        cr = rdf["cell"].astype(str).to_numpy()
        p_ind = rdf["pred_inductive_biovyra_enriched_bio"].to_numpy()
        for ref_col, ref_name in (
            ("pred_pathdsp_fnn_1031", "PathDSP_FNN_1031"),
            ("pred_catboost_pathdsp_1031", "CatBoost_1031"),
            ("pred_entity_mean_baseline", "Entity_Mean_Baseline"),
        ):
            st = two_way_cluster_bootstrap(yr, p_ind, rdf[ref_col].to_numpy(), dr, cr, B=2000, seed=2026)
            rows.append({"experiment": f"X6_{reg}", "comparison": f"Inductive_BIOVYRA vs {ref_name}", **st})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(X8_DIR / "x8_twoway_cluster_bootstrap.csv", index=False)
    print(f"[X8 DONE in {time.perf_counter()-t0:.1f}s] {len(res_df)} paired comparisons with B=2,000 two-way drug x cell cluster bootstrap CIs.", flush=True)
    print(res_df[["experiment", "comparison", "delta_rmse", "delta_rmse_ci95_lo", "delta_rmse_ci95_hi", "delta_rmse_p_twoway"]].to_string(index=False), flush=True)


def run_x9_subgroups() -> None:
    X9_DIR.mkdir(parents=True, exist_ok=True)
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv").sort_values("pair_id").reset_index(drop=True)
    x7_df = pd.read_csv(ROOT / "experiments" / "X07_baselines" / "x7_oof_predictions.csv").sort_values("pair_id").reset_index(drop=True)

    y = v8_df["actual"].to_numpy()
    drugs = v8_df["drug"].astype(str).to_numpy()
    cells = v8_df["cell"].astype(str).to_numpy()

    # Compute drug mean vector for within-drug mean-centered R2 (removes inter-drug potency variance!)
    drug_mean_map = v8_df.groupby("drug")["actual"].mean().to_dict()
    y_dmean = np.array([drug_mean_map[d] for d in drugs], dtype=np.float64)
    y_centered = y - y_dmean

    models_eval = {
        "drug_mean": x7_df["pred_drug_mean"].to_numpy(),
        "additive_drug_cell_ridge": x7_df["pred_additive_drug_cell_ridge"].to_numpy(),
        "biased_als_mf_r20": x7_df["pred_biased_als_mf_r20"].to_numpy(),
        "ridge_1031": x7_df["pred_ridge_1031"].to_numpy(),
        "xgboost_1031": x7_df["pred_xgboost_1031"].to_numpy(),
        "catboost_1031": x7_df["pred_catboost_1031"].to_numpy(),
        "biovyra_v7_5xbag": v8_df["pred_v7_repbag_eb"].to_numpy(),
        "biovyra_v8_5xbag": v8_df["pred_v8_super_eb"].to_numpy(),
    }

    wd_rows = []
    per_drug_v8 = []
    for mname, pred in models_eval.items():
        # Pooled within-drug centered R2 = 1 - SSE / SS_within_drug
        sse = float(np.sum((y - pred) ** 2))
        ss_wd = float(np.sum(y_centered ** 2))
        r2_wd = 1.0 - sse / ss_wd
        # Per-drug metrics (n >= 10)
        d_pccs, d_sps, d_rmses, d_r2s = [], [], [], []
        for dn in np.unique(drugs):
            sel = drugs == dn
            if sel.sum() < 10:
                continue
            yt_d, yp_d = y[sel], pred[sel]
            rm_d = float(np.sqrt(mean_squared_error(yt_d, yp_d)))
            r2_d = float(r2_score(yt_d, yp_d))
            pc_d = float(pearsonr(yt_d, yp_d)[0]) if np.std(yp_d) > 1e-12 else 0.0
            sp_d = float(spearmanr(yt_d, yp_d)[0]) if np.std(yp_d) > 1e-12 else 0.0
            d_rmses.append(rm_d)
            d_r2s.append(r2_d)
            d_pccs.append(pc_d)
            d_sps.append(sp_d)
            if mname == "biovyra_v8_5xbag":
                per_drug_v8.append({
                    "drug": dn, "n_cells": int(sel.sum()),
                    "mae": float(mean_absolute_error(yt_d, yp_d)),
                    "rmse": rm_d, "r2": r2_d, "pcc": pc_d, "spearman": sp_d,
                })
        wd_rows.append({
            "model": mname,
            "pooled_rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "pooled_r2": float(r2_score(y, pred)),
            "within_drug_centered_r2": r2_wd,
            "n_drugs_ge10": len(d_pccs),
            "per_drug_pcc_median": float(np.median(d_pccs)),
            "per_drug_pcc_q25": float(np.percentile(d_pccs, 25)),
            "per_drug_pcc_q75": float(np.percentile(d_pccs, 75)),
            "per_drug_spearman_median": float(np.median(d_sps)),
            "per_drug_spearman_q25": float(np.percentile(d_sps, 25)),
            "per_drug_spearman_q75": float(np.percentile(d_sps, 75)),
            "per_drug_rmse_median": float(np.median(d_rmses)),
            "per_drug_r2_median": float(np.median(d_r2s)),
        })
    wd_df = pd.DataFrame(wd_rows)
    wd_df.to_csv(X9_DIR / "x9_within_drug_metrics.csv", index=False)
    pd.DataFrame(per_drug_v8).sort_values("pcc", ascending=False).to_csv(X9_DIR / "x9_per_drug_v8.csv", index=False)

    # Per-cancer-lineage breakdown (lineages with >= 10 cells and >= 30 pairs)
    ann = annotation_catalogue()
    lineages = np.array([str(ann.get(cid, {}).get("cancer_lineage", "Unknown")) for cid in cells])
    lin_rows = []
    for lin in sorted(np.unique(lineages)):
        sel = lineages == lin
        n_cells_lin = len(np.unique(cells[sel]))
        if n_cells_lin < 10 or sel.sum() < 30:
            continue
        yt_l = y[sel]
        yp_v8 = models_eval["biovyra_v8_5xbag"][sel]
        yp_add = models_eval["additive_drug_cell_ridge"][sel]
        lin_rows.append({
            "cancer_lineage": lin,
            "n_cells": int(n_cells_lin),
            "n_pairs": int(sel.sum()),
            "v8_mae": float(mean_absolute_error(yt_l, yp_v8)),
            "v8_rmse": float(np.sqrt(mean_squared_error(yt_l, yp_v8))),
            "v8_r2": float(r2_score(yt_l, yp_v8)),
            "v8_pcc": float(pearsonr(yt_l, yp_v8)[0]),
            "v8_spearman": float(spearmanr(yt_l, yp_v8)[0]),
            "additive_rmse": float(np.sqrt(mean_squared_error(yt_l, yp_add))),
            "delta_rmse_vs_additive": float(np.sqrt(mean_squared_error(yt_l, yp_v8)) - np.sqrt(mean_squared_error(yt_l, yp_add))),
        })
    lin_df = pd.DataFrame(lin_rows).sort_values("n_cells", ascending=False)
    lin_df.to_csv(X9_DIR / "x9_cancer_lineage_subgroups.csv", index=False)
    print("\n[X9 WITHIN-DRUG SUMMARY]\n" + wd_df[["model", "pooled_r2", "within_drug_centered_r2", "per_drug_pcc_median", "per_drug_spearman_median", "per_drug_rmse_median"]].to_string(index=False), flush=True)
    print("\n[X9 CANCER LINEAGES (>=10 cells)]\n" + lin_df[["cancer_lineage", "n_cells", "n_pairs", "v8_mae", "v8_rmse", "v8_r2", "v8_pcc"]].to_string(index=False), flush=True)


def run_x10_conformal() -> None:
    t0 = time.perf_counter()
    X10_DIR.mkdir(parents=True, exist_ok=True)
    gdsc = build_dataset("GDSC")
    model, meta = load_model_bundle(ROOT / "artifacts")
    _, te_idx = split_indices(gdsc.meta, test_size=0.20, seed=int(meta["split_seed"]), mode="pair")
    s_med = np.asarray(meta["imputation_medians"], dtype=np.float32)
    s_mean = np.asarray(meta["scaler_means"], dtype=np.float32)
    s_scale = np.asarray(meta["scaler_scales"], dtype=np.float32)
    X_te = standardize_transform(gdsc.X[te_idx], s_med, s_mean, s_scale)
    y_te = gdsc.y[te_idx].astype(np.float64)
    cells_te = gdsc.meta["cell"].astype(str).to_numpy()[te_idx]
    drugs_te = gdsc.meta["drug"].astype(str).to_numpy()[te_idx]

    # Deterministic point prediction + 30-pass MC Dropout on serving FNN
    model.eval()
    X_te_t = torch.from_numpy(X_te.astype(np.float32))
    with torch.no_grad():
        y_det = model(X_te_t).squeeze(1).cpu().numpy().astype(np.float64)

    # Enable dropout ONLY for MC passes
    torch.manual_seed(2026)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    mc_preds = np.empty((30, len(te_idx)), dtype=np.float64)
    with torch.no_grad():
        for p in range(30):
            mc_preds[p] = model(X_te_t).squeeze(1).cpu().numpy()
    model.eval()

    mc_mean = mc_preds.mean(axis=0)
    mc_sd = mc_preds.std(axis=0, ddof=1)

    # Split 7,547 held-out pairs cleanly by DISJOINT CELLS (50% Calibration / 50% Untouched Test)
    uniq_cells = np.unique(cells_te)
    rng = np.random.default_rng(2026)
    perm_cells = rng.permutation(uniq_cells)
    cal_cells = set(perm_cells[: len(perm_cells) // 2].tolist())
    is_cal = np.isin(cells_te, list(cal_cells))
    is_tst = ~is_cal

    y_cal, y_tst = y_te[is_cal], y_te[is_tst]
    m_cal, m_tst = mc_mean[is_cal], mc_mean[is_tst]
    s_cal, s_tst = mc_sd[is_cal], mc_sd[is_tst]
    err_cal = np.abs(y_cal - m_cal)
    err_tst = np.abs(y_tst - m_tst)

    # Also compute conformal on BIOVYRA v8 OOF (Folds 1..5 Calibration -> Folds 6..10 Untouched Test)
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    v8_cal_mask = v8_df["fold"].to_numpy() <= 5
    v8_tst_mask = v8_df["fold"].to_numpy() > 5
    v8_y_cal = v8_df.loc[v8_cal_mask, "actual"].to_numpy()
    v8_p_cal = v8_df.loc[v8_cal_mask, "pred_v8_super_eb"].to_numpy()
    v8_y_tst = v8_df.loc[v8_tst_mask, "actual"].to_numpy()
    v8_p_tst = v8_df.loc[v8_tst_mask, "pred_v8_super_eb"].to_numpy()
    # Ensemble spread across base streams as local uncertainty proxy for v8!
    base_streams = ["pred_v7_repbag_eb", "pred_aux9_matern_bma_5xbag", "pred_aux9_matern_h15_5xbag", "pred_aux9_matern_svr_5xbag", "pred_aux9_ease_lam3_5xbag"]
    v8_sd_all = v8_df[base_streams].std(axis=1, ddof=1).to_numpy()
    v8_sd_cal, v8_sd_tst = v8_sd_all[v8_cal_mask], v8_sd_all[v8_tst_mask]

    def conformal_q(scores: np.ndarray, alpha: float) -> float:
        n_c = len(scores)
        level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        return float(np.quantile(scores, level, method="higher"))

    cov_rows = []
    eps = 0.02
    for nom in (0.80, 0.90, 0.95):
        alpha = 1.0 - nom
        z_val = float(norm.ppf(1.0 - alpha / 2.0))

        # 1. Raw Uncalibrated MC Dropout (Serving FNN)
        hw_raw = z_val * s_tst
        cov_rows.append({
            "model": "Serving_FNN_30pass_MC",
            "method": "Uncalibrated_Raw_MC_Normal",
            "nominal_coverage": nom,
            "n_cal": int(is_cal.sum()),
            "n_test": int(is_tst.sum()),
            "empirical_coverage": float(np.mean(err_tst <= hw_raw)),
            "mean_half_width": float(np.mean(hw_raw)),
            "mean_full_width": float(2.0 * np.mean(hw_raw)),
            "median_ic50_fold_factor": float(10.0 ** np.median(hw_raw)),
            "calibration_scale_q": z_val,
        })

        # 2. Constant Residual Split-Conformal (Serving FNN, cell-disjoint cal/test)
        q_const = conformal_q(err_cal, alpha)
        cov_rows.append({
            "model": "Serving_FNN_30pass_MC",
            "method": "Split_Conformal_Constant_Residual",
            "nominal_coverage": nom,
            "n_cal": int(is_cal.sum()),
            "n_test": int(is_tst.sum()),
            "empirical_coverage": float(np.mean(err_tst <= q_const)),
            "mean_half_width": q_const,
            "mean_full_width": 2.0 * q_const,
            "median_ic50_fold_factor": float(10.0 ** q_const),
            "calibration_scale_q": q_const,
        })

        # 3. Locally Adaptive MC-Normalized Split-Conformal (Serving FNN, cell-disjoint cal/test)
        q_norm = conformal_q(err_cal / (s_cal + eps), alpha)
        hw_norm = q_norm * (s_tst + eps)
        cov_rows.append({
            "model": "Serving_FNN_30pass_MC",
            "method": "Split_Conformal_MC_Normalized",
            "nominal_coverage": nom,
            "n_cal": int(is_cal.sum()),
            "n_test": int(is_tst.sum()),
            "empirical_coverage": float(np.mean(err_tst <= hw_norm)),
            "mean_half_width": float(np.mean(hw_norm)),
            "mean_full_width": float(2.0 * np.mean(hw_norm)),
            "median_ic50_fold_factor": float(10.0 ** np.median(hw_norm)),
            "calibration_scale_q": q_norm,
        })

        # 4. BIOVYRA v8 Split-Conformal Constant Residual (Folds 1-5 cal -> Folds 6-10 test)
        v8_err_cal = np.abs(v8_y_cal - v8_p_cal)
        v8_err_tst = np.abs(v8_y_tst - v8_p_tst)
        q_v8_c = conformal_q(v8_err_cal, alpha)
        cov_rows.append({
            "model": "BIOVYRA_v8_OOF",
            "method": "Split_Conformal_Constant_Residual",
            "nominal_coverage": nom,
            "n_cal": int(v8_cal_mask.sum()),
            "n_test": int(v8_tst_mask.sum()),
            "empirical_coverage": float(np.mean(v8_err_tst <= q_v8_c)),
            "mean_half_width": q_v8_c,
            "mean_full_width": 2.0 * q_v8_c,
            "median_ic50_fold_factor": float(10.0 ** q_v8_c),
            "calibration_scale_q": q_v8_c,
        })

        # 5. BIOVYRA v8 Locally Adaptive Spread-Normalized Split-Conformal
        q_v8_n = conformal_q(v8_err_cal / (v8_sd_cal + eps), alpha)
        hw_v8_n = q_v8_n * (v8_sd_tst + eps)
        cov_rows.append({
            "model": "BIOVYRA_v8_OOF",
            "method": "Split_Conformal_EnsembleSpread_Normalized",
            "nominal_coverage": nom,
            "n_cal": int(v8_cal_mask.sum()),
            "n_test": int(v8_tst_mask.sum()),
            "empirical_coverage": float(np.mean(v8_err_tst <= hw_v8_n)),
            "mean_half_width": float(np.mean(hw_v8_n)),
            "mean_full_width": float(2.0 * np.mean(hw_v8_n)),
            "median_ic50_fold_factor": float(10.0 ** np.median(hw_v8_n)),
            "calibration_scale_q": q_v8_n,
        })

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(X10_DIR / "x10_conformal_calibration.csv", index=False)

    # Risk-Coverage Curves (abstaining highest-uncertainty pairs!)
    rc_rows = []
    for m_label, y_ev, p_ev, unc_ev in (
        ("Serving_FNN_MC_SD", y_tst, m_tst, s_tst),
        ("BIOVYRA_v8_Ensemble_SD", v8_y_tst, v8_p_tst, v8_sd_tst),
    ):
        order = np.argsort(unc_ev)
        corr_r, corr_p = spearmanr(unc_ev, np.abs(y_ev - p_ev))
        for frac in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50):
            k = max(10, int(round(frac * len(order))))
            idx = order[:k]
            rc_rows.append({
                "model": m_label,
                "coverage_retained_frac": frac,
                "n_retained": k,
                "mae": float(mean_absolute_error(y_ev[idx], p_ev[idx])),
                "rmse": float(np.sqrt(mean_squared_error(y_ev[idx], p_ev[idx]))),
                "r2": float(r2_score(y_ev[idx], p_ev[idx])),
                "unc_err_spearman_r": float(corr_r),
                "unc_err_spearman_p": float(corr_p),
            })
    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(X10_DIR / "x10_risk_coverage_curves.csv", index=False)

    print(f"\n[X10 DONE in {time.perf_counter()-t0:.1f}s] Disjoint Split-Conformal Calibration Results:\n" +
          cov_df[["model", "method", "nominal_coverage", "empirical_coverage", "mean_half_width", "median_ic50_fold_factor"]].to_string(index=False), flush=True)
    print("\n[X10 RISK-COVERAGE CURVES]\n" + rc_df[["model", "coverage_retained_frac", "mae", "rmse", "unc_err_spearman_r"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    run_x8_cluster_stats()
    run_x9_subgroups()
    run_x10_conformal()
