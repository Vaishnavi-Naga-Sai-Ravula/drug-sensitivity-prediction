"""E6 (Clean Leakage-Free Split-Conformal Calibration) & E7 (Censor-Aware Left-Censored Tobit GDSC->CCLE Adaptation).

E6:
  - Builds mutually disjoint cell-grouped Train (60%, 191 cells) / Calibration (20%, 64 cells) / Test (20%, 64 cells)
  - Trains a fresh single PathDSPFNN strictly on Train cells ONLY (zero tuning on Cal or Test!)
  - Evaluates Raw 30-Pass MC Dropout, Constant Residual Conformal, and MC-Normalized Conformal at 80%/90%/95%
    with cell-grouped bootstrap 95% CIs (B=2,000) and interval widths
  - Evaluates Risk-Coverage abstention curves WITH a 50-draw Random-Retention Control
  - Also evaluates clean cell-disjoint Calibration/Test on offline BIOVYRA v8 OOF

E7:
  - Verifies exact CCLE 8 uM assay cap -> left-censored at y <= -log10(8.0) = -0.90309 on y = -log10(IC50 in uM)
  - Freezes the 74 confirmed biologically disjoint CCLE test cells (1,641 pairs: 705 uncensored, 936 left-censored)
  - Trains & compares 9 methods including genuine Gaussian Tobit Left-Censored NLL models:
      Zero-Shot GDSC, CCLE Drug Mean, Naive Pooled (MSE), CCLE-Only (MSE & Tobit),
      GDSC Fine-Tuned (MSE & Tobit), Joint Calibrated 50/50 (MSE & Tobit)
  - Reports Uncensored RMSE/MAE (n=705), Cap-Aligned Recorded-Scale RMSE (max(y_hat, -0.9031), n=1,641),
    Censoring AUROC/Brier/Tobit-NLL, Shared-6 vs CCLE-Novel-17 drugs, GDSC source retention, and paired cluster CIs

Outputs saved under:
  - experiments/E06_conformal_clean/
  - experiments/E07_ccle_tobit/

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
import torch.nn as nn
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from pathdsp.data import build_dataset, normalize_id
from pathdsp.model import PathDSPFNN, load_model_bundle, predict_scaled, standardize_fit, standardize_transform
from scripts.e2_fair_repeated_baselines import twoway_cluster_bootstrap_delta_rmse
from scripts.train_domain_adapted import (
    build_feature_layout,
    fit_source_features,
    fit_target_references,
    inverse_target_z,
    materialize_pairs,
    target_z,
)

E6_DIR = ROOT / "experiments" / "E06_conformal_clean"
E7_DIR = ROOT / "experiments" / "E07_ccle_tobit"
CCLE_CAP_Y = -math.log10(8.0)  # -0.9030899869919435


def _cell_grouped_cov_ci(covered: np.ndarray, cells: np.ndarray, *, B: int = 2000, seed: int = 600) -> tuple[float, float, float]:
    uniq_c, inv = np.unique(cells, return_inverse=True)
    n_c = len(uniq_c)
    cov_mean = float(covered.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=np.float64)
    for b in range(B):
        wc = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c))
        w = wc[inv].astype(np.float64)
        boots[b] = np.dot(w, covered) / w.sum()
    return cov_mean, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _conformal_q(scores: np.ndarray, alpha: float) -> tuple[float, int]:
    n = len(scores)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank_clamped = min(max(rank, 1), n)
    s_sorted = np.sort(scores)
    return float(s_sorted[rank_clamped - 1]), rank_clamped


def run_e6_conformal() -> dict:
    t0 = time.perf_counter()
    E6_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)

    gdsc = build_dataset("GDSC")
    cells_arr = gdsc.meta["cell"].astype(str).to_numpy()
    uniq_cells = np.array(sorted(gdsc.cell_ids))
    rng = np.random.default_rng(2027)
    perm_c = rng.permutation(uniq_cells)
    n_tr_c = int(round(0.60 * len(uniq_cells)))  # 191 cells
    n_cal_c = int(round(0.20 * len(uniq_cells)))  # 64 cells
    tr_cells = set(perm_c[:n_tr_c].tolist())
    cal_cells = set(perm_c[n_tr_c : n_tr_c + n_cal_c].tolist())
    te_cells = set(perm_c[n_tr_c + n_cal_c :].tolist())
    assert len(tr_cells & cal_cells) == 0 and len(tr_cells & te_cells) == 0 and len(cal_cells & te_cells) == 0

    tr_idx = np.flatnonzero(np.isin(cells_arr, list(tr_cells)))
    cal_idx = np.flatnonzero(np.isin(cells_arr, list(cal_cells)))
    te_idx = np.flatnonzero(np.isin(cells_arr, list(te_cells)))

    # Export strict partition manifest
    man_rows = [{"cell": c, "partition": "train"} for c in sorted(tr_cells)]
    man_rows += [{"cell": c, "partition": "calibration"} for c in sorted(cal_cells)]
    man_rows += [{"cell": c, "partition": "test"} for c in sorted(te_cells)]
    pd.DataFrame(man_rows).to_csv(E6_DIR / "e6_partition_manifests.csv", index=False)

    # Fit standardizer and fresh FNN strictly on Train cells ONLY (internal val split from Train cells)
    tr_cell_list = sorted(tr_cells)
    rng_v = np.random.default_rng(42)
    pv = rng_v.permutation(tr_cell_list)
    val_cells_in = set(pv[:20].tolist())
    fit_tr_idx = np.flatnonzero(np.isin(cells_arr, list(tr_cells - val_cells_in)))
    fit_va_idx = np.flatnonzero(np.isin(cells_arr, list(val_cells_in)))

    med_x, mu_x, sd_x = standardize_fit(gdsc.X[fit_tr_idx])
    X_fit_tr = standardize_transform(gdsc.X[fit_tr_idx], med_x, mu_x, sd_x).astype(np.float32)
    X_fit_va = standardize_transform(gdsc.X[fit_va_idx], med_x, mu_x, sd_x).astype(np.float32)
    X_cal = standardize_transform(gdsc.X[cal_idx], med_x, mu_x, sd_x).astype(np.float32)
    X_te = standardize_transform(gdsc.X[te_idx], med_x, mu_x, sd_x).astype(np.float32)

    y_fit_tr = gdsc.y[fit_tr_idx].astype(np.float32)
    y_fit_va = gdsc.y[fit_va_idx].astype(np.float64)
    y_cal = gdsc.y[cal_idx].astype(np.float64)
    y_te = gdsc.y[te_idx].astype(np.float64)

    torch.manual_seed(42)
    model = PathDSPFNN(X_fit_tr.shape[1])
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_fit_tr), torch.from_numpy(y_fit_tr.reshape(-1, 1))),
        batch_size=256,
        shuffle=True,
    )
    best_vl, best_st, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(45):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pva = model(torch.from_numpy(X_fit_va)).squeeze(1).numpy()
            vl = float(np.sqrt(np.mean((pva - y_fit_va) ** 2)))
        if vl < best_vl - 1e-4:
            best_vl, best_st, stale = vl, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 7:
                break
    model.load_state_dict(best_st)

    # Independent 30-pass MC Dropout on Calibration and Test
    def _mc_predict(X_np: np.ndarray, n_pass: int = 30) -> tuple[np.ndarray, np.ndarray]:
        model.train()  # enable dropout
        Xt = torch.from_numpy(X_np)
        passes = []
        torch.manual_seed(99)
        with torch.no_grad():
            for _ in range(n_pass):
                passes.append(model(Xt).squeeze(1).numpy().astype(np.float64))
        arr = np.stack(passes, axis=0)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    cal_mu, cal_sd = _mc_predict(X_cal, 30)
    te_mu, te_sd = _mc_predict(X_te, 30)
    te_cells_vec = cells_arr[te_idx]

    cov_rows = []
    eps = 0.02
    for nom in (0.80, 0.90, 0.95):
        alpha = 1.0 - nom
        z_norm = float(norm.ppf(1.0 - alpha / 2.0))
        # 1. Raw MC Dropout (Uncalibrated)
        hw_raw = z_norm * te_sd
        c_raw = np.abs(y_te - te_mu) <= hw_raw
        m_c, lo_c, hi_c = _cell_grouped_cov_ci(c_raw, te_cells_vec, seed=600 + int(nom * 100))
        cov_rows.append({
            "model": "Clean_CellDisjoint_FNN",
            "method": "Raw_MC_Dropout_Normal",
            "nominal_coverage": nom,
            "n_cal": len(y_cal),
            "n_test": len(y_te),
            "conformal_rank": 0,
            "empirical_coverage": m_c,
            "cov_ci95_lo": lo_c,
            "cov_ci95_hi": hi_c,
            "mean_width": float(np.mean(2.0 * hw_raw)),
            "median_width": float(np.median(2.0 * hw_raw)),
        })

        # 2. Constant Residual Split-Conformal
        s_cal_const = np.abs(y_cal - cal_mu)
        q_const, rk_c = _conformal_q(s_cal_const, alpha)
        c_const = np.abs(y_te - te_mu) <= q_const
        m_c, lo_c, hi_c = _cell_grouped_cov_ci(c_const, te_cells_vec, seed=610 + int(nom * 100))
        cov_rows.append({
            "model": "Clean_CellDisjoint_FNN",
            "method": "Split_Conformal_Constant",
            "nominal_coverage": nom,
            "n_cal": len(y_cal),
            "n_test": len(y_te),
            "conformal_rank": rk_c,
            "empirical_coverage": m_c,
            "cov_ci95_lo": lo_c,
            "cov_ci95_hi": hi_c,
            "mean_width": float(2.0 * q_const),
            "median_width": float(2.0 * q_const),
        })

        # 3. MC-Normalized Split-Conformal
        s_cal_norm = np.abs(y_cal - cal_mu) / (cal_sd + eps)
        q_norm, rk_n = _conformal_q(s_cal_norm, alpha)
        hw_norm = q_norm * (te_sd + eps)
        c_norm = np.abs(y_te - te_mu) <= hw_norm
        m_c, lo_c, hi_c = _cell_grouped_cov_ci(c_norm, te_cells_vec, seed=620 + int(nom * 100))
        cov_rows.append({
            "model": "Clean_CellDisjoint_FNN",
            "method": "Split_Conformal_MC_Normalized",
            "nominal_coverage": nom,
            "n_cal": len(y_cal),
            "n_test": len(y_te),
            "conformal_rank": rk_n,
            "empirical_coverage": m_c,
            "cov_ci95_lo": lo_c,
            "cov_ci95_hi": hi_c,
            "mean_width": float(np.mean(2.0 * hw_norm)),
            "median_width": float(np.median(2.0 * hw_norm)),
        })

    # 4. Clean cell-disjoint split conformal on Offline BIOVYRA v8 OOF (50% cal cells / 50% test cells)
    v8 = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    v8_cells = v8["cell"].astype(str).to_numpy()
    v8_uniq = np.array(sorted(v8["cell"].astype(str).unique()))
    rng_v8 = np.random.default_rng(777)
    p8 = rng_v8.permutation(v8_uniq)
    v8_cal_c = set(p8[: len(p8) // 2].tolist())
    m_cal8 = np.isin(v8_cells, list(v8_cal_c))
    m_te8 = ~m_cal8
    y8_cal, p8_cal = v8.loc[m_cal8, "actual"].to_numpy(), v8.loc[m_cal8, "pred_v8_super_eb"].to_numpy()
    y8_te, p8_te = v8.loc[m_te8, "actual"].to_numpy(), v8.loc[m_te8, "pred_v8_super_eb"].to_numpy()
    # Ensemble spread across base v8 streams
    stream_cols = [c for c in v8.columns if c.startswith("pred_") and c != "pred_v8_super_eb"]
    sd8_cal = v8.loc[m_cal8, stream_cols].to_numpy().std(axis=1)
    sd8_te = v8.loc[m_te8, stream_cols].to_numpy().std(axis=1)

    for nom in (0.80, 0.90, 0.95):
        alpha = 1.0 - nom
        q8_c, rk8 = _conformal_q(np.abs(y8_cal - p8_cal), alpha)
        c8 = np.abs(y8_te - p8_te) <= q8_c
        m_c, lo_c, hi_c = _cell_grouped_cov_ci(c8, v8_cells[m_te8], seed=650 + int(nom * 100))
        cov_rows.append({
            "model": "Offline_BIOVYRA_v8_OOF",
            "method": "Split_Conformal_Constant",
            "nominal_coverage": nom,
            "n_cal": len(y8_cal),
            "n_test": len(y8_te),
            "conformal_rank": rk8,
            "empirical_coverage": m_c,
            "cov_ci95_lo": lo_c,
            "cov_ci95_hi": hi_c,
            "mean_width": float(2.0 * q8_c),
            "median_width": float(2.0 * q8_c),
        })
        q8_n, rk8n = _conformal_q(np.abs(y8_cal - p8_cal) / (sd8_cal + eps), alpha)
        hw8n = q8_n * (sd8_te + eps)
        c8n = np.abs(y8_te - p8_te) <= hw8n
        m_cn, lo_cn, hi_cn = _cell_grouped_cov_ci(c8n, v8_cells[m_te8], seed=660 + int(nom * 100))
        cov_rows.append({
            "model": "Offline_BIOVYRA_v8_OOF",
            "method": "Split_Conformal_EnsSD_Normalized",
            "nominal_coverage": nom,
            "n_cal": len(y8_cal),
            "n_test": len(y8_te),
            "conformal_rank": rk8n,
            "empirical_coverage": m_cn,
            "cov_ci95_lo": lo_cn,
            "cov_ci95_hi": hi_cn,
            "mean_width": float(np.mean(2.0 * hw8n)),
            "median_width": float(np.median(2.0 * hw8n)),
        })

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(E6_DIR / "e6_conformal_calibration.csv", index=False)

    # Risk-Coverage Curves WITH 50-draw Random-Retention Control
    rc_rows = []
    for m_label, yt, yp, unc in (
        ("Clean_CellDisjoint_FNN_MC_SD", y_te, te_mu, te_sd),
        ("Offline_BIOVYRA_v8_Ens_SD", y8_te, p8_te, sd8_te),
    ):
        ord_u = np.argsort(unc)  # lowest uncertainty first
        err_corr = float(spearmanr(unc, np.abs(yt - yp))[0])
        rng_rc = np.random.default_rng(88)
        for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            k = int(round(frac * len(yt)))
            sel = ord_u[:k]
            rmse_sel = float(np.sqrt(mean_squared_error(yt[sel], yp[sel])))
            mae_sel = float(mean_absolute_error(yt[sel], yp[sel]))
            # 50-draw random retention control
            rand_rmses = []
            for _ in range(50):
                ridx = rng_rc.choice(len(yt), size=k, replace=False)
                rand_rmses.append(float(np.sqrt(mean_squared_error(yt[ridx], yp[ridx]))))
            rc_rows.append({
                "model": m_label,
                "coverage_retained_frac": frac,
                "n_retained": k,
                "selective_rmse": rmse_sel,
                "selective_mae": mae_sel,
                "random_control_rmse_mean": float(np.mean(rand_rmses)),
                "random_control_rmse_sd": float(np.std(rand_rmses, ddof=1)),
                "unc_abs_err_spearman": err_corr,
            })
    pd.DataFrame(rc_rows).to_csv(E6_DIR / "e6_risk_coverage_with_random_control.csv", index=False)

    summary = {
        "experiment": "E6_clean_conformal_calibration",
        "train_cells": len(tr_cells),
        "cal_cells": len(cal_cells),
        "test_cells": len(te_cells),
        "clean_fnn_test_rmse": float(np.sqrt(mean_squared_error(y_te, te_mu))),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (E6_DIR / "e6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E6 DONE in {summary['elapsed_sec']}s] Clean FNN test RMSE={summary['clean_fnn_test_rmse']:.4f}; conformal + random-retention curves saved.", flush=True)
    return summary


class TobitPathDSPFNN(nn.Module):
    """PathDSP FNN augmented with a learned log-scale parameter for Gaussian Tobit left-censored likelihood."""

    def __init__(self, in_dim: int, init_log_sigma: float = -0.3) -> None:
        super().__init__()
        self.backbone = PathDSPFNN(in_dim)
        self.log_sigma = nn.Parameter(torch.tensor(init_log_sigma, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.backbone(x).squeeze(1)
        sigma = torch.exp(torch.clamp(self.log_sigma, min=-3.0, max=1.5))
        return mu, sigma


def tobit_left_censored_nll(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor, is_cens: torch.Tensor, cap_val: torch.Tensor) -> torch.Tensor:
    """Exact Gaussian Tobit negative log-likelihood for left-censored observations y <= cap_val."""
    # Uncensored: 0.5*((y - mu)/sigma)^2 + log(sigma) + 0.5*log(2*pi)
    z_unc = (y - mu) / sigma
    nll_unc = 0.5 * (z_unc ** 2) + torch.log(sigma) + 0.5 * math.log(2.0 * math.pi)
    # Left-censored: -log Phi((cap_val - mu) / sigma)
    u = (cap_val - mu) / sigma
    # Stable normal CDF via erfc: Phi(u) = 0.5 * erfc(-u / sqrt(2))
    phi = torch.clamp(0.5 * torch.erfc(-u / math.sqrt(2.0)), min=1e-7, max=1.0)
    nll_cen = -torch.log(phi)
    return torch.where(is_cens, nll_cen, nll_unc)


def run_e7_ccle_tobit() -> dict:
    t0 = time.perf_counter()
    E7_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)

    gdsc = build_dataset("GDSC")
    ccle = build_dataset("CCLE")

    # Verify exact CCLE censoring value from source matrix
    y_c_all = ccle.y.astype(np.float64)
    c_min = float(y_c_all.min())
    n_cap_all = int(np.sum(y_c_all <= CCLE_CAP_Y + 1e-3))

    # Load frozen 74 confirmed biologically disjoint CCLE test cells from X5
    x5 = json.loads((ROOT / "experiments" / "X05_identity" / "x5_identity_summary.json").read_text(encoding="utf-8"))
    strict_cells = set(x5["strict_disjoint_ccle_test_cells"])
    shared_drugs = set(x5["shared_drugs_gdsc_ccle"])

    split_df = pd.read_csv(ROOT / "artifacts" / "ccle_adapted" / "split_membership.csv")
    g_split = {p: set(split_df.loc[(split_df["dataset"] == "GDSC") & (split_df["model_split"] == p), "cell"].astype(str)) for p in ("train", "valid", "test")}
    c_split = {p: set(split_df.loc[(split_df["dataset"] == "CCLE") & (split_df["model_split"] == p), "cell"].astype(str)) for p in ("train", "valid", "test")}

    g_cells = gdsc.meta["cell"].astype(str).to_numpy()
    c_cells = ccle.meta["cell"].astype(str).to_numpy()
    c_drugs = ccle.meta["drug"].astype(str).to_numpy()
    g_idx = {p: np.flatnonzero(np.isin(g_cells, list(g_split[p]))) for p in ("train", "valid", "test")}
    c_idx = {p: np.flatnonzero(np.isin(c_cells, list(c_split[p]))) for p in ("train", "valid", "test")}

    # Strictly filter CCLE test to the 74 confirmed biologically disjoint cells (1,641 pairs)
    strict_mask = np.isin(c_cells[c_idx["test"]], list(strict_cells))
    c_te_idx = c_idx["test"][strict_mask]
    y_te = ccle.y[c_te_idx].astype(np.float64)
    drugs_te = c_drugs[c_te_idx]
    cells_te = c_cells[c_te_idx]
    is_cens_te = y_te <= (CCLE_CAP_Y + 1e-3)
    is_shared_te = np.isin(drugs_te, list(shared_drugs))

    d_map_te = {d: i for i, d in enumerate(sorted(set(drugs_te.tolist())))}
    c_map_te = {c: i for i, c in enumerate(sorted(set(cells_te.tolist())))}
    d_idx_te = np.array([d_map_te[d] for d in drugs_te], dtype=np.int64)
    c_idx_te = np.array([c_map_te[c] for c in cells_te], dtype=np.int64)

    # Align features strictly on training splits
    common, drug_names, cell_names, selected_groups, group_by_name = build_feature_layout(gdsc, ccle)
    g_dm, g_cm, _, _ = fit_source_features(gdsc, g_idx["train"], drug_names, cell_names, group_by_name)
    c_dm, c_cm, _, _ = fit_source_features(ccle, c_idx["train"], drug_names, cell_names, group_by_name)

    Xg_tr = materialize_pairs(gdsc, g_idx["train"], g_dm, g_cm).astype(np.float32)
    Xg_va = materialize_pairs(gdsc, g_idx["valid"], g_dm, g_cm).astype(np.float32)
    Xg_te = materialize_pairs(gdsc, g_idx["test"], g_dm, g_cm).astype(np.float32)
    Xc_tr = materialize_pairs(ccle, c_idx["train"], c_dm, c_cm).astype(np.float32)
    Xc_va = materialize_pairs(ccle, c_idx["valid"], c_dm, c_cm).astype(np.float32)
    Xc_te = materialize_pairs(ccle, c_te_idx, c_dm, c_cm).astype(np.float32)

    yg_tr = gdsc.y[g_idx["train"]].astype(np.float64)
    yg_va = gdsc.y[g_idx["valid"]].astype(np.float64)
    yg_te = gdsc.y[g_idx["test"]].astype(np.float64)
    yc_tr = ccle.y[c_idx["train"]].astype(np.float64)
    yc_va = ccle.y[c_idx["valid"]].astype(np.float64)

    # Per-source per-drug target z-references fit strictly on train splits
    g_ref = fit_target_references(gdsc, g_idx["train"])
    c_ref = fit_target_references(ccle, c_idx["train"])
    zg_tr, _ = target_z(gdsc, g_idx["train"], g_ref)
    zg_va, _ = target_z(gdsc, g_idx["valid"], g_ref)
    zc_tr, _ = target_z(ccle, c_idx["train"], c_ref)
    zc_va, _ = target_z(ccle, c_idx["valid"], c_ref)

    def _cap_z_vec(pair_rows: np.ndarray, ref: dict) -> np.ndarray:
        fb = ref["__source_fallback__"]
        out = np.empty(len(pair_rows), dtype=np.float32)
        for k, r_i in enumerate(pair_rows):
            r = ref.get(normalize_id(ccle.meta.iloc[r_i]["drug"]), fb)
            out[k] = (CCLE_CAP_Y - r["mean"]) / r["scale"]
        return out

    # Per-row censoring masks and z-scale cap values for CCLE train & val
    cens_c_tr = (yc_tr <= CCLE_CAP_Y + 1e-3)
    cens_c_va = (yc_va <= CCLE_CAP_Y + 1e-3)
    cap_zc_tr = _cap_z_vec(c_idx["train"], c_ref)
    cap_zc_va = _cap_z_vec(c_idx["valid"], c_ref)

    def _fit_ccle_model(mode: str, *, use_tobit: bool, seed: int = 2027, init_state: dict | None = None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = TobitPathDSPFNN(Xg_tr.shape[1])
        if init_state is not None:
            net.backbone.load_state_dict(copy.deepcopy(init_state))
        else:
            for m in net.backbone.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        opt = torch.optim.AdamW(net.parameters(), lr=6e-4 if init_state is None else 3e-4, weight_decay=1e-4)

        best_vl, best_st, stale = float("inf"), copy.deepcopy(net.state_dict()), 0
        bs = 512
        for ep in range(32):
            net.train()
            if mode == "ccle_only":
                ord_c = torch.randperm(len(Xc_tr))
                for s in range(0, len(Xc_tr), bs):
                    bi = ord_c[s : s + bs].numpy()
                    opt.zero_grad(set_to_none=True)
                    mu, sig = net(torch.from_numpy(Xc_tr[bi]))
                    yb = torch.from_numpy(zc_tr[bi])
                    if use_tobit:
                        loss = tobit_left_censored_nll(mu, sig, yb, torch.from_numpy(cens_c_tr[bi]), torch.from_numpy(cap_zc_tr[bi])).mean()
                    else:
                        loss = torch.nn.functional.mse_loss(mu, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            elif mode == "naive_pooled":
                X_all = np.vstack([Xg_tr, Xc_tr])
                y_all = np.concatenate([yg_tr, yc_tr]).astype(np.float32)
                ord_a = torch.randperm(len(X_all))
                for s in range(0, len(X_all), bs):
                    bi = ord_a[s : s + bs].numpy()
                    opt.zero_grad(set_to_none=True)
                    mu, _ = net(torch.from_numpy(X_all[bi]))
                    loss = torch.nn.functional.mse_loss(mu, torch.from_numpy(y_all[bi]))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            elif mode == "joint_50_50":
                n_steps = max(len(Xg_tr), len(Xc_tr)) // bs
                rng_e = np.random.default_rng(seed + ep)
                for _ in range(n_steps):
                    ig = rng_e.integers(0, len(Xg_tr), size=bs)
                    ic = rng_e.integers(0, len(Xc_tr), size=bs)
                    opt.zero_grad(set_to_none=True)
                    mug, sig = net(torch.from_numpy(Xg_tr[ig]))
                    muc, _ = net(torch.from_numpy(Xc_tr[ic]))
                    if use_tobit:
                        lg = (0.5 * ((torch.from_numpy(zg_tr[ig]) - mug) / sig) ** 2 + torch.log(sig) + 0.5 * math.log(2.0 * math.pi)).mean()
                        lc = tobit_left_censored_nll(muc, sig, torch.from_numpy(zc_tr[ic]), torch.from_numpy(cens_c_tr[ic]), torch.from_numpy(cap_zc_tr[ic])).mean()
                    else:
                        lg = torch.nn.functional.mse_loss(mug, torch.from_numpy(zg_tr[ig]))
                        lc = torch.nn.functional.mse_loss(muc, torch.from_numpy(zc_tr[ic]))
                    loss = 0.50 * lg + 0.50 * lc
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()

            net.eval()
            with torch.no_grad():
                muc_v, sig_v = net(torch.from_numpy(Xc_va))
                if mode == "naive_pooled":
                    vl = float(torch.sqrt(torch.mean((muc_v - torch.from_numpy(yc_va.astype(np.float32))) ** 2)))
                elif use_tobit:
                    vl = float(tobit_left_censored_nll(muc_v, sig_v, torch.from_numpy(zc_va), torch.from_numpy(cens_c_va), torch.from_numpy(cap_zc_va)).mean())
                else:
                    vl = float(torch.sqrt(torch.mean((muc_v - torch.from_numpy(zc_va)) ** 2)))
            if vl < best_vl - 1e-4:
                best_vl, best_st, stale = vl, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= 8:
                    break
        net.load_state_dict(best_st)
        net.eval()
        with torch.no_grad():
            muc_te, sig_z = net(torch.from_numpy(Xc_te))
            mug_te, _ = net(torch.from_numpy(Xg_te))
            muc_te_np = muc_te.numpy().astype(np.float64)
            mug_te_np = mug_te.numpy().astype(np.float64)
            sig_z_val = float(sig_z.item())
        if mode == "naive_pooled":
            p_c = muc_te_np
            p_g = mug_te_np
            # Estimate residual scale on uncensored val for Tobit NLL evaluation
            with torch.no_grad():
                pv_c = net(torch.from_numpy(Xc_va))[0].numpy().astype(np.float64)
            sig_c_vec = np.full(len(p_c), max(0.15, float(np.std(yc_va[~cens_c_va] - pv_c[~cens_c_va]))))
        else:
            p_c_arr, _ = inverse_target_z(ccle, c_te_idx, muc_te_np, c_ref)
            p_g_arr, _ = inverse_target_z(gdsc, g_idx["test"], mug_te_np, g_ref)
            p_c = p_c_arr.astype(np.float64)
            p_g = p_g_arr.astype(np.float64)
            fb_c = c_ref["__source_fallback__"]
            if not use_tobit:
                with torch.no_grad():
                    pv_z = net(torch.from_numpy(Xc_va))[0].numpy().astype(np.float64)
                sig_z_val = max(0.15, float(np.std(zc_va[~cens_c_va] - pv_z[~cens_c_va])))
            sig_c_vec = np.array([sig_z_val * float(c_ref.get(normalize_id(d), fb_c)["scale"]) for d in drugs_te], dtype=np.float64)
        return p_c, p_g, sig_c_vec

    # 1. Zero-Shot GDSC FNN (saved serving model evaluated cleanly with zero CCLE labels)
    g_model, g_meta = load_model_bundle(ROOT / "artifacts")
    g_med = np.asarray(g_meta["imputation_medians"], dtype=np.float32)
    g_mean = np.asarray(g_meta["scaler_means"], dtype=np.float32)
    g_scale = np.asarray(g_meta["scaler_scales"], dtype=np.float32)
    p_zero = predict_scaled(g_model, standardize_transform(ccle.X[c_te_idx], g_med, g_mean, g_scale)).astype(np.float64)
    p_zero_g = predict_scaled(g_model, standardize_transform(gdsc.X[g_idx["test"]], g_med, g_mean, g_scale)).astype(np.float64)
    sig_zero = np.full(len(y_te), 0.55)

    # 2. CCLE Per-Drug Train Mean
    c_drug_means = {}
    for d in np.unique(c_drugs[c_idx["train"]]):
        c_drug_means[d] = float(yc_tr[c_drugs[c_idx["train"]] == d].mean())
    c_glob = float(yc_tr.mean())
    p_dmean = np.array([c_drug_means.get(d, c_glob) for d in drugs_te], dtype=np.float64)
    sig_dmean = np.full(len(y_te), float(np.std(yc_va[~cens_c_va] - np.array([c_drug_means.get(d, c_glob) for d in c_drugs[c_idx["valid"]][~cens_c_va]]))))

    # Train GDSC source backbone (on GDSC train only) for fair Fine-Tuned initialization
    torch.manual_seed(2027)
    g_base = PathDSPFNN(Xg_tr.shape[1])
    for m in g_base.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    opt_g = torch.optim.AdamW(g_base.parameters(), lr=4e-4, weight_decay=1e-4)
    g_ld = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(Xg_tr), torch.from_numpy(zg_tr.reshape(-1, 1))), batch_size=256, shuffle=True)
    for _ in range(25):
        g_base.train()
        for xb, yb in g_ld:
            opt_g.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(g_base(xb), yb).backward()
            opt_g.step()
    g_init_state = copy.deepcopy(g_base.state_dict())

    methods_out = {
        "Zero-Shot GDSC FNN": (p_zero, p_zero_g, sig_zero),
        "CCLE Per-Drug Train Mean": (p_dmean, np.full(len(yg_te), float(yg_tr.mean())), sig_dmean),
        "Naive Pooled FNN (MSE)": _fit_ccle_model("naive_pooled", use_tobit=False, seed=101),
        "CCLE-Only FNN (MSE)": _fit_ccle_model("ccle_only", use_tobit=False, seed=102),
        "CCLE-Only FNN (Tobit Left-Censored)": _fit_ccle_model("ccle_only", use_tobit=True, seed=103),
        "GDSC Fine-Tuned FNN (MSE)": _fit_ccle_model("ccle_only", use_tobit=False, seed=104, init_state=g_init_state),
        "GDSC Fine-Tuned FNN (Tobit Left-Censored)": _fit_ccle_model("ccle_only", use_tobit=True, seed=105, init_state=g_init_state),
        "Joint Calibrated 50/50 (MSE)": _fit_ccle_model("joint_50_50", use_tobit=False, seed=106),
        "Joint Calibrated 50/50 (Tobit Left-Censored)": _fit_ccle_model("joint_50_50", use_tobit=True, seed=107),
    }

    rows = []
    oof_save = pd.DataFrame({"drug": drugs_te, "cell": cells_te, "actual": y_te, "is_left_censored_8uM": is_cens_te.astype(int), "is_shared_drug": is_shared_te.astype(int)})
    for name, (pc, pg, sig_c) in methods_out.items():
        # Recorded-scale prediction capped at measurable lower floor y >= -0.9031 (IC50 <= 8 uM)
        pc_cap = np.maximum(pc, CCLE_CAP_Y)
        unc_m = ~is_cens_te
        # Probability of being left-censored: P(Y_latent <= cap) = Phi((cap - mu) / sigma)
        prob_cens = norm.cdf((CCLE_CAP_Y - pc) / np.maximum(sig_c, 0.05))
        auroc_c = float(roc_auc_score(is_cens_te.astype(int), prob_cens))
        brier_c = float(brier_score_loss(is_cens_te.astype(int), prob_cens))
        # Exact Gaussian Tobit NLL per observation on all 1,641 test pairs
        nll_unc = 0.5 * ((y_te[unc_m] - pc[unc_m]) / sig_c[unc_m]) ** 2 + np.log(sig_c[unc_m]) + 0.5 * math.log(2.0 * math.pi)
        nll_cen = -np.log(np.clip(prob_cens[is_cens_te], 1e-7, 1.0))
        mean_tobit_nll = float((nll_unc.sum() + nll_cen.sum()) / len(y_te))

        rows.append({
            "method": name,
            "uncensored_n": int(unc_m.sum()),
            "uncensored_rmse": float(np.sqrt(mean_squared_error(y_te[unc_m], pc[unc_m]))),
            "uncensored_mae": float(mean_absolute_error(y_te[unc_m], pc[unc_m])),
            "cap_aligned_all1641_rmse": float(np.sqrt(mean_squared_error(y_te, pc_cap))),
            "cap_aligned_all1641_mae": float(mean_absolute_error(y_te, pc_cap)),
            "cap_aligned_all1641_r2": float(r2_score(y_te, pc_cap)),
            "raw_all1641_rmse": float(np.sqrt(mean_squared_error(y_te, pc))),
            "censor_auroc": auroc_c,
            "censor_brier": brier_c,
            "tobit_nll_all1641": mean_tobit_nll,
            "shared6_unc_rmse": float(np.sqrt(mean_squared_error(y_te[unc_m & is_shared_te], pc[unc_m & is_shared_te]))),
            "novel17_unc_rmse": float(np.sqrt(mean_squared_error(y_te[unc_m & (~is_shared_te)], pc[unc_m & (~is_shared_te)]))),
            "shared6_cap_rmse": float(np.sqrt(mean_squared_error(y_te[is_shared_te], pc_cap[is_shared_te]))),
            "novel17_cap_rmse": float(np.sqrt(mean_squared_error(y_te[~is_shared_te], pc_cap[~is_shared_te]))),
            "gdsc_source_retention_rmse": float(np.sqrt(mean_squared_error(yg_te, pg))),
        })
        safe_col = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("-", "_")
        oof_save[f"pred_{safe_col}"] = np.round(pc, 6)
        oof_save[f"pred_cap_{safe_col}"] = np.round(pc_cap, 6)
        print(f"[E7] {name:44s} | UncRMSE={rows[-1]['uncensored_rmse']:.4f} | CapRMSE={rows[-1]['cap_aligned_all1641_rmse']:.4f} | TobitNLL={mean_tobit_nll:.4f} | CensAUC={auroc_c:.4f} | GDSC={rows[-1]['gdsc_source_retention_rmse']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(E7_DIR / "e7_ccle_tobit_comparison.csv", index=False)
    oof_save.to_csv(E7_DIR / "e7_ccle_test_predictions.csv", index=False)

    # Paired two-way cluster bootstrap CIs for Joint vs Target-Only and Fine-Tuned (both cap-aligned & uncensored!)
    ci_pairs = [
        ("Joint Calibrated 50/50 (Tobit Left-Censored)", "CCLE-Only FNN (Tobit Left-Censored)"),
        ("Joint Calibrated 50/50 (Tobit Left-Censored)", "GDSC Fine-Tuned FNN (Tobit Left-Censored)"),
        ("Joint Calibrated 50/50 (Tobit Left-Censored)", "Joint Calibrated 50/50 (MSE)"),
        ("Joint Calibrated 50/50 (MSE)", "CCLE-Only FNN (MSE)"),
        ("Joint Calibrated 50/50 (MSE)", "GDSC Fine-Tuned FNN (MSE)"),
        ("Joint Calibrated 50/50 (Tobit Left-Censored)", "Zero-Shot GDSC FNN"),
    ]
    ci_rows = []
    unc_m = ~is_cens_te
    for idx_p, (ma, mb) in enumerate(ci_pairs):
        pa_raw, _, _ = methods_out[ma]
        pb_raw, _, _ = methods_out[mb]
        pa_cap, pb_cap = np.maximum(pa_raw, CCLE_CAP_Y), np.maximum(pb_raw, CCLE_CAP_Y)
        b_cap = twoway_cluster_bootstrap_delta_rmse(y_te, pa_cap, pb_cap, d_idx_te, c_idx_te, B=2000, seed=7000 + idx_p)
        b_unc = twoway_cluster_bootstrap_delta_rmse(y_te[unc_m], pa_raw[unc_m], pb_raw[unc_m], d_idx_te[unc_m], c_idx_te[unc_m], B=2000, seed=7100 + idx_p)
        ci_rows.append({
            "model_a": ma,
            "model_b": mb,
            "cap_all1641_delta_rmse": b_cap["delta_rmse"],
            "cap_ci95_lo": b_cap["ci95_lo"],
            "cap_ci95_hi": b_cap["ci95_hi"],
            "cap_p_raw": b_cap["p_raw"],
            "unc705_delta_rmse": b_unc["delta_rmse"],
            "unc_ci95_lo": b_unc["ci95_lo"],
            "unc_ci95_hi": b_unc["ci95_hi"],
            "unc_p_raw": b_unc["p_raw"],
        })
    pd.DataFrame(ci_rows).to_csv(E7_DIR / "e7_paired_bootstrap_cis.csv", index=False)

    summary = {
        "experiment": "E7_censor_aware_tobit_ccle_adaptation",
        "verified_ccle_min_y": c_min,
        "theoretical_cap_minus_log10_8uM": CCLE_CAP_Y,
        "ccle_total_pairs": int(len(y_c_all)),
        "ccle_total_left_censored": n_cap_all,
        "strict_74cell_test_pairs": int(len(y_te)),
        "strict_74cell_uncensored": int((~is_cens_te).sum()),
        "strict_74cell_left_censored": int(is_cens_te.sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (E7_DIR / "e7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E7 DONE in {summary['elapsed_sec']}s] Censor-aware Tobit CCLE comparison + paired CIs saved.", flush=True)
    return summary


if __name__ == "__main__":
    run_e6_conformal()
    run_e7_ccle_tobit()
