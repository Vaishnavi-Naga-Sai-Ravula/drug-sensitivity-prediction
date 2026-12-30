"""Q1 Revision Phase 2: X1 Matched GDSC Table, X7 Strong DrEval Baselines, & X2 Controlled Ablations (A1-A14).

Runs on the EXACT Repeat-1 10-fold GDSC split (seed=42, N=37,732 pairs) with zero leakage,
saving all OOF predictions and summary tables under:
  - experiments/X01_matched/
  - experiments/X07_baselines/
  - experiments/X02_ablation/

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import xgboost as xgb

from train_v7_paper_fusion import (
    fit_additive_biases,
    load_enriched_gdsc,
    _solve_loo_bma_fast,
    _std_mat,
    _torch_batched_loocv_krr,
    _torch_median_pos,
)
from run_v8_aux9_local_fusion import _load_aux9_block, _fit_simplex, _outer_cv_bilevel

V7_ZIP = Path(
    r"C:/Users/vaish/.gemini/antigravity/brain/083c3f52-29ad-4746-8bb3-3170ab9b0c99/.user_uploaded/media_1797247667788_68764d87.zip"
)
X1_DIR = ROOT / "experiments" / "X01_matched"
X7_DIR = ROOT / "experiments" / "X07_baselines"
X2_DIR = ROOT / "experiments" / "X02_ablation"


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(yt, yp))
    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
        "spearman": float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def fit_biased_als_mf(
    Y_tr: np.ndarray, M: np.ndarray, rank: int = 20, reg: float = 1.5, n_iter: int = 18, seed: int = 42
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Regularized Biased Matrix Factorization (ALS) strictly on training entries M."""
    n_d, n_c = Y_tr.shape
    mu = float(Y_tr[M].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    R = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
    rng = np.random.default_rng(seed)
    U = rng.normal(0.0, 0.05, size=(n_d, rank))
    V = rng.normal(0.0, 0.05, size=(n_c, rank))
    eye_r = reg * np.eye(rank)
    for _ in range(n_iter):
        for i in range(n_d):
            obs = np.flatnonzero(M[i])
            if len(obs) == 0:
                continue
            Vo = V[obs]
            U[i] = np.linalg.solve(Vo.T @ Vo + eye_r, Vo.T @ R[i, obs])
        for j in range(n_c):
            obs = np.flatnonzero(M[:, j])
            if len(obs) == 0:
                continue
            Uo = U[obs]
            V[j] = np.linalg.solve(Uo.T @ Uo + eye_r, Uo.T @ R[obs, j])
    return mu, bd, bc, U, V


# Worker globals for fast parallel Repeat-1 controlled kernel ablations (A1-A8)
_W_DATA = None
_W_R_AUX = None
_W_X_AUX_S = None


def _init_ablation_worker(r_aux: np.ndarray, x_aux_s: np.ndarray) -> None:
    global _W_DATA, _W_R_AUX, _W_X_AUX_S
    torch.set_num_threads(2)
    _W_DATA = load_enriched_gdsc(bio_bundle=None)
    _W_R_AUX = r_aux
    _W_X_AUX_S = x_aux_s


def _run_ablation_fold(args: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    fold, tr, te = args
    data = _W_DATA
    R_aux_res = _W_R_AUX
    X_aux9_s = _W_X_AUX_S
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    n_aux = R_aux_res.shape[0]

    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[data.d_idx[tr], data.c_idx[tr]] = True
    Y_tr[data.d_idx[tr], data.c_idx[tr]] = data.y[tr]
    mu = float(data.y[tr].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
    di_te, ci_te = data.d_idx[te], data.c_idx[te]
    base_te = mu + bd[di_te] + bc[ci_te]

    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)

    # Pre-build biological tensor blocks
    t_exp = torch.tensor(data.X_exp_s, dtype=dtype)
    t_mut = torch.tensor(data.X_mut_s, dtype=dtype)
    t_cnv = torch.tensor(data.X_cnv_s, dtype=dtype)
    t_rb = torch.tensor(data.X_rb_s, dtype=dtype)
    t_dr = torch.tensor(data.X_dr_rb, dtype=dtype)
    t_lin = torch.tensor(data.X_lineage, dtype=dtype)
    t_cr = torch.tensor(data.X_crispr_s, dtype=dtype)
    t_aux = torch.tensor(X_aux9_s, dtype=dtype)
    tcr_all = torch.tensor(data.target_cr_mat, dtype=dtype)

    # Cell-EASE response fill WITHOUT Aux9 (144 drugs) and WITH Aux9 (153 drugs)
    def ease_fill(R_in: np.ndarray, lam: float = 3.0) -> np.ndarray:
        Gc = R_in.T @ R_in
        Pc = np.linalg.inv(Gc + lam * np.eye(n_c))
        Bc = Pc / (-np.diag(Pc))[None, :]
        np.fill_diagonal(Bc, 0.0)
        return R_in @ Bc

    R_ease_144 = ease_fill(R_obs, 3.0)
    R_fill_144 = np.where(M, R_obs, R_ease_144)

    R_ext = np.vstack([R_obs, R_aux_res])
    R_ease_153 = ease_fill(R_ext, 3.0)[:n_d]
    R_fill_153 = np.vstack([np.where(M, R_obs, R_ease_153), R_aux_res])

    Rf144_t = torch.tensor(R_fill_144, dtype=dtype)
    Rf153_t = torch.tensor(R_fill_153, dtype=dtype)

    def make_bio_kernel(blocks: list[torch.Tensor], weights: list[float], obs_t: torch.Tensor, yc: torch.Tensor, yn: torch.Tensor, use_tcr: bool, drug_i: int) -> torch.Tensor:
        Kb = torch.zeros((n_c, n_c), dtype=dtype)
        wsum = sum(weights)
        for blk, bw_m in zip(blocks, weights):
            Xo = blk.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
            rb_w = rc ** 3.0
            rb_w = rb_w / (rb_w.mean() + 1e-8)
            Bw = blk * torch.sqrt(rb_w)[None, :]
            D2b = torch.cdist(Bw, Bw, p=2.0).pow(2)
            Kb = Kb + (bw_m / wsum) * torch.exp(-D2b / (_torch_median_pos(D2b) + 1e-8))
        if use_tcr:
            tcr_i = tcr_all[drug_i]
            if tcr_i[:, 3].sum() > 20:
                D2t = torch.cdist(tcr_i[:, :3], tcr_i[:, :3], p=2.0).pow(2)
                Kb = 0.88 * Kb + 0.12 * torch.exp(-D2t / (_torch_median_pos(D2t) + 1e-8))
        return Kb

    ablation_keys = [
        "A1_inductive_base5",
        "A2_inductive_plus_crispr",
        "A3_inductive_plus_diffrank",
        "A4_inductive_plus_rebuilt_lin",
        "A5_ard_rbf_base5",
        "A6_ard_multikernel_base5",
        "A7_ard_multikernel_enriched_bio",
        "A8_ard_multikernel_enriched_bio_aux9",
    ]
    R_out = {k: np.zeros((n_d, n_c), dtype=np.float64) for k in ablation_keys}

    for i in range(n_d):
        obs = np.flatnonzero(M[i])
        if len(obs) < 5:
            continue
        yi_np = R_obs[i, obs]
        obs_t = torch.tensor(obs, dtype=torch.long)
        yi_t = torch.tensor(yi_np, dtype=dtype)
        yc = yi_t - yi_t.mean()
        yn = torch.sqrt((yc * yc).sum()) + 1e-12

        # Biological kernels progressively adding views (A1 -> A4)
        Kb_base5 = make_bio_kernel([t_exp, t_mut, t_cnv], [0.50, 0.28, 0.22], obs_t, yc, yn, False, i)
        Kb_crispr = make_bio_kernel([t_exp, t_mut, t_cnv, t_cr], [0.40, 0.22, 0.18, 0.20], obs_t, yc, yn, True, i)
        Kb_dr = make_bio_kernel([t_exp, t_mut, t_cnv, t_cr, t_dr], [0.30, 0.18, 0.14, 0.18, 0.20], obs_t, yc, yn, True, i)
        Kb_full = make_bio_kernel([t_exp, t_mut, t_cnv, t_rb, t_dr, t_lin, t_cr], [0.22, 0.12, 0.10, 0.20, 0.14, 0.10, 0.12], obs_t, yc, yn, True, i)
        Kb_full_aux = make_bio_kernel([t_exp, t_mut, t_cnv, t_rb, t_dr, t_lin, t_cr, t_aux], [0.20, 0.11, 0.09, 0.18, 0.12, 0.09, 0.10, 0.11], obs_t, yc, yn, True, i)

        # Evaluate A1-A4 (pure inductive biological KRR, ZERO response-history similarity!)
        K_ind = torch.stack([Kb_base5, Kb_crispr, Kb_dr, Kb_full], dim=0)
        _, _, _, full_ind = _torch_batched_loocv_krr(K_ind, obs_t, yi_t, alphas_t)
        full_ind_np = full_ind.cpu().numpy()
        R_out["A1_inductive_base5"][i] = full_ind_np[:, 0]
        R_out["A2_inductive_plus_crispr"][i] = full_ind_np[:, 1]
        R_out["A3_inductive_plus_diffrank"][i] = full_ind_np[:, 2]
        R_out["A4_inductive_plus_rebuilt_lin"][i] = full_ind_np[:, 3]

        # Response-profile similarity without Aux9 (143 other drugs)
        keep144 = torch.tensor([k for k in range(n_d) if k != i], dtype=torch.long)
        prof144 = Rf144_t.index_select(0, keep144).T
        Po = prof144.index_select(0, obs_t)
        Pc = Po - Po.mean(dim=0, keepdim=True)
        r144 = torch.abs((Pc.T @ yc) / (torch.sqrt((Pc * Pc).sum(dim=0)) * yn + 1e-12))

        def build_resp_kernels(p_mat: torch.Tensor, r_vec: torch.Tensor, Kb_mat: torch.Tensor, rbf_only: bool) -> torch.Tensor:
            Ks = []
            for pw_exp, bw, sg in ((1.8, 0.22, 1.0), (2.8, 0.28, 1.0), (3.8, 0.34, 0.8)):
                wd = r_vec ** pw_exp
                wd = wd / (wd.mean() + 1e-8)
                Pw = p_mat * torch.sqrt(wd)[None, :]
                D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
                K_rbf = torch.exp(-D2 / (_torch_median_pos(D2) * sg + 1e-8))
                if rbf_only:
                    Kp = K_rbf
                else:
                    D1 = torch.cdist(Pw, Pw, p=1.0)
                    D = torch.sqrt(D2 + 1e-12)
                    s3 = np.sqrt(3.0) * D / (_torch_median_pos(D) * sg + 1e-8)
                    K_mat = (1.0 + s3) * torch.exp(-s3)
                    Kp = (
                        0.35 * K_mat
                        + 0.35 * torch.exp(-D1 / (_torch_median_pos(D1) * sg + 1e-8))
                        + 0.20 * K_rbf
                        + 0.30 * (Pw @ Pw.T) / Pw.shape[1]
                    )
                Ks.append(Kp + bw * Kb_mat)
            return torch.stack(Ks, dim=0)

        for key, Kb_use, rbf_only in (
            ("A5_ard_rbf_base5", Kb_base5, True),
            ("A6_ard_multikernel_base5", Kb_base5, False),
            ("A7_ard_multikernel_enriched_bio", Kb_full, False),
        ):
            Kb_stack = build_resp_kernels(prof144, r144, Kb_use, rbf_only)
            _, mses_t, loo_t, full_t = _torch_batched_loocv_krr(Kb_stack, obs_t, yi_t, alphas_t)
            wk = _solve_loo_bma_fast(loo_t.cpu().numpy(), yi_np, mses_t.cpu().numpy())
            R_out[key][i] = full_t.cpu().numpy() @ wk

        # A8: + Aux9 (152 other drugs + X_aux9_s bio block)
        keep153 = torch.tensor([k for k in range(n_d + n_aux) if k != i], dtype=torch.long)
        prof153 = Rf153_t.index_select(0, keep153).T
        Po2 = prof153.index_select(0, obs_t)
        Pc2 = Po2 - Po2.mean(dim=0, keepdim=True)
        r153 = torch.abs((Pc2.T @ yc) / (torch.sqrt((Pc2 * Pc2).sum(dim=0)) * yn + 1e-12))
        Kb_stack_a8 = build_resp_kernels(prof153, r153, Kb_full_aux, False)
        _, mses_t, loo_t, full_t = _torch_batched_loocv_krr(Kb_stack_a8, obs_t, yi_t, alphas_t)
        wk = _solve_loo_bma_fast(loo_t.cpu().numpy(), yi_np, mses_t.cpu().numpy())
        R_out["A8_ard_multikernel_enriched_bio_aux9"][i] = full_t.cpu().numpy() @ wk

    preds = {k: base_te + R_out[k][di_te, ci_te] for k in ablation_keys}
    return fold, te, preds


def main() -> None:
    t0 = time.perf_counter()
    X1_DIR.mkdir(parents=True, exist_ok=True)
    X7_DIR.mkdir(parents=True, exist_ok=True)
    X2_DIR.mkdir(parents=True, exist_ok=True)

    data = load_enriched_gdsc(bio_bundle=None)
    R_aux_res, X_aux9_s, extra_drugs = _load_aux9_block(data.drug_ids, data.cell_ids)
    n = len(data.y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)
    y = data.y

    # Build exact 1,031-d PathDSP matrix (N, 1031)
    X_1031 = np.hstack([data.drug_features[data.d_idx], data.cell_features[data.c_idx]]).astype(np.float32)

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    splits = list(kf.split(np.arange(n)))

    # =========================================================================
    # PART 1: X7 Strong Simple & Classical Baselines (DrEval 2026) on Repeat-1
    # =========================================================================
    print("[X7] Running 8 strong simple & classical baselines on Repeat-1 10-fold GDSC (N=37,732)...", flush=True)
    x7_models = [
        "global_mean",
        "drug_mean",
        "cell_mean",
        "additive_drug_cell_ridge",
        "biased_als_mf_r20",
        "ridge_1031",
        "xgboost_1031",
        "catboost_1031",
    ]
    x7_oof = {m: np.zeros(n, dtype=np.float64) for m in x7_models}
    fold_ids = np.zeros(n, dtype=np.int64)

    for fold_idx, (tr, te) in enumerate(splits, start=1):
        tf = time.perf_counter()
        fold_ids[te] = fold_idx
        di_tr, ci_tr = data.d_idx[tr], data.c_idx[tr]
        di_te, ci_te = data.d_idx[te], data.c_idx[te]
        y_tr = y[tr]

        # 1. Global mean
        mu = float(y_tr.mean())
        x7_oof["global_mean"][te] = mu

        # 2. Drug mean
        d_means = np.full(n_d, mu, dtype=np.float64)
        for i in range(n_d):
            sel = di_tr == i
            if np.any(sel):
                d_means[i] = float(y_tr[sel].mean())
        x7_oof["drug_mean"][te] = d_means[di_te]

        # 3. Cell mean
        c_means = np.full(n_c, mu, dtype=np.float64)
        for j in range(n_c):
            sel = ci_tr == j
            if np.any(sel):
                c_means[j] = float(y_tr[sel].mean())
        x7_oof["cell_mean"][te] = c_means[ci_te]

        # 4. Additive Drug + Cell Ridge
        M = np.zeros((n_d, n_c), dtype=bool)
        Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
        M[di_tr, ci_tr] = True
        Y_tr[di_tr, ci_tr] = y_tr
        bd, bc = fit_additive_biases(Y_tr, M, mu)
        x7_oof["additive_drug_cell_ridge"][te] = mu + bd[di_te] + bc[ci_te]

        # 5. Biased ALS Matrix Factorization (rank=20)
        mu_mf, bd_mf, bc_mf, U, V = fit_biased_als_mf(Y_tr, M, rank=20, reg=1.5, n_iter=18, seed=42 + fold_idx)
        x7_oof["biased_als_mf_r20"][te] = mu_mf + bd_mf[di_te] + bc_mf[ci_te] + np.sum(U[di_te] * V[ci_te], axis=1)

        # Standardize 1,031 features strictly on training fold
        xm = X_1031[tr].mean(axis=0)
        xs = X_1031[tr].std(axis=0)
        xs = np.where(xs < 1e-8, 1.0, xs)
        Xtr_s = (X_1031[tr] - xm) / xs
        Xte_s = (X_1031[te] - xm) / xs

        # 6. Ridge (1,031 features, exact fast inner-CV via Cholesky over 1031x1031 Gram)
        XtX = (Xtr_s.T @ Xtr_s).astype(np.float64)
        Xty = (Xtr_s.T @ y_tr).astype(np.float64)
        # Fast 90/10 inner validation for alpha selection strictly inside tr
        iv_n = max(1000, len(Xtr_s) // 10)
        Xtr_i, ytr_i = Xtr_s[iv_n:], y_tr[iv_n:]
        Xva_i, yva_i = Xtr_s[:iv_n], y_tr[:iv_n]
        XtX_i = (Xtr_i.T @ Xtr_i).astype(np.float64)
        Xty_i = (Xtr_i.T @ ytr_i).astype(np.float64)
        eye_p = np.eye(Xtr_s.shape[1], dtype=np.float64)
        best_a, best_vm = 1000.0, 1e18
        for a in (50.0, 250.0, 1000.0, 4000.0, 15000.0):
            w_i = np.linalg.solve(XtX_i + a * eye_p, Xty_i)
            vm = float(np.mean((yva_i - (mu + Xva_i @ w_i)) ** 2))
            if vm < best_vm:
                best_vm, best_a = vm, a
        w_full = np.linalg.solve(XtX + best_a * eye_p, Xty - mu * Xtr_s.sum(axis=0))
        x7_oof["ridge_1031"][te] = mu + Xte_s @ w_full

        # 7. XGBoost (1,031 features, fast hist, all CPU cores)
        xm_reg = xgb.XGBRegressor(
            n_estimators=380,
            max_depth=6,
            max_bin=128,
            learning_rate=0.07,
            subsample=0.8,
            colsample_bytree=0.4,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=42 + fold_idx,
            verbosity=0,
        )
        xm_reg.fit(Xtr_s, y_tr)
        x7_oof["xgboost_1031"][te] = xm_reg.predict(Xte_s)

        # 8. CatBoost (1,031 features, fast rsm=0.4 + border_count=64, all CPU cores)
        cb_reg = CatBoostRegressor(
            iterations=450,
            depth=6,
            learning_rate=0.08,
            l2_leaf_reg=3.0,
            rsm=0.4,
            border_count=64,
            random_seed=42 + fold_idx,
            thread_count=-1,
            verbose=0,
        )
        cb_reg.fit(Xtr_s, y_tr)
        x7_oof["catboost_1031"][te] = cb_reg.predict(Xte_s)

        print(
            f"  [X7 Fold {fold_idx:2d}/10 in {time.perf_counter()-tf:.1f}s] "
            f"Add={np.sqrt(mean_squared_error(y[te], x7_oof['additive_drug_cell_ridge'][te])):.4f} | "
            f"MF={np.sqrt(mean_squared_error(y[te], x7_oof['biased_als_mf_r20'][te])):.4f} | "
            f"XGB={np.sqrt(mean_squared_error(y[te], x7_oof['xgboost_1031'][te])):.4f} | "
            f"CatB={np.sqrt(mean_squared_error(y[te], x7_oof['catboost_1031'][te])):.4f}",
            flush=True,
        )

    # Save X7 OOF & summary
    x7_df = pd.DataFrame({
        "pair_id": np.arange(n),
        "drug": data.meta["drug"].astype(str).to_numpy(),
        "cell": data.meta["cell"].astype(str).to_numpy(),
        "fold": fold_ids,
        "actual": y,
        **{f"pred_{m}": x7_oof[m] for m in x7_models},
    })
    x7_df.round(6).to_csv(X7_DIR / "x7_oof_predictions.csv", index=False)

    x7_rows = []
    for m in x7_models:
        fm = [calc_metrics(y[fold_ids == f], x7_oof[m][fold_ids == f]) for f in range(1, 11)]
        pm = calc_metrics(y, x7_oof[m])
        pm["model"] = m
        pm["fold_rmse_mean"] = float(np.mean([r["rmse"] for r in fm]))
        pm["fold_rmse_sd"] = float(np.std([r["rmse"] for r in fm], ddof=1))
        pm["fold_mae_mean"] = float(np.mean([r["mae"] for r in fm]))
        pm["fold_mae_sd"] = float(np.std([r["mae"] for r in fm], ddof=1))
        x7_rows.append(pm)
    x7_summary = pd.DataFrame(x7_rows).sort_values("rmse")
    x7_summary.to_csv(X7_DIR / "x7_baselines_summary.csv", index=False)
    print("\n[X7 SUMMARY]\n" + x7_summary[["model", "mae", "rmse", "fold_rmse_sd", "r2", "pcc", "spearman"]].to_string(index=False), flush=True)

    # =========================================================================
    # PART 2: X2 Controlled Feature-View & Kernel Ablations (A1-A8) on Repeat-1
    # =========================================================================
    print("\n[X2] Running Controlled Feature-View & Kernel Ablations (A1-A8) on Repeat-1 10-fold GDSC...", flush=True)
    ablation_keys = [
        "A1_inductive_base5",
        "A2_inductive_plus_crispr",
        "A3_inductive_plus_diffrank",
        "A4_inductive_plus_rebuilt_lin",
        "A5_ard_rbf_base5",
        "A6_ard_multikernel_base5",
        "A7_ard_multikernel_enriched_bio",
        "A8_ard_multikernel_enriched_bio_aux9",
    ]
    abl_oof = {k: np.zeros(n, dtype=np.float64) for k in ablation_keys}
    workers = max(1, min(6, (os.cpu_count() or 4) // 2))
    jobs = [(idx, tr, te) for idx, (tr, te) in enumerate(splits, start=1)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_ablation_worker, initargs=(R_aux_res, X_aux9_s)) as ex:
        futs = [ex.submit(_run_ablation_fold, j) for j in jobs]
        for fut in as_completed(futs):
            f_id, te_idx, preds = fut.result()
            for k in ablation_keys:
                abl_oof[k][te_idx] = preds[k]
            print(f"  [X2 Ablation Fold {f_id:2d}/10 done] A1={np.sqrt(mean_squared_error(y[te_idx], preds['A1_inductive_base5'])):.4f} -> A4={np.sqrt(mean_squared_error(y[te_idx], preds['A4_inductive_plus_rebuilt_lin'])):.4f} -> A5={np.sqrt(mean_squared_error(y[te_idx], preds['A5_ard_rbf_base5'])):.4f} -> A7={np.sqrt(mean_squared_error(y[te_idx], preds['A7_ard_multikernel_enriched_bio'])):.4f} -> A8={np.sqrt(mean_squared_error(y[te_idx], preds['A8_ard_multikernel_enriched_bio_aux9'])):.4f}", flush=True)

    # Save A1-A8 OOF
    abl_df = pd.DataFrame({
        "pair_id": np.arange(n),
        "drug": data.meta["drug"].astype(str).to_numpy(),
        "cell": data.meta["cell"].astype(str).to_numpy(),
        "fold": fold_ids,
        "actual": y,
        **{f"pred_{k}": abl_oof[k] for k in ablation_keys},
    })
    abl_df.round(6).to_csv(X2_DIR / "x2_ablation_oof.csv", index=False)

    # =========================================================================
    # PART 3: A9-A14 Stacking, Bagging & Leave-One-Component-Out (LOCO)
    # =========================================================================
    with zipfile.ZipFile(V7_ZIP) as zf:
        df_v7_pooled = pd.read_csv(io.BytesIO(zf.read("pooled_metrics.csv")))
        df_v7_rep = pd.read_csv(io.BytesIO(zf.read("repeat_metrics.csv")))
        df_v7_oof = pd.read_csv(io.BytesIO(zf.read("out_of_fold_predictions_lite.csv"))).sort_values("pair_id").reset_index(drop=True)

    df_v8_oof = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv").sort_values("pair_id").reset_index(drop=True)
    assert np.array_equal(df_v7_oof["pair_id"].to_numpy(), np.arange(n))
    assert np.array_equal(df_v8_oof["pair_id"].to_numpy(), np.arange(n))

    folds_r1 = df_v8_oof["fold"].to_numpy(dtype=np.int64)
    drugs_arr = df_v8_oof["drug"].astype(str).to_numpy()
    cells_arr = df_v8_oof["cell"].astype(str).to_numpy()

    # Exact 8 meta-stack inputs used in run_v8_aux9_local_fusion.py
    meta_cols = {
        "v7_repbag_eb": df_v7_oof["pred_v7_repbag_eb"].to_numpy(dtype=np.float64),
        "super_v7_eb": df_v7_oof["pred_super_v7_eb"].to_numpy(dtype=np.float64),
        "super_v7_mae_sharp": df_v7_oof["pred_super_v7_mae_sharp"].to_numpy(dtype=np.float64),
        "v7_rep1_eb": df_v7_oof["pred_v7_eb"].to_numpy(dtype=np.float64),
        "aux9_matern_bma": df_v8_oof["pred_aux9_matern_bma_5xbag"].to_numpy(dtype=np.float64),
        "aux9_matern_h15": df_v8_oof["pred_aux9_matern_h15_5xbag"].to_numpy(dtype=np.float64),
        "aux9_matern_svr": df_v8_oof["pred_aux9_matern_svr_5xbag"].to_numpy(dtype=np.float64),
        "aux9_ease_lam3": df_v8_oof["pred_aux9_ease_lam3_5xbag"].to_numpy(dtype=np.float64),
    }
    X_all8 = np.column_stack(list(meta_cols.values()))

    # A10: Simple Equal-Weight Average of exact same 8 inputs
    p_a10_avg = np.mean(X_all8, axis=1)
    # A11: Global Simplex Stack (already in df_v8_oof)
    p_a11_global = df_v8_oof["pred_v8_super_global"].to_numpy(dtype=np.float64)
    # A12: Bi-Level EB Stack (full v8)
    p_a12_eb = df_v8_oof["pred_v8_super_eb"].to_numpy(dtype=np.float64)

    # A14: Leave-One-Component-Out (LOCO) strictly out-of-fold
    loco_specs = [
        ("A14_drop_all_aux9_v7_only", ["v7_repbag_eb", "super_v7_eb", "super_v7_mae_sharp", "v7_rep1_eb"]),
        ("A14_drop_all_v7_aux9_only", ["aux9_matern_bma", "aux9_matern_h15", "aux9_matern_svr", "aux9_ease_lam3"]),
        ("A14_drop_aux9_matern_bma", [k for k in meta_cols if k != "aux9_matern_bma"]),
        ("A14_drop_aux9_matern_h15", [k for k in meta_cols if k != "aux9_matern_h15"]),
        ("A14_drop_aux9_matern_svr", [k for k in meta_cols if k != "aux9_matern_svr"]),
        ("A14_drop_aux9_ease_lam3", [k for k in meta_cols if k != "aux9_ease_lam3"]),
        ("A14_drop_v7_repbag_eb", [k for k in meta_cols if k != "v7_repbag_eb"]),
    ]
    loco_preds = {}
    for lname, cols in loco_specs:
        X_sub = np.column_stack([meta_cols[c] for c in cols])
        loco_preds[lname] = _outer_cv_bilevel(X_sub, y, folds_r1, drugs_arr, cells_arr, lam_d=0.20, lam_c=0.45, mae_w=0.35)

    # Save stacking & LOCO OOF
    stack_oof = pd.DataFrame({
        "pair_id": np.arange(n),
        "drug": drugs_arr,
        "cell": cells_arr,
        "fold": folds_r1,
        "actual": y,
        "pred_A10_simple_avg": p_a10_avg,
        "pred_A11_global_simplex": p_a11_global,
        "pred_A12_v8_bilevel_eb": p_a12_eb,
        **{f"pred_{k}": v for k, v in loco_preds.items()},
    })
    stack_oof.round(6).to_csv(X2_DIR / "x2_stacking_loco_oof.csv", index=False)

    # Assemble Master A1-A14 Ablation Table
    abl_rows = []
    for k in ablation_keys:
        m = calc_metrics(y, abl_oof[k])
        m["ablation_id"] = k
        m["protocol"] = "Repeat-1 10-fold CV (seed=42, single learner controlled)"
        abl_rows.append(m)
    for label, p_vec, proto in (
        ("A10_simple_equal_avg_8streams", p_a10_avg, "5x10-fold OOF stack (equal weights)"),
        ("A11_global_simplex_stack", p_a11_global, "5x10-fold OOF stack (global simplex)"),
        ("A12_v8_bilevel_eb_full", p_a12_eb, "5x10-fold OOF stack (Bi-Level EB)"),
    ):
        m = calc_metrics(y, p_vec)
        m["ablation_id"] = label
        m["protocol"] = proto
        abl_rows.append(m)
    for lname, p_vec in loco_preds.items():
        m = calc_metrics(y, p_vec)
        m["ablation_id"] = lname
        m["protocol"] = "5x10-fold OOF LOCO (Bi-Level EB)"
        abl_rows.append(m)

    abl_summary = pd.DataFrame(abl_rows)
    abl_summary.to_csv(X2_DIR / "x2_ablation_matrix.csv", index=False)
    df_v7_pooled.to_csv(X2_DIR / "a9_individual_base_learners_rep1.csv", index=False)

    # =========================================================================
    # PART 4: X1 Matched GDSC Primary Comparison Summary
    # =========================================================================
    rep_rmse = df_v7_rep["v7_eb_rmse"].to_numpy()
    rep_mae = df_v7_rep["v7_eb_mae"].to_numpy()
    rep_r2 = df_v7_rep["v7_eb_r2"].to_numpy()
    rep_pcc = df_v7_rep["v7_eb_pcc"].to_numpy()
    rep_sp = df_v7_rep["v7_eb_spearman"].to_numpy()

    x1_summary = {
        "protocol_note": "Strictly separates historical published 153-drug PathDSP reference from exact matched 144-drug GDSC cohort (N=37,732), and strictly separates single-repeat 5x10-fold mean +/- SD from 5-repeat bagged ensemble consensus.",
        "historical_published_pathdsp_153drugs_NOT_DIRECTLY_MATCHED": {
            "cohort": "153 drugs, 5x10-fold CV (Tang & Gottlieb, 2021, Table 1, 2 decimals)",
            "mae": "0.24 +/- 0.02",
            "rmse": "0.35 +/- 0.02",
            "r2": 0.92,
            "pcc": 0.96,
        },
        "matched_144drug_single_repeat_comparison": {
            "matched_pathdsp_author_fnn_rmse_rep1": df_v7_pooled.loc[df_v7_pooled["model"] == "author_fnn_rmse"].iloc[0].to_dict(),
            "matched_pathdsp_author_fnn_l1_rep1": df_v7_pooled.loc[df_v7_pooled["model"] == "author_fnn_l1"].iloc[0].to_dict(),
            "biovyra_v7_single_repeat_5rep_mean_sd": {
                "repeats": 5,
                "per_repeat_rmse": [round(float(v), 6) for v in rep_rmse],
                "per_repeat_mae": [round(float(v), 6) for v in rep_mae],
                "rmse_mean": float(np.mean(rep_rmse)),
                "rmse_sd": float(np.std(rep_rmse, ddof=1)),
                "mae_mean": float(np.mean(rep_mae)),
                "mae_sd": float(np.std(rep_mae, ddof=1)),
                "r2_mean": float(np.mean(rep_r2)),
                "r2_sd": float(np.std(rep_r2, ddof=1)),
                "pcc_mean": float(np.mean(rep_pcc)),
                "pcc_sd": float(np.std(rep_pcc, ddof=1)),
                "spearman_mean": float(np.mean(rep_sp)),
                "spearman_sd": float(np.std(rep_sp, ddof=1)),
            },
            "biovyra_v7_rep1_eb": df_v7_pooled.loc[df_v7_pooled["model"] == "v7_rep1_eb"].iloc[0].to_dict(),
        },
        "matched_144drug_5repeat_bagged_consensus": {
            "biovyra_v7_repbag_eb_no_aux9": calc_metrics(y, df_v7_oof["pred_v7_repbag_eb"].to_numpy()),
            "biovyra_v8_super_eb_with_aux9": calc_metrics(y, p_a12_eb),
            "bagging_gain_v7_single_to_v7_5xbag_rmse": float(calc_metrics(y, df_v7_oof["pred_v7_repbag_eb"].to_numpy())["rmse"] - float(np.mean(rep_rmse))),
            "aux9_matern_gain_v7_5xbag_to_v8_rmse": float(calc_metrics(y, p_a12_eb)["rmse"] - calc_metrics(y, df_v7_oof["pred_v7_repbag_eb"].to_numpy())["rmse"]),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (X1_DIR / "x1_matched_gdsc_summary.json").write_text(json.dumps(x1_summary, indent=2), encoding="utf-8")
    df_v7_rep.to_csv(X1_DIR / "v7_5repeat_metrics.csv", index=False)

    print("\n[X2 ABLATION SUMMARY]\n" + abl_summary[["ablation_id", "mae", "rmse", "r2", "pcc", "spearman"]].to_string(index=False), flush=True)
    print(f"\n[PHASE 2 DONE in {time.perf_counter()-t0:.1f}s] Saved X01, X07, X02 cleanly.", flush=True)


if __name__ == "__main__":
    main()
