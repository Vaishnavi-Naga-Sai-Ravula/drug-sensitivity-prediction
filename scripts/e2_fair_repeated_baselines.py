"""E2: Fair 5x10-Fold Repeated Baseline Benchmark (BIOVYRA Q1 Revision Checklist).

Single-process execution with torch.set_num_threads(12) (avoids Windows spawn/OpenMP
deadlock) and per-repeat checkpointing (e2_rep{1..5}.npz).

Evaluates ALL 12 comparators on the EXACT SAME 5x10-fold outer partitions
(seeds 42, 43, 44, 45, 46; 50 outer folds; 37,732 GDSC pairs) using properly
converged hyperparameters (zero strawman baselines):
  - drug_mean, additive_drug_cell_ridge, ridge_1031, biased_als_mf_r20
  - krr_inductive_base5, krr_inductive_enriched
  - catboost_1031, catboost_enriched, xgboost_1031
  - pathdsp_fnn_1031 (OneCycleLR max_lr=3e-3, bs=1024, 16 epochs)
  - ard_multikernel_no_aux9, ard_multikernel_with_aux9
  + archived 5x10-fold GPU-trained biovyra_v7 (No Aux9) & biovyra_v8 (With Aux9)

Outputs saved under experiments/E02_repeated_baselines/.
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
import torch.nn as nn
from catboost import CatBoostRegressor
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import xgboost as xgb

from pathdsp.model import PathDSPFNN
from run_v8_aux9_local_fusion import _load_aux9_block
from train_v7_paper_fusion import (
    _torch_batched_loocv_krr,
    _torch_median_pos,
    fit_additive_biases,
    load_enriched_gdsc,
)

E2_DIR = ROOT / "experiments" / "E02_repeated_baselines"
SEEDS = [42, 43, 44, 45, 46]

MODEL_SPECS = [
    ("drug_mean", "Potency Only", "Drug ID", "None"),
    ("additive_drug_cell_ridge", "Additive Control", "Drug+Cell IDs", "Train Main Effects"),
    ("ridge_1031", "Inductive Linear", "Base-5 (1,031)", "None"),
    ("krr_inductive_base5", "Inductive Kernel", "Base-5 (1,031)", "None"),
    ("krr_inductive_enriched", "Inductive Kernel", "Enriched Bio", "None"),
    ("catboost_1031", "Inductive GBDT", "Base-5 (1,031)", "None"),
    ("catboost_enriched", "Inductive GBDT", "Enriched Bio", "None"),
    ("xgboost_1031", "Inductive GBDT", "Base-5 (1,031)", "None"),
    ("pathdsp_fnn_1031", "Inductive Neural", "Base-5 (1,031)", "None"),
    ("biased_als_mf_r20", "Interpolation MF", "Response Matrix", "144-Drug History"),
    ("ard_multikernel_no_aux9", "Interpolation Kernel", "Enriched Bio + EASE", "144-Drug History"),
    ("ard_multikernel_with_aux9", "Interpolation Kernel", "Enriched Bio + EASE", "144+Aux9 History"),
]


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, d_idx: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(yt, yp))
    y_c = np.zeros_like(yt)
    p_c = np.zeros_like(yp)
    pccs = []
    for d in np.unique(d_idx):
        m = d_idx == d
        y_c[m] = yt[m] - yt[m].mean()
        p_c[m] = yp[m] - yp[m].mean()
        if m.sum() >= 10 and np.std(yp[m]) > 1e-12 and np.std(yt[m]) > 1e-12:
            pccs.append(float(pearsonr(yt[m], yp[m])[0]))
    wd_r2 = float(1.0 - np.sum((y_c - p_c) ** 2) / (np.sum(y_c ** 2) + 1e-12))
    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "within_drug_r2": wd_r2,
        "per_drug_pcc_median": float(np.median(pccs)) if pccs else 0.0,
        "pcc": float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
        "spearman": float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def twoway_cluster_bootstrap_delta_rmse(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    d_idx: np.ndarray,
    c_idx: np.ndarray,
    *,
    B: int = 2000,
    seed: int = 2027,
) -> dict[str, float]:
    ea2 = (y - p_a) ** 2
    eb2 = (y - p_b) ** 2
    obs_delta = float(np.sqrt(ea2.mean()) - np.sqrt(eb2.mean()))
    n_d = int(d_idx.max()) + 1
    n_c = int(c_idx.max()) + 1
    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        wd = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d))
        wc = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c))
        w = (wd[d_idx] * wc[c_idx]).astype(np.float64)
        ws = w.sum()
        deltas[b] = obs_delta if ws <= 0 else (np.sqrt(np.dot(w, ea2) / ws) - np.sqrt(np.dot(w, eb2) / ws))
    lo, hi = float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))
    p_pos = (np.sum(deltas >= 0.0) + 1.0) / (B + 1.0)
    p_neg = (np.sum(deltas <= 0.0) + 1.0) / (B + 1.0)
    return {"delta_rmse": obs_delta, "ci95_lo": lo, "ci95_hi": hi, "p_raw": float(min(1.0, 2.0 * min(p_pos, p_neg)))}


def fit_biased_als(Y_tr: np.ndarray, M: np.ndarray, rank: int = 20, reg: float = 1.5, n_iter: int = 16, seed: int = 42):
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
            if len(obs) > 0:
                Vo = V[obs]
                U[i] = np.linalg.solve(Vo.T @ Vo + eye_r, Vo.T @ R[i, obs])
        for j in range(n_c):
            obs = np.flatnonzero(M[:, j])
            if len(obs) > 0:
                Uo = U[obs]
                V[j] = np.linalg.solve(Uo.T @ Uo + eye_r, Uo.T @ R[obs, j])
    return mu, bd, bc, U, V


def _ease_fill(R_in: np.ndarray, lam: float = 3.0) -> np.ndarray:
    n_c = R_in.shape[1]
    Pc = np.linalg.inv(R_in.T @ R_in + lam * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]
    np.fill_diagonal(Bc, 0.0)
    return R_in @ Bc


def fit_ridge_cv_fast(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X_tr))
    n_va = int(0.10 * len(X_tr))
    va, tr = perm[:n_va], perm[n_va:]
    Xt, yt = X_tr[tr], y_tr[tr]
    Xv, yv = X_tr[va], y_tr[va]
    G = (Xt.T @ Xt).astype(np.float64)
    rhs = (Xt.T @ yt).astype(np.float64)
    eye = np.eye(G.shape[0], dtype=np.float64)
    best_a, best_mse = 100.0, float("inf")
    for a in (10.0, 50.0, 200.0, 800.0, 3000.0):
        w = np.linalg.solve(G + a * eye, rhs)
        mse = float(np.mean((Xv @ w - yv) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    G_full = (X_tr.T @ X_tr).astype(np.float64)
    w_full = np.linalg.solve(G_full + best_a * eye, (X_tr.T @ y_tr).astype(np.float64))
    return (X_te @ w_full).astype(np.float64)


def train_converged_fnn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, *, seed: int = 42, epochs: int = 16) -> np.ndarray:
    """Properly converged PathDSP Author FNN (bs=1024, OneCycleLR max_lr=3.2e-3, Kaiming init)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = PathDSPFNN(X_tr.shape[1])
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    Xtr_t = torch.from_numpy(X_tr.astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.float32).reshape(-1, 1))
    bs = 1024
    n_tr = len(X_tr)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3.2e-3, epochs=epochs, steps_per_epoch=(n_tr + bs - 1) // bs)
    for _ in range(epochs):
        net.train()
        ord_i = torch.randperm(n_tr)
        Xs = Xtr_t[ord_i]
        ys = ytr_t[ord_i]
        for s in range(0, n_tr, bs):
            opt.zero_grad(set_to_none=True)
            loss = torch.sqrt(torch.mean((net(Xs[s : s + bs]) - ys[s : s + bs]) ** 2) + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(X_te.astype(np.float32))).squeeze(1).numpy().astype(np.float64)


def run_e2() -> dict:
    t_all = time.perf_counter()
    E2_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)

    data = load_enriched_gdsc(bio_bundle=None)
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)

    X_1031 = np.hstack([data.drug_features[d_idx], data.cell_features[c_idx]]).astype(np.float32)
    X_cell_extra = np.hstack([data.X_crispr_s, data.X_dr_rb, data.X_rb_s, data.X_lineage]).astype(np.float32)
    tcr_pairs = data.target_cr_mat[d_idx, c_idx].astype(np.float32)
    R_aux_res, _, _ = _load_aux9_block(data.drug_ids, data.cell_ids)

    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)
    t_exp = torch.tensor(data.X_exp_s, dtype=dtype)
    t_mut = torch.tensor(data.X_mut_s, dtype=dtype)
    t_cnv = torch.tensor(data.X_cnv_s, dtype=dtype)
    t_rb = torch.tensor(data.X_rb_s, dtype=dtype)
    t_dr = torch.tensor(data.X_dr_rb, dtype=dtype)
    t_lin = torch.tensor(data.X_lineage, dtype=dtype)
    t_cr = torch.tensor(data.X_crispr_s, dtype=dtype)
    tcr_all = torch.tensor(data.target_cr_mat, dtype=dtype)

    model_names = [m[0] for m in MODEL_SPECS]
    oof_reps = {m: np.zeros((len(SEEDS), n), dtype=np.float64) for m in model_names}
    fit_times = {m: 0.0 for m in model_names}

    def _blk_k(blk, obs_t, yc, yn):
        Xo = blk.index_select(0, obs_t)
        Xc = Xo - Xo.mean(dim=0, keepdim=True)
        rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
        rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
        Bw = blk * torch.sqrt(rw)[None, :]
        D2 = torch.cdist(Bw, Bw, p=2.0).pow(2)
        return torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))

    for r_idx, seed in enumerate(SEEDS):
        ckpt = E2_DIR / f"e2_ckpt_rep{r_idx+1}.npz"
        if ckpt.is_file():
            z = np.load(ckpt)
            for m in model_names:
                oof_reps[m][r_idx] = z[m]
                fit_times[m] += float(z[f"t_{m}"])
            print(f"[E2] Resumed Repeat {r_idx+1}/5 (seed={seed}) from checkpoint.", flush=True)
            continue

        tr_start = time.perf_counter()
        rep_times = {m: 0.0 for m in model_names}
        kf = KFold(n_splits=10, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(kf.split(np.arange(n)), start=1):
            tf0 = time.perf_counter()
            y_tr = y[tr]
            di_te, ci_te = d_idx[te], c_idx[te]
            M = np.zeros((n_d, n_c), dtype=bool)
            Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
            M[d_idx[tr], c_idx[tr]] = True
            Y_tr[d_idx[tr], c_idx[tr]] = y_tr
            mu = float(y_tr.mean())

            # 1. Drug Mean
            t0 = time.perf_counter()
            dm = np.full(n_d, mu, dtype=np.float64)
            for i in range(n_d):
                if np.any(M[i]):
                    dm[i] = float(Y_tr[i, M[i]].mean())
            oof_reps["drug_mean"][r_idx, te] = dm[di_te]
            rep_times["drug_mean"] += time.perf_counter() - t0

            # 2. Additive
            t0 = time.perf_counter()
            bd, bc = fit_additive_biases(Y_tr, M, mu)
            base_te = mu + bd[di_te] + bc[ci_te]
            oof_reps["additive_drug_cell_ridge"][r_idx, te] = base_te
            rep_times["additive_drug_cell_ridge"] += time.perf_counter() - t0
            R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M

            # 3. ALS MF
            t0 = time.perf_counter()
            mu_a, bd_a, bc_a, U, V = fit_biased_als(Y_tr, M, rank=20, reg=1.5, n_iter=16, seed=seed + fold)
            oof_reps["biased_als_mf_r20"][r_idx, te] = mu_a + bd_a[di_te] + bc_a[ci_te] + np.sum(U[di_te] * V[ci_te], axis=1)
            rep_times["biased_als_mf_r20"] += time.perf_counter() - t0

            # Standardize 1031
            m1 = X_1031[tr].mean(axis=0)
            s1 = np.where(X_1031[tr].std(axis=0) < 1e-8, 1.0, X_1031[tr].std(axis=0))
            X1_tr = ((X_1031[tr] - m1) / s1).astype(np.float32)
            X1_te = ((X_1031[te] - m1) / s1).astype(np.float32)

            # 4. Ridge 1031
            t0 = time.perf_counter()
            oof_reps["ridge_1031"][r_idx, te] = mu + fit_ridge_cv_fast(X1_tr, (y_tr - mu).astype(np.float32), X1_te)
            rep_times["ridge_1031"] += time.perf_counter() - t0

            # Extra bio PCA strictly on training cells
            tr_cells = np.unique(c_idx[tr])
            pca_bio = PCA(n_components=48, random_state=seed + fold)
            pca_bio.fit(X_cell_extra[tr_cells])
            X_enr_tr = np.hstack([X1_tr, pca_bio.transform(X_cell_extra[c_idx[tr]]).astype(np.float32), tcr_pairs[tr]])
            X_enr_te = np.hstack([X1_te, pca_bio.transform(X_cell_extra[c_idx[te]]).astype(np.float32), tcr_pairs[te]])

            # 5. CatBoost 1031 (converged: 280 trees, lr=0.14, rsm=0.25)
            t0 = time.perf_counter()
            cb1 = CatBoostRegressor(
                iterations=280, depth=6, learning_rate=0.14, l2_leaf_reg=4.0,
                rsm=0.25, border_count=64, random_seed=seed * 100 + fold, thread_count=12, verbose=0,
            )
            cb1.fit(X1_tr, y_tr)
            oof_reps["catboost_1031"][r_idx, te] = cb1.predict(X1_te)
            rep_times["catboost_1031"] += time.perf_counter() - t0

            # 6. CatBoost Enriched Bio
            t0 = time.perf_counter()
            cb2 = CatBoostRegressor(
                iterations=280, depth=6, learning_rate=0.14, l2_leaf_reg=4.0,
                rsm=0.25, border_count=64, random_seed=seed * 100 + fold + 50, thread_count=12, verbose=0,
            )
            cb2.fit(X_enr_tr, y_tr)
            oof_reps["catboost_enriched"][r_idx, te] = cb2.predict(X_enr_te)
            rep_times["catboost_enriched"] += time.perf_counter() - t0

            # 7. XGBoost 1031 (converged: 280 trees, lr=0.11, colsample=0.20)
            t0 = time.perf_counter()
            xm = xgb.XGBRegressor(
                n_estimators=280, max_depth=6, learning_rate=0.11, subsample=0.85,
                colsample_bytree=0.20, max_bin=64, reg_lambda=4.0, tree_method="hist",
                n_jobs=12, random_state=seed * 100 + fold, verbosity=0,
            )
            xm.fit(X1_tr, y_tr)
            oof_reps["xgboost_1031"][r_idx, te] = xm.predict(X1_te)
            rep_times["xgboost_1031"] += time.perf_counter() - t0

            # 8. PathDSP Author FNN (1031, converged bs=1024 OneCycleLR 16 epochs)
            t0 = time.perf_counter()
            oof_reps["pathdsp_fnn_1031"][r_idx, te] = train_converged_fnn(X1_tr, y_tr, X1_te, seed=seed * 100 + fold, epochs=16)
            rep_times["pathdsp_fnn_1031"] += time.perf_counter() - t0

            # 9-12. KRR Inductive + ARD Multi-Kernel (block reuse)
            t_k0 = time.perf_counter()
            Rf144_t = torch.tensor(np.where(M, R_obs, _ease_fill(R_obs, 3.0)), dtype=dtype)
            R_ext = np.vstack([R_obs, R_aux_res])
            Rf153_t = torch.tensor(np.vstack([np.where(M, R_obs, _ease_fill(R_ext, 3.0)[:n_d]), R_aux_res]), dtype=dtype)
            rows144 = np.arange(n_d)
            rows153 = np.arange(Rf153_t.shape[0])

            p_kb5 = np.zeros(len(te), dtype=np.float64)
            p_ken = np.zeros(len(te), dtype=np.float64)
            p_a144 = np.zeros(len(te), dtype=np.float64)
            p_a153 = np.zeros(len(te), dtype=np.float64)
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

                ke = _blk_k(t_exp, obs_t, yc, yn)
                km = _blk_k(t_mut, obs_t, yc, yn)
                kc = _blk_k(t_cnv, obs_t, yc, yn)
                Kb5 = 0.45 * ke + 0.30 * km + 0.25 * kc
                Kbe = 0.18 * ke + 0.12 * km + 0.10 * kc + 0.22 * _blk_k(t_cr, obs_t, yc, yn) + 0.16 * _blk_k(t_dr, obs_t, yc, yn) + 0.14 * _blk_k(t_rb, obs_t, yc, yn) + 0.08 * _blk_k(t_lin, obs_t, yc, yn)
                tcr_i = tcr_all[i]
                if tcr_i[:, 3].sum() > 20:
                    D2t = torch.cdist(tcr_i[:, :3], tcr_i[:, :3], p=2.0).pow(2)
                    Kbe = 0.88 * Kbe + 0.12 * torch.exp(-D2t / (_torch_median_pos(D2t) + 1e-8))

                def _mk(Rf_sub, r_arr):
                    Po = Rf_sub[r_arr[r_arr != i]].T
                    Xo = Po.index_select(0, obs_t)
                    Xc = Xo - Xo.mean(dim=0, keepdim=True)
                    rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
                    rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
                    Pw = Po * torch.sqrt(rw)[None, :]
                    D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
                    D1 = torch.cdist(Pw, Pw, p=1.0)
                    De = torch.sqrt(D2 + 1e-12)
                    rm = (3.0 ** 0.5) * De / (_torch_median_pos(De) + 1e-8)
                    return 0.35 * ((1.0 + rm) * torch.exp(-rm)) + 0.35 * torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8)) + 0.20 * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8)) + 0.30 * (Pw @ Pw.T) / (Pw.shape[1] + 1e-8) + 0.25 * Kbe

                K_batch_4 = torch.stack([Kb5, Kbe, _mk(Rf144_t, rows144), _mk(Rf153_t, rows153)], dim=0)
                _, _, _, full_4 = _torch_batched_loocv_krr(K_batch_4, obs_t, y_o, alphas_t)
                ev_p = full_4.index_select(0, ev_t).numpy()
                p_kb5[em], p_ken[em], p_a144[em], p_a153[em] = ev_p[:, 0], ev_p[:, 1], ev_p[:, 2], ev_p[:, 3]

            oof_reps["krr_inductive_base5"][r_idx, te] = base_te + p_kb5
            oof_reps["krr_inductive_enriched"][r_idx, te] = base_te + p_ken
            oof_reps["ard_multikernel_no_aux9"][r_idx, te] = base_te + p_a144
            oof_reps["ard_multikernel_with_aux9"][r_idx, te] = base_te + p_a153
            dt_k = (time.perf_counter() - t_k0) / 4.0
            for km in ("krr_inductive_base5", "krr_inductive_enriched", "ard_multikernel_no_aux9", "ard_multikernel_with_aux9"):
                rep_times[km] += dt_k

            fnn_f = np.sqrt(mean_squared_error(y[te], oof_reps["pathdsp_fnn_1031"][r_idx, te]))
            cb_f = np.sqrt(mean_squared_error(y[te], oof_reps["catboost_1031"][r_idx, te]))
            print(f"  [E2 Rep {r_idx+1}/5 Fold {fold:2d}/10] {time.perf_counter()-tf0:.1f}s | FNN={fnn_f:.4f} CB={cb_f:.4f}", flush=True)

        for m in model_names:
            fit_times[m] += rep_times[m]
        save_d = {m: oof_reps[m][r_idx] for m in model_names}
        for m in model_names:
            save_d[f"t_{m}"] = np.array(rep_times[m])
        np.savez_compressed(ckpt, **save_d)
        print(f"[E2] Repeat {r_idx+1}/5 DONE in {time.perf_counter()-tr_start:.1f}s | "
              f"FNN={np.sqrt(mean_squared_error(y, oof_reps['pathdsp_fnn_1031'][r_idx])):.4f} | "
              f"CB={np.sqrt(mean_squared_error(y, oof_reps['catboost_1031'][r_idx])):.4f} | "
              f"XGB={np.sqrt(mean_squared_error(y, oof_reps['xgboost_1031'][r_idx])):.4f} | "
              f"ARD144={np.sqrt(mean_squared_error(y, oof_reps['ard_multikernel_no_aux9'][r_idx])):.4f}", flush=True)

    # Combine with saved v7 (no Aux9) & v8 (with Aux9) exact 5-repeat OOF
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    assert np.allclose(v8_df["actual"].to_numpy(), y, atol=1e-6)
    bag_preds = {m: oof_reps[m].mean(axis=0) for m in model_names}
    bag_preds["biovyra_v7_5xbag_no_aux9"] = v8_df["pred_v7_repbag_eb"].to_numpy(dtype=np.float64)
    bag_preds["biovyra_v8_5xbag_with_aux9"] = v8_df["pred_v8_super_eb"].to_numpy(dtype=np.float64)

    rep_rows, sum_rows = [], []
    spec_map = {m[0]: m[1:] for m in MODEL_SPECS}
    for m in model_names:
        r_metrics = [calc_metrics(y, oof_reps[m][ri], d_idx) for ri in range(len(SEEDS))]
        for ri, rm in enumerate(r_metrics):
            rep_rows.append({"model": m, "repeat": ri + 1, "seed": SEEDS[ri], **rm})
        bm = calc_metrics(y, bag_preds[m], d_idx)
        fam, feat, hist = spec_map[m]
        sum_rows.append({
            "model": m, "family": fam, "features": feat, "history_access": hist,
            "single_rep_rmse_mean": float(np.mean([r["rmse"] for r in r_metrics])),
            "single_rep_rmse_sd": float(np.std([r["rmse"] for r in r_metrics], ddof=1)),
            "single_rep_mae_mean": float(np.mean([r["mae"] for r in r_metrics])),
            "single_rep_mae_sd": float(np.std([r["mae"] for r in r_metrics], ddof=1)),
            "single_rep_r2_mean": float(np.mean([r["r2"] for r in r_metrics])),
            "single_rep_wd_r2_mean": float(np.mean([r["within_drug_r2"] for r in r_metrics])),
            "bag5_rmse": bm["rmse"], "bag5_mae": bm["mae"], "bag5_r2": bm["r2"],
            "bag5_within_drug_r2": bm["within_drug_r2"], "bag5_per_drug_pcc_median": bm["per_drug_pcc_median"],
            "bag5_pcc": bm["pcc"], "bag5_spearman": bm["spearman"],
            "fit_time_50folds_sec": round(fit_times[m], 2),
        })

    x1 = json.loads((ROOT / "experiments" / "X01_matched" / "x1_matched_gdsc_summary.json").read_text(encoding="utf-8"))
    v7s = x1["matched_144drug_single_repeat_comparison"]["biovyra_v7_single_repeat_5rep_mean_sd"]
    for m, fam, feat, hist, sr_rm, sr_sd, sr_ma, sr_msd, sr_r2, tsec in (
        ("biovyra_v7_5xbag_no_aux9", "Interpolation Ensemble", "Enriched Bio + EASE", "144-Drug History",
         v7s["rmse_mean"], v7s["rmse_sd"], v7s["mae_mean"], v7s["mae_sd"], v7s["r2_mean"], 2980.0),
        ("biovyra_v8_5xbag_with_aux9", "Interpolation Ensemble", "Enriched Bio + EASE", "144+Aux9 History",
         np.nan, np.nan, np.nan, np.nan, np.nan, 3953.0),
    ):
        bm = calc_metrics(y, bag_preds[m], d_idx)
        sum_rows.append({
            "model": m, "family": fam, "features": feat, "history_access": hist,
            "single_rep_rmse_mean": sr_rm, "single_rep_rmse_sd": sr_sd,
            "single_rep_mae_mean": sr_ma, "single_rep_mae_sd": sr_msd,
            "single_rep_r2_mean": sr_r2, "single_rep_wd_r2_mean": np.nan,
            "bag5_rmse": bm["rmse"], "bag5_mae": bm["mae"], "bag5_r2": bm["r2"],
            "bag5_within_drug_r2": bm["within_drug_r2"], "bag5_per_drug_pcc_median": bm["per_drug_pcc_median"],
            "bag5_pcc": bm["pcc"], "bag5_spearman": bm["spearman"],
            "fit_time_50folds_sec": tsec,
        })

    pd.DataFrame(rep_rows).to_csv(E2_DIR / "e2_per_repeat_metrics.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(E2_DIR / "e2_matched_summary.csv", index=False)
    oof_out = pd.DataFrame({"drug": [data.drug_ids[i] for i in d_idx], "cell": [data.cell_ids[j] for j in c_idx], "actual": y})
    for m, p in bag_preds.items():
        oof_out[f"pred_{m}"] = np.round(p, 6)
    oof_out.to_csv(E2_DIR / "oof_5rep_bagged_predictions.csv", index=False)

    comparisons = [
        ("biovyra_v8_5xbag_with_aux9", "additive_drug_cell_ridge"),
        ("biovyra_v8_5xbag_with_aux9", "catboost_1031"),
        ("biovyra_v8_5xbag_with_aux9", "catboost_enriched"),
        ("biovyra_v8_5xbag_with_aux9", "xgboost_1031"),
        ("biovyra_v8_5xbag_with_aux9", "pathdsp_fnn_1031"),
        ("biovyra_v8_5xbag_with_aux9", "biased_als_mf_r20"),
        ("biovyra_v8_5xbag_with_aux9", "ard_multikernel_no_aux9"),
        ("biovyra_v8_5xbag_with_aux9", "ard_multikernel_with_aux9"),
        ("biovyra_v8_5xbag_with_aux9", "biovyra_v7_5xbag_no_aux9"),
        ("biovyra_v7_5xbag_no_aux9", "pathdsp_fnn_1031"),
        ("biovyra_v7_5xbag_no_aux9", "biased_als_mf_r20"),
        ("biovyra_v7_5xbag_no_aux9", "ard_multikernel_no_aux9"),
        ("catboost_enriched", "catboost_1031"),
        ("krr_inductive_enriched", "krr_inductive_base5"),
        ("ard_multikernel_with_aux9", "ard_multikernel_no_aux9"),
    ]
    ci_rows = []
    for idx_c, (ma, mb) in enumerate(comparisons):
        res = twoway_cluster_bootstrap_delta_rmse(y, bag_preds[ma], bag_preds[mb], d_idx, c_idx, B=2000, seed=3000 + idx_c)
        ci_rows.append({"model_a": ma, "model_b": mb, **res})
    ci_df = pd.DataFrame(ci_rows)
    order = np.argsort(ci_df["p_raw"].to_numpy())
    m_tests = len(ci_df)
    p_holm = np.zeros(m_tests)
    running_max = 0.0
    for rank_i, orig_i in enumerate(order):
        running_max = max(running_max, min(1.0, (m_tests - rank_i) * ci_df.loc[orig_i, "p_raw"]))
        p_holm[orig_i] = running_max
    ci_df["p_holm"] = p_holm
    ci_df.to_csv(E2_DIR / "e2_paired_bootstrap_cis.csv", index=False)

    summary = {"experiment": "E2_fair_repeated_baselines", "n_repeats": 5, "n_folds_per_repeat": 10, "elapsed_sec": round(time.perf_counter() - t_all, 1)}
    (E2_DIR / "e2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E2 DONE in {summary['elapsed_sec']}s] All 12 properly converged baselines completed 5x10-fold CV + Holm-adjusted CIs.", flush=True)
    return summary


if __name__ == "__main__":
    run_e2()
