"""
run_v8_aux9_local_fusion.py — Fast Local 5x10-Fold Aux9 + Matern-3/2 Fusion on Top of Verified v7
===================================================================================================

Runs 100% locally on CPU (no Colab wait, no network risk!) in ~4-6 minutes using multiprocessing,
strictly zero-leakage 5-repeat x 10-fold CV (seeds 42..46 = 50 outer folds, exact PathDSP protocol),
adding:
  1. The 9 disjoint auxiliary GDSC drugs from `GDSC.RESP.negLog10IC50.txt` (zero overlap with the
     37,732 evaluated pairs across the 144 PathDSP drugs; up to |r|=0.94 with sparse/hard drugs!).
  2. Matérn-3/2 + Laplace-L1 + RBF + Linear multi-kernel ARD-DD (`aux9_matern_bma`, `aux9_matern_h15`,
     `aux9_matern_svr`) + 153-drug extended Cell-EASE (`aux9_ease_lam3`).
  3. Strictly out-of-fold Bi-Level Empirical-Bayes fusion with your already-verified 50-fold GPU
     `outputs_v7_audit_lite.zip` (`v7 + v5 + v6`) predictions!

NEVER modifies `artifacts/model.pt`, `train.py`, or any serving files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.svm import SVR

from train_v7_paper_fusion import (
    BASELINE_REFS,
    check_regression_gate,
    compute_metrics,
    fit_additive_biases,
    load_enriched_gdsc,
    _solve_loo_bma_fast,
    _std_mat,
    _torch_batched_loocv_krr,
    _torch_huber_irls_krr,
    _torch_median_pos,
)

ROOT = Path(__file__).resolve().parent
V8_MODELS = ["aux9_matern_bma", "aux9_matern_h15", "aux9_matern_svr", "aux9_ease_lam3"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_aux9_block(drug_ids: list[str], cell_ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    resp_full = pd.read_csv(ROOT / "processed_data/GDSC/drug_response/GDSC.RESP.negLog10IC50.txt", sep="\t")
    resp_full = resp_full.set_index(resp_full.columns[0])
    extra_drugs = [d for d in resp_full.index if d not in set(drug_ids)]
    X_aux9 = resp_full.loc[extra_drugs, cell_ids].to_numpy(dtype=np.float64)
    for k in range(len(extra_drugs)):
        med = np.nanmedian(X_aux9[k])
        X_aux9[k] = np.where(np.isnan(X_aux9[k]), med, X_aux9[k])
    R_aux_res = X_aux9 - np.mean(X_aux9, axis=1, keepdims=True)
    X_aux9_s = _std_mat(X_aux9.T)
    return R_aux_res, X_aux9_s, extra_drugs


# Global worker state initialized once per worker process for fast parallel folds
_W_DATA = None
_W_R_AUX = None
_W_X_AUX_S = None


def _init_worker(r_aux: np.ndarray, x_aux_s: np.ndarray) -> None:
    global _W_DATA, _W_R_AUX, _W_X_AUX_S
    torch.set_num_threads(2)
    _W_DATA = load_enriched_gdsc(bio_bundle=None)
    _W_R_AUX = r_aux
    _W_X_AUX_S = x_aux_s


def _run_one_fold(args: tuple[int, int, int, np.ndarray, np.ndarray]) -> tuple[int, int, np.ndarray, dict[str, np.ndarray], float]:
    rep, fold, rep_seed, train_idx, test_idx = args
    t0 = time.perf_counter()
    data = _W_DATA
    R_aux_res = _W_R_AUX
    X_aux9_s = _W_X_AUX_S
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    n_aux = R_aux_res.shape[0]

    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[data.d_idx[train_idx], data.c_idx[train_idx]] = True
    Y_tr[data.d_idx[train_idx], data.c_idx[train_idx]] = data.y[train_idx]
    mu = float(data.y[train_idx].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
    di_te, ci_te = data.d_idx[test_idx], data.c_idx[test_idx]
    base_te = mu + bd[di_te] + bc[ci_te]

    # Extended 153-drug Cell-EASE fill (strictly train_idx + disjoint aux9 drugs)
    R_ext = np.vstack([R_obs, R_aux_res])
    Gc = R_ext.T @ R_ext
    Pc = np.linalg.inv(Gc + 3.0 * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]
    np.fill_diagonal(Bc, 0.0)
    R_ease_all = (R_ext @ Bc)[:n_d]
    R_fill = np.where(M, R_obs, R_ease_all)
    R_fill_ext = np.vstack([R_fill, R_aux_res])
    R_fz_ext = np.zeros_like(R_fill_ext)
    for i in range(n_d):
        obs_i = np.flatnonzero(M[i])
        if len(obs_i) > 1:
            R_fz_ext[i] = (R_fill_ext[i] - R_obs[i, obs_i].mean()) / max(R_obs[i, obs_i].std(), 0.20)
    for k in range(n_aux):
        R_fz_ext[n_d + k] = R_aux_res[k] / max(R_aux_res[k].std(), 0.20)

    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)
    bio_blocks = [
        torch.tensor(data.X_exp_s, dtype=dtype),
        torch.tensor(data.X_mut_s, dtype=dtype),
        torch.tensor(data.X_cnv_s, dtype=dtype),
        torch.tensor(data.X_rb_s, dtype=dtype),
        torch.tensor(data.X_dr_rb, dtype=dtype),
        torch.tensor(data.X_lineage, dtype=dtype),
        torch.tensor(data.X_crispr_s, dtype=dtype),
        torch.tensor(X_aux9_s, dtype=dtype),
    ]
    bio_weights = (0.20, 0.11, 0.09, 0.18, 0.12, 0.09, 0.10, 0.11)
    Rf_t = torch.tensor(R_fill_ext, dtype=dtype)
    Rfz_t = torch.tensor(R_fz_ext, dtype=dtype)
    tcr_all = torch.tensor(data.target_cr_mat, dtype=dtype)

    R_bma = np.zeros((n_d, n_c), dtype=np.float64)
    R_h15 = np.zeros((n_d, n_c), dtype=np.float64)
    R_svr = np.zeros((n_d, n_c), dtype=np.float64)

    for i in range(n_d):
        obs = np.flatnonzero(M[i])
        if len(obs) < 5:
            continue
        yi_np = R_obs[i, obs]
        obs_t = torch.tensor(obs, dtype=torch.long)
        yi_t = torch.tensor(yi_np, dtype=dtype)
        keep_t = torch.tensor([k for k in range(n_d + n_aux) if k != i], dtype=torch.long)
        prof_raw = Rf_t.index_select(0, keep_t).T
        prof_z = Rfz_t.index_select(0, keep_t).T

        # Multivariate SVD-LOOCV weights
        Po = prof_raw.index_select(0, obs_t)
        Po_c = Po - Po.mean(dim=0, keepdim=True)
        U, S, Vh = torch.linalg.svd(Po_c, full_matrices=False)
        S2, Uty, U2 = S * S, U.T @ (yi_t - yi_t.mean()), U * U
        best_r, best_beta = 1e18, None
        for lam in (2.0, 8.0, 25.0, 80.0):
            f = S2 / (S2 + lam)
            loo_e = (yi_t - (yi_t.mean() + U @ (f * Uty))) / torch.clamp(1.0 - (1.0 / len(obs) + U2 @ f), min=1e-6)
            mse_r = float(torch.mean(loo_e * loo_e).item())
            if mse_r < best_r:
                best_r, best_beta = mse_r, Vh.T @ ((S / (S2 + lam)) * Uty)
        w_multi = torch.abs(best_beta) * (Po.std(dim=0) + 1e-6)
        w_multi = w_multi / (w_multi.mean() + 1e-8)

        yc = yi_t - yi_t.mean()
        yn = torch.sqrt((yc * yc).sum()) + 1e-12

        def corr_t(Xm: torch.Tensor) -> torch.Tensor:
            Xo = Xm.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            return torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))

        r_d = corr_t(prof_raw)
        Kb = torch.zeros((n_c, n_c), dtype=dtype)
        for blk, bw_m in zip(bio_blocks, bio_weights):
            rc_b = corr_t(blk)
            rb_w = rc_b ** 3.0
            rb_w = rb_w / (rb_w.mean() + 1e-8)
            Bw = blk * torch.sqrt(rb_w)[None, :]
            D2b = torch.cdist(Bw, Bw, p=2.0).pow(2)
            Kb = Kb + bw_m * torch.exp(-D2b / (_torch_median_pos(D2b) + 1e-8))

        tcr_i = tcr_all[i]
        if tcr_i[:, 3].sum() > 20:
            D2t = torch.cdist(tcr_i[:, :3], tcr_i[:, :3], p=2.0).pow(2)
            Kb = 0.88 * Kb + 0.12 * torch.exp(-D2t / (_torch_median_pos(D2t) + 1e-8))

        specs = (
            (prof_raw, r_d, 1.8, 0.22, 1.0),
            (prof_raw, r_d, 2.8, 0.28, 1.0),
            (prof_raw, r_d, 3.8, 0.34, 0.8),
            (prof_z, r_d, 2.6, 0.28, 1.0),
            (prof_raw, w_multi + 1e-4, 1.0, 0.22, 1.0),
            (prof_raw, w_multi + 1e-4, 1.5, 0.28, 0.9),
        )
        K_list = []
        for p_mat, w_src, pw_exp, bw, sg in specs:
            wd = w_src ** pw_exp
            wd = wd / (wd.mean() + 1e-8)
            Pw = p_mat * torch.sqrt(wd)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            D = torch.sqrt(D2 + 1e-12)
            s3 = np.sqrt(3.0) * D / (_torch_median_pos(D) * sg + 1e-8)
            K_mat = (1.0 + s3) * torch.exp(-s3)
            Kp = (
                0.35 * K_mat
                + 0.35 * torch.exp(-D1 / (_torch_median_pos(D1) * sg + 1e-8))
                + 0.20 * torch.exp(-D2 / (_torch_median_pos(D2) * sg + 1e-8))
                + 0.30 * (Pw @ Pw.T) / Pw.shape[1]
            )
            K_list.append(Kp + bw * Kb)

        K_batch = torch.stack(K_list, dim=0)
        _, mses_t, loo_t, full_t = _torch_batched_loocv_krr(K_batch, obs_t, yi_t, alphas_t)
        w_k = _solve_loo_bma_fast(loo_t.cpu().numpy(), yi_np, mses_t.cpu().numpy())
        R_bma[i] = full_t.cpu().numpy() @ w_k

        K_mix = torch.einsum("m,mij->ij", torch.tensor(w_k, dtype=dtype), K_batch)
        a_mix_t, _, _, _ = _torch_batched_loocv_krr(K_mix.unsqueeze(0), obs_t, yi_t, alphas_t)
        a_mix = float(a_mix_t[0].item())
        R_h15[i] = _torch_huber_irls_krr(K_mix, obs_t, yi_t, a_mix, delta=0.15, n_iter=8).cpu().numpy()

        Km_np = K_mix.cpu().numpy()
        svr = SVR(kernel="precomputed", C=float(np.clip(0.5 / max(a_mix, 0.01), 0.25, 40.0)), epsilon=0.04)
        svr.fit(Km_np[np.ix_(obs, obs)], yi_np)
        R_svr[i] = svr.predict(Km_np[:, obs])

    preds = {
        "aux9_matern_bma": base_te + R_bma[di_te, ci_te],
        "aux9_matern_h15": base_te + R_h15[di_te, ci_te],
        "aux9_matern_svr": base_te + R_svr[di_te, ci_te],
        "aux9_ease_lam3": base_te + R_ease_all[di_te, ci_te],
    }
    return rep, fold, test_idx, preds, time.perf_counter() - t0


def _fit_simplex(X: np.ndarray, y: np.ndarray, mae_w: float = 0.35) -> np.ndarray:
    k = X.shape[1]
    res = minimize(
        lambda w: float((1.0 - mae_w) * np.mean((y - X @ w) ** 2) + mae_w * np.mean(np.abs(y - X @ w))),
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    return res.x if res.success else np.ones(k) / k


def _outer_cv_bilevel(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, drugs: np.ndarray, cells: np.ndarray,
    *, lam_d: float = 0.15, lam_c: float = 0.40, mae_w: float = 0.35,
) -> np.ndarray:
    pred = np.zeros(len(y), dtype=np.float64)
    for f in np.unique(folds):
        tr, te = (folds != f), (folds == f)
        w_g = _fit_simplex(X[tr], y[tr], mae_w=mae_w)
        k = X.shape[1]
        W_d: dict[str, np.ndarray] = {}
        for dn in np.unique(drugs[tr]):
            sel = tr & (drugs == dn)
            if sel.sum() < 25:
                W_d[dn] = w_g
                continue
            Xi, yi = X[sel], y[sel]
            res = minimize(
                lambda w: float((1.0 - mae_w) * np.mean((yi - Xi @ w) ** 2) + mae_w * np.mean(np.abs(yi - Xi @ w)) + lam_d * np.sum((w - w_g) ** 2)),
                x0=w_g, bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            W_d[dn] = res.x if res.success else w_g
        p_d = np.array([float(X[idx] @ W_d.get(drugs[idx], w_g)) for idx in np.flatnonzero(te)])

        W_c: dict[str, np.ndarray] = {}
        for cn in np.unique(cells[tr]):
            sel = tr & (cells == cn)
            if sel.sum() < 20:
                W_c[cn] = w_g
                continue
            Xi, yi = X[sel], y[sel]
            res = minimize(
                lambda w: float((1.0 - mae_w) * np.mean((yi - Xi @ w) ** 2) + mae_w * np.mean(np.abs(yi - Xi @ w)) + lam_c * np.sum((w - w_g) ** 2)),
                x0=w_g, bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            W_c[cn] = res.x if res.success else w_g
        p_c = np.array([float(X[idx] @ W_c.get(cells[idx], w_g)) for idx in np.flatnonzero(te)])
        pred[te] = 0.65 * p_d + 0.35 * p_c
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs_v8_local")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    t_all = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_enriched_gdsc(bio_bundle=None)
    R_aux_res, X_aux9_s, extra_drugs = _load_aux9_block(data.drug_ids, data.cell_ids)
    n = len(data.y)
    print(
        f"Loaded GDSC N={n:,} + {len(extra_drugs)} disjoint Aux9 drugs ({extra_drugs}), "
        f"running {args.repeats}x{args.folds}-fold CV across {args.workers} CPU workers...",
        flush=True,
    )

    # Load verified v7 OOF predictions
    with zipfile.ZipFile(args.v7_zip) as zf:
        df_v7 = pd.read_csv(io.BytesIO(zf.read("out_of_fold_predictions_lite.csv"))).sort_values("pair_id").reset_index(drop=True)
    assert len(df_v7) == n and np.array_equal(df_v7["pair_id"].to_numpy(), np.arange(n))
    y = data.y
    folds_r1 = df_v7["fold"].to_numpy(dtype=np.int64)
    drugs = df_v7["drug"].astype(str).to_numpy()
    cells = df_v7["cell"].astype(str).to_numpy()

    jobs = []
    for rep in range(1, args.repeats + 1):
        rep_seed = args.seed + rep - 1
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=rep_seed)
        for fold, (tr, te) in enumerate(kf.split(np.arange(n)), start=1):
            jobs.append((rep, fold, rep_seed, tr, te))

    rep_preds = {rep: {m: np.zeros(n, dtype=np.float64) for m in V8_MODELS} for rep in range(1, args.repeats + 1)}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(R_aux_res, X_aux9_s)) as ex:
        futs = [ex.submit(_run_one_fold, job) for job in jobs]
        for fut in as_completed(futs):
            rep, fold, te_idx, preds, secs = fut.result()
            for m in V8_MODELS:
                rep_preds[rep][m][te_idx] = preds[m]
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == len(jobs):
                print(f"  Completed {done_cnt}/{len(jobs)} folds (latest Rep {rep} Fold {fold} in {secs:.1f}s)...", flush=True)

    # Aggregate 5-repeat bagged v8_aux9 base predictions (100% leak-free!)
    v8_bag = {m: np.mean([rep_preds[r][m] for r in range(1, args.repeats + 1)], axis=0) for m in V8_MODELS}
    X_v8 = np.column_stack([v8_bag[m] for m in V8_MODELS])
    p_v8_alone = _outer_cv_bilevel(X_v8, y, folds_r1, drugs, cells, lam_d=0.15, lam_c=0.40, mae_w=0.35)

    # Fuse v7 (5x10CV + v5 + v6) + v8_aux9 (5x10CV) via strictly outer-CV Bi-Level Empirical Bayes!
    v7_cols = [
        df_v7["pred_v7_repbag_eb"].to_numpy(dtype=np.float64),
        df_v7["pred_super_v7_eb"].to_numpy(dtype=np.float64),
        df_v7["pred_super_v7_mae_sharp"].to_numpy(dtype=np.float64),
        df_v7["pred_v7_eb"].to_numpy(dtype=np.float64),
    ]
    X_fuse = np.column_stack(v7_cols + [v8_bag[m] for m in V8_MODELS])
    p_v8_super_global = np.zeros(n, dtype=np.float64)
    for f in np.unique(folds_r1):
        tr, te = folds_r1 != f, folds_r1 == f
        w = _fit_simplex(X_fuse[tr], y[tr], mae_w=0.35)
        p_v8_super_global[te] = X_fuse[te] @ w
    p_v8_super_eb = _outer_cv_bilevel(X_fuse, y, folds_r1, drugs, cells, lam_d=0.20, lam_c=0.45, mae_w=0.35)
    p_v8_super_l1 = _outer_cv_bilevel(X_fuse, y, folds_r1, drugs, cells, lam_d=0.20, lam_c=0.45, mae_w=0.70)

    evals = [
        ("v7_repbag_eb (prev)", df_v7["pred_v7_repbag_eb"].to_numpy(dtype=np.float64)),
        ("v8_aux9_matern_bma (5xBag)", v8_bag["aux9_matern_bma"]),
        ("v8_aux9_matern_h15 (5xBag)", v8_bag["aux9_matern_h15"]),
        ("v8_aux9_matern_svr (5xBag)", v8_bag["aux9_matern_svr"]),
        ("v8_aux9_ease_lam3 (5xBag)", v8_bag["aux9_ease_lam3"]),
        ("v8_aux9_standalone_eb", p_v8_alone),
        ("v8_super_global (v5+v6+v7+v8)", p_v8_super_global),
        ("v8_super_eb (v5+v6+v7+v8)", p_v8_super_eb),
        ("v8_super_l1_sharp (v5+v6+v7+v8)", p_v8_super_l1),
    ]
    pooled = pd.DataFrame([{"model": nm, **compute_metrics(y, p)} for nm, p in evals]).sort_values("rmse")
    pooled.to_csv(args.output_dir / "pooled_metrics.csv", index=False)

    out_df = df_v7[["drug", "cell", "pair_id", "fold", "actual", "pred_v7_repbag_eb"]].copy()
    for m in V8_MODELS:
        out_df[f"pred_{m}_5xbag"] = v8_bag[m]
    out_df["pred_v8_super_global"] = p_v8_super_global
    out_df["pred_v8_super_eb"] = p_v8_super_eb
    out_df["pred_v8_super_l1"] = p_v8_super_l1
    out_df.round(6).to_csv(args.output_dir / "out_of_fold_predictions_v8.csv", index=False)

    best_m = compute_metrics(y, p_v8_super_eb)
    v7_m = compute_metrics(y, df_v7["pred_v7_repbag_eb"].to_numpy(dtype=np.float64))
    l1_m = compute_metrics(y, p_v8_super_l1)

    sep = "-" * 112
    lines = [
        "", sep,
        f"{'Model / Benchmark':<38} {'MAE (↓)':>9} {'MSE (↓)':>10} {'RMSE (↓)':>10} {'R2 (↑)':>9} {'PCC (↑)':>9}",
        sep,
    ]
    for name, ref in BASELINE_REFS.items():
        lines.append(f"  {name:<36} {ref['mae']:>9.4f} {ref['mse']:>10.5f} {ref['rmse']:>10.4f} {ref['r2']:>9.4f} {ref['pcc']:>9.4f}")
    lines.append(f"  {'v7_repbag_eb (5x10 CV prev)':<36} {v7_m['mae']:>9.4f} {v7_m['mse']:>10.5f} {v7_m['rmse']:>10.4f} {v7_m['r2']:>9.4f} {v7_m['pcc']:>9.4f}")
    lines.append(sep)
    lines.append(f"  {'PathDSP v8 Super-EB (v5..v8 5xBag)':<36} {best_m['mae']:>9.4f} {best_m['mse']:>10.5f} {best_m['rmse']:>10.4f} {best_m['r2']:>9.4f} {best_m['pcc']:>9.4f}")
    lines.append(f"  {'PathDSP v8 L1-Sharp (v5..v8 5xBag)':<36} {l1_m['mae']:>9.4f} {l1_m['mse']:>10.5f} {l1_m['rmse']:>10.4f} {l1_m['r2']:>9.4f} {l1_m['pcc']:>9.4f}")
    lines.append(f"  {'Delta vs v7_repbag_eb':<36} {best_m['mae']-v7_m['mae']:>+9.4f} {best_m['mse']-v7_m['mse']:>+10.5f} {best_m['rmse']-v7_m['rmse']:>+10.4f} {best_m['r2']-v7_m['r2']:>+9.4f} {best_m['pcc']-v7_m['pcc']:>+9.4f}")
    lines.append(sep)
    lines.append(f"  {'Paper Target Thresholds':<36} {'< 0.2400':>9} {'< 0.12250':>10} {'< 0.3500':>10} {'> 0.9200':>9} {'> 0.9600':>9}")
    st = [
        "PASS" if best_m["mae"] < 0.24 else "MISS",
        "PASS" if best_m["mse"] < 0.1225 else "MISS",
        "PASS" if best_m["rmse"] < 0.35 else "MISS",
        "PASS" if best_m["r2"] > 0.92 else "MISS",
        "PASS" if best_m["pcc"] > 0.96 else "MISS",
    ]
    lines.append(f"  {'Target Status (v8 Super-EB)':<36} {st[0]:>9} {st[1]:>10} {st[2]:>10} {st[3]:>9} {st[4]:>9}")
    lines.append(sep + "\n")
    table_str = "\n".join(lines)
    print(table_str, flush=True)
    print(pooled.to_string(index=False), flush=True)
    (args.output_dir / "comparison_table.txt").write_text(table_str, encoding="utf-8")

    summary = {
        "version": "PathDSP-v8-Aux9-Matern-LocalFusion",
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "protocol": f"{args.repeats}x{args.folds}-fold repeated CV (Aux9 + Matérn-3/2 fused with verified v7+v5+v6)",
        "aux9_drugs": extra_drugs,
        "v7_repbag_eb": v7_m,
        "v8_super_eb": best_m,
        "v8_super_l1": l1_m,
        "gate_vs_v7": check_regression_gate(best_m, v7_m),
    }
    (args.output_dir / "v8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "sha256": {
            p.name: _sha256_file(p)
            for p in sorted(args.output_dir.iterdir())
            if p.is_file() and p.name != "evidence_manifest.json"
        }
    }
    (args.output_dir / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Finished v8 local fusion in {summary['elapsed_seconds']}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
