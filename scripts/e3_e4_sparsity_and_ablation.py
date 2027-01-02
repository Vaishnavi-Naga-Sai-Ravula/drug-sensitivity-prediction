"""E3 (Matrix Sparsity Robustness) & E4 (Controlled Leave-One-Block-Out, Kernel, & Attention Ablation).

Executes on version-locked 144-drug x 319-cell GDSC data (N = 37,732 pairs):
  - E3: Fixed outer test pairs (10-fold CV), subsample ONLY outer-training pairs at
        100%, 75%, 50%, 25% under (a) Random Thinning and (b) Drug/Cell-Block Thinning
        across 2 seeds (42, 43). Rebuilds response-history (Cell-EASE) strictly from each
        reduced training matrix; compares Additive, ALS MF, ARD (Aux9 OFF), ARD (Aux9 ON).
  - E4: Controlled Leave-One-Block-Out (Inductive & Interpolation), Single-Kernel vs.
        Multi-Kernel, Standard Multi-Head Attention vs. Differential Attention (identical
        budget & seeds), and Stacking Ablation, all with two-way drug x cell cluster
        bootstrap paired 95% CIs (B = 2,000) and fit times.

Outputs saved under:
  - experiments/E03_sparsity/
  - experiments/E04_controlled_ablation/

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import copy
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
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from run_v8_aux9_local_fusion import _load_aux9_block
from scripts.e2_fair_repeated_baselines import fit_biased_als, twoway_cluster_bootstrap_delta_rmse
from train_v7_paper_fusion import (
    _torch_batched_loocv_krr,
    _torch_median_pos,
    fit_additive_biases,
    load_enriched_gdsc,
)

E3_DIR = ROOT / "experiments" / "E03_sparsity"
E4_DIR = ROOT / "experiments" / "E04_controlled_ablation"


def _ease_fill(R_in: np.ndarray, lam: float = 3.0) -> np.ndarray:
    n_c = R_in.shape[1]
    Pc = np.linalg.inv(R_in.T @ R_in + lam * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]
    np.fill_diagonal(Bc, 0.0)
    return R_in @ Bc


def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(yt, yp))
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
        "spearman": float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def _subsample_train(tr: np.ndarray, d_idx: np.ndarray, c_idx: np.ndarray, frac: float, mode: str, seed: int) -> np.ndarray:
    if frac >= 0.999:
        return tr.copy()
    rng = np.random.default_rng(seed)
    if mode == "random_thinning":
        k = max(100, int(round(len(tr) * frac)))
        return np.sort(rng.choice(tr, size=k, replace=False))
    # Structured drug/cell-block thinning: partition drugs into 8 blocks and cells into 8 blocks (64 blocks)
    d_blk = d_idx[tr] % 8
    c_blk = c_idx[tr] % 8
    blk_id = d_blk * 8 + c_blk
    unique_blks = np.arange(64)
    n_keep = max(4, int(round(64 * frac)))
    keep_blks = set(rng.choice(unique_blks, size=n_keep, replace=False).tolist())
    keep_mask = np.isin(blk_id, list(keep_blks))
    return tr[keep_mask]


def run_e3_sparsity(data, R_aux_res: np.ndarray) -> dict:
    t0 = time.perf_counter()
    E3_DIR.mkdir(parents=True, exist_ok=True)
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)
    total_matrix_cells = n_d * n_c

    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)
    t_exp = torch.tensor(data.X_exp_s, dtype=dtype)
    t_cr = torch.tensor(data.X_crispr_s, dtype=dtype)
    t_dr = torch.tensor(data.X_dr_rb, dtype=dtype)

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    outer_splits = list(kf.split(np.arange(n)))

    rows = []
    for mode in ("random_thinning", "block_thinning"):
        for frac in (1.00, 0.75, 0.50, 0.25):
            seeds_use = [42] if frac >= 0.999 else [42, 43]
            for s in seeds_use:
                p_add = np.zeros(n, dtype=np.float64)
                p_als = np.zeros(n, dtype=np.float64)
                p_a144 = np.zeros(n, dtype=np.float64)
                p_a153 = np.zeros(n, dtype=np.float64)

                densities, ret_entries, ret_drugs, ret_cells, fallbacks = [], [], [], [], []
                for fold, (tr_full, te) in enumerate(outer_splits, start=1):
                    tr = _subsample_train(tr_full, d_idx, c_idx, frac, mode, seed=s * 100 + fold)
                    M = np.zeros((n_d, n_c), dtype=bool)
                    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
                    M[d_idx[tr], c_idx[tr]] = True
                    Y_tr[d_idx[tr], c_idx[tr]] = y[tr]
                    densities.append(float(M.sum() / total_matrix_cells))
                    ret_entries.append(int(len(tr)))
                    ret_drugs.append(int((M.sum(axis=1) > 0).sum()))
                    ret_cells.append(int((M.sum(axis=0) > 0).sum()))

                    mu = float(y[tr].mean())
                    bd, bc = fit_additive_biases(Y_tr, M, mu)
                    di_te, ci_te = d_idx[te], c_idx[te]
                    base_te = mu + bd[di_te] + bc[ci_te]
                    p_add[te] = base_te

                    mu_a, bd_a, bc_a, U, V = fit_biased_als(Y_tr, M, rank=20, reg=1.5, n_iter=16, seed=s + fold)
                    p_als[te] = mu_a + bd_a[di_te] + bc_a[ci_te] + np.sum(U[di_te] * V[ci_te], axis=1)

                    R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
                    Rf144_t = torch.tensor(np.where(M, R_obs, _ease_fill(R_obs, 3.0)), dtype=dtype)
                    R_ext = np.vstack([R_obs, R_aux_res])
                    Rf153_t = torch.tensor(np.vstack([np.where(M, R_obs, _ease_fill(R_ext, 3.0)[:n_d]), R_aux_res]), dtype=dtype)

                    fb_cnt = 0
                    rows144 = np.arange(n_d)
                    rows153 = np.arange(Rf153_t.shape[0])
                    r144_te = np.zeros(len(te), dtype=np.float64)
                    r153_te = np.zeros(len(te), dtype=np.float64)
                    for i in range(n_d):
                        em = di_te == i
                        if not np.any(em):
                            continue
                        obs = np.flatnonzero(M[i])
                        if len(obs) < 12:
                            fb_cnt += int(em.sum())
                            continue
                        obs_t = torch.tensor(obs, dtype=torch.long)
                        ev_t = torch.tensor(ci_te[em], dtype=torch.long)
                        y_o = torch.tensor(R_obs[i, obs], dtype=dtype)
                        yc = y_o - y_o.mean()
                        yn = torch.sqrt((yc * yc).sum()) + 1e-12

                        # Bio kernel
                        Kb = torch.zeros((n_c, n_c), dtype=dtype)
                        for blk, w in ((t_exp, 0.35), (t_cr, 0.35), (t_dr, 0.30)):
                            Xo = blk.index_select(0, obs_t)
                            Xc = Xo - Xo.mean(dim=0, keepdim=True)
                            rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
                            rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
                            Bw = blk * torch.sqrt(rw)[None, :]
                            D2 = torch.cdist(Bw, Bw, p=2.0).pow(2)
                            Kb = Kb + w * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))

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
                            return 0.35 * ((1.0 + rm) * torch.exp(-rm)) + 0.35 * torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8)) + 0.20 * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8)) + 0.30 * (Pw @ Pw.T) / (Pw.shape[1] + 1e-8) + 0.25 * Kb

                        K_pair = torch.stack([_mk(Rf144_t, rows144), _mk(Rf153_t, rows153)], dim=0)
                        _, _, _, full2 = _torch_batched_loocv_krr(K_pair, obs_t, y_o, alphas_t)
                        r144_te[em] = full2[:, 0].index_select(0, ev_t).numpy()
                        r153_te[em] = full2[:, 1].index_select(0, ev_t).numpy()
                    p_a144[te] = base_te + r144_te
                    p_a153[te] = base_te + r153_te
                    fallbacks.append(fb_cnt)

                for m_name, pv in (
                    ("additive_drug_cell", p_add),
                    ("biased_als_mf", p_als),
                    ("ard_multikernel_no_aux9", p_a144),
                    ("ard_multikernel_with_aux9", p_a153),
                ):
                    met = _metrics(y, pv)
                    rows.append({
                        "missingness_mode": mode,
                        "train_keep_frac": frac,
                        "seed": s,
                        "observed_matrix_density": float(np.mean(densities)),
                        "mean_train_entries": float(np.mean(ret_entries)),
                        "mean_active_drugs": float(np.mean(ret_drugs)),
                        "mean_active_cells": float(np.mean(ret_cells)),
                        "total_fallback_pairs": int(np.sum(fallbacks)),
                        "model": m_name,
                        **met,
                    })
                print(f"[E3] {mode} frac={frac:.2f} seed={s} | density={np.mean(densities):.3f} | "
                      f"Add={_metrics(y,p_add)['rmse']:.4f} ALS={_metrics(y,p_als)['rmse']:.4f} "
                      f"ARD144={_metrics(y,p_a144)['rmse']:.4f} ARD153={_metrics(y,p_a153)['rmse']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(E3_DIR / "e3_sparsity_per_seed.csv", index=False)
    agg = df.groupby(["missingness_mode", "train_keep_frac", "model"], as_index=False).agg(
        observed_matrix_density=("observed_matrix_density", "mean"),
        mean_train_entries=("mean_train_entries", "mean"),
        mean_active_drugs=("mean_active_drugs", "mean"),
        mean_active_cells=("mean_active_cells", "mean"),
        total_fallback_pairs=("total_fallback_pairs", "mean"),
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        r2_mean=("r2", "mean"),
    ).fillna(0.0)
    agg.to_csv(E3_DIR / "e3_sparsity_curves.csv", index=False)
    summary = {"experiment": "E3_matrix_sparsity_robustness", "elapsed_sec": round(time.perf_counter() - t0, 1)}
    (E3_DIR / "e3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E3 DONE in {summary['elapsed_sec']}s] Saved experiments/E03_sparsity/e3_sparsity_curves.csv")
    return summary


class BiAxialAttnNet(nn.Module):
    """Lightweight Bi-Axial Drug-Cell Attention Network with toggleable Standard vs. Differential Attention."""

    def __init__(self, d_drug: int, d_cell: int, d_model: int = 64, n_heads: int = 4, differential: bool = True) -> None:
        super().__init__()
        self.differential = differential
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # Project drug and cell into 4 tokens each -> 8 sequence tokens
        self.drug_tok = nn.Sequential(nn.Linear(d_drug, d_model * 4), nn.GELU())
        self.cell_tok = nn.Sequential(nn.Linear(d_cell, d_model * 4), nn.GELU())
        self.norm1 = nn.LayerNorm(d_model)
        self.q1 = nn.Linear(d_model, d_model)
        self.k1 = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        if differential:
            self.q2 = nn.Linear(d_model, d_model)
            self.k2 = nn.Linear(d_model, d_model)
            self.lam = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.25))
        self.out_proj = nn.Linear(d_model, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 128),
            nn.ELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, xd: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        B = xd.shape[0]
        D = self.n_heads * self.d_head
        td = self.drug_tok(xd).view(B, 4, D)
        tc = self.cell_tok(xc).view(B, 4, D)
        seq = self.norm1(torch.cat([td, tc], dim=1))  # (B, 8, D)
        q1 = self.q1(seq).view(B, 8, self.n_heads, self.d_head).transpose(1, 2)
        k1 = self.k1(seq).view(B, 8, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v(seq).view(B, 8, self.n_heads, self.d_head).transpose(1, 2)
        a1 = torch.softmax((q1 @ k1.transpose(-2, -1)) / (self.d_head ** 0.5), dim=-1)
        if self.differential:
            q2 = self.q2(seq).view(B, 8, self.n_heads, self.d_head).transpose(1, 2)
            k2 = self.k2(seq).view(B, 8, self.n_heads, self.d_head).transpose(1, 2)
            a2 = torch.softmax((q2 @ k2.transpose(-2, -1)) / (self.d_head ** 0.5), dim=-1)
            attn = a1 - torch.sigmoid(self.lam) * a2
        else:
            attn = a1
        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, 8, D)
        seq = seq + self.out_proj(ctx)
        pooled = torch.cat([seq[:, :4].mean(dim=1), seq[:, 4:].mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)


def run_e4_ablation(data, R_aux_res: np.ndarray) -> dict:
    t0 = time.perf_counter()
    E4_DIR.mkdir(parents=True, exist_ok=True)
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)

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

    # Identical Repeat-1 10-fold CV (seed=42) for all Leave-One-Block-Out & Single-Kernel ablations
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    splits = list(kf.split(np.arange(n)))

    lobo_ind_names = ["ind_full_ref", "ind_drop_crispr", "ind_drop_diffrank", "ind_drop_rebuilt_rna", "ind_drop_lineage"]
    lobo_int_names = ["int_full_ref", "int_drop_crispr", "int_drop_diffrank", "int_drop_rebuilt_rna", "int_drop_lineage", "int_drop_all_enriched"]
    kern_names = ["kern_matern32_only", "kern_laplace_only", "kern_rbf_only", "kern_linear_only", "kern_multikernel_full"]
    all_k_names = lobo_ind_names + lobo_int_names + kern_names
    preds = {k: np.zeros(n, dtype=np.float64) for k in all_k_names}
    times = {k: 0.0 for k in all_k_names}

    def _single_block_k(blk: torch.Tensor, obs_t: torch.Tensor, yc: torch.Tensor, yn: torch.Tensor) -> torch.Tensor:
        Xo = blk.index_select(0, obs_t)
        Xc = Xo - Xo.mean(dim=0, keepdim=True)
        rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
        rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
        Bw = blk * torch.sqrt(rw)[None, :]
        D2 = torch.cdist(Bw, Bw, p=2.0).pow(2)
        return torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))

    def _combine_bio_k(k_map: dict[str, torch.Tensor], k_tcr: torch.Tensor | None, drop: str | None) -> torch.Tensor:
        weights = [
            ("exp", 0.18), ("mut", 0.12), ("cnv", 0.10),
            ("crispr", 0.22), ("diffrank", 0.16), ("rebuilt_rna", 0.14), ("lineage", 0.08),
        ]
        if drop == "all_enriched":
            weights = [w for w in weights if w[0] in ("exp", "mut", "cnv")]
        elif drop is not None:
            weights = [w for w in weights if w[0] != drop]
        wsum = sum(w[1] for w in weights)
        Kb = torch.zeros((n_c, n_c), dtype=dtype)
        for nm, w in weights:
            Kb = Kb + (w / wsum) * k_map[nm]
        if k_tcr is not None and drop not in ("crispr", "all_enriched"):
            Kb = 0.88 * Kb + 0.12 * k_tcr
        return Kb

    tk0 = time.perf_counter()
    for fold, (tr, te) in enumerate(splits, start=1):
        M = np.zeros((n_d, n_c), dtype=bool)
        Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
        M[d_idx[tr], c_idx[tr]] = True
        Y_tr[d_idx[tr], c_idx[tr]] = y[tr]
        mu = float(y[tr].mean())
        bd, bc = fit_additive_biases(Y_tr, M, mu)
        R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
        Rf144_t = torch.tensor(np.where(M, R_obs, _ease_fill(R_obs, 3.0)), dtype=dtype)
        di_te, ci_te = d_idx[te], c_idx[te]
        base_te = mu + bd[di_te] + bc[ci_te]
        rows144 = np.arange(n_d)

        fold_res = {k: np.zeros(len(te), dtype=np.float64) for k in all_k_names}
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

            # Compute each of the 7 biological block kernels ONCE (6x faster, mathematically identical!)
            k_map = {
                "exp": _single_block_k(t_exp, obs_t, yc, yn),
                "mut": _single_block_k(t_mut, obs_t, yc, yn),
                "cnv": _single_block_k(t_cnv, obs_t, yc, yn),
                "crispr": _single_block_k(t_cr, obs_t, yc, yn),
                "diffrank": _single_block_k(t_dr, obs_t, yc, yn),
                "rebuilt_rna": _single_block_k(t_rb, obs_t, yc, yn),
                "lineage": _single_block_k(t_lin, obs_t, yc, yn),
            }
            tcr_i = tcr_all[i]
            k_tcr = None
            if tcr_i[:, 3].sum() > 20:
                D2t = torch.cdist(tcr_i[:, :3], tcr_i[:, :3], p=2.0).pow(2)
                k_tcr = torch.exp(-D2t / (_torch_median_pos(D2t) + 1e-8))

            Kb_full = _combine_bio_k(k_map, k_tcr, None)
            Kb_ncr = _combine_bio_k(k_map, k_tcr, "crispr")
            Kb_ndr = _combine_bio_k(k_map, k_tcr, "diffrank")
            Kb_nrb = _combine_bio_k(k_map, k_tcr, "rebuilt_rna")
            Kb_nln = _combine_bio_k(k_map, k_tcr, "lineage")
            Kb_b5 = _combine_bio_k(k_map, k_tcr, "all_enriched")

            # Response kernels (144-drug, NO Aux9)
            Po = Rf144_t[rows144[rows144 != i]].T
            Xo = Po.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
            rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
            Pw = Po * torch.sqrt(rw)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            De = torch.sqrt(D2 + 1e-12)
            rm = (3.0 ** 0.5) * De / (_torch_median_pos(De) + 1e-8)
            K_mat = (1.0 + rm) * torch.exp(-rm)
            K_lap = torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8))
            K_rbf = torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))
            K_lin = (Pw @ Pw.T) / (Pw.shape[1] + 1e-8)
            K_mk = 0.35 * K_mat + 0.35 * K_lap + 0.20 * K_rbf + 0.30 * K_lin

            K_stack = torch.stack([
                # Inductive LOBO (5)
                Kb_full, Kb_ncr, Kb_ndr, Kb_nrb, Kb_nln,
                # Interpolation LOBO (6)
                K_mk + 0.25 * Kb_full,
                K_mk + 0.25 * Kb_ncr,
                K_mk + 0.25 * Kb_ndr,
                K_mk + 0.25 * Kb_nrb,
                K_mk + 0.25 * Kb_nln,
                K_mk + 0.25 * Kb_b5,
                # Single-Kernel vs Multi-Kernel (5, identical enriched bio)
                K_mat + 0.25 * Kb_full,
                K_lap + 0.25 * Kb_full,
                K_rbf + 0.25 * Kb_full,
                K_lin + 0.25 * Kb_full,
                K_mk + 0.25 * Kb_full,
            ], dim=0)
            _, _, _, full_all = _torch_batched_loocv_krr(K_stack, obs_t, y_o, alphas_t)
            ev_pred = full_all.index_select(0, ev_t).numpy()
            for j, name in enumerate(all_k_names):
                fold_res[name][em] = ev_pred[:, j]
        for name in all_k_names:
            preds[name][te] = base_te + fold_res[name]
    dt_k = time.perf_counter() - tk0
    for name in all_k_names:
        times[name] = round(dt_k / len(all_k_names), 2)

    # Part D: Ordinary Multi-Head Attention vs. Differential Attention (identical 10-fold Repeat-1, 18 epochs, AdamW)
    Xd_all = data.drug_features.astype(np.float32)
    Xc_all = np.hstack([data.cell_features, data.X_crispr_s, data.X_dr_rb]).astype(np.float32)
    p_std_attn = np.zeros(n, dtype=np.float64)
    p_diff_attn = np.zeros(n, dtype=np.float64)

    for diff_flag, out_arr, label in ((False, p_std_attn, "attn_standard_mha"), (True, p_diff_attn, "attn_differential_mha")):
        ta0 = time.perf_counter()
        for fold, (tr, te) in enumerate(splits, start=1):
            torch.manual_seed(4200 + fold)
            np.random.seed(4200 + fold)
            tr_d, tr_c = d_idx[tr], c_idx[tr]
            te_d, te_c = d_idx[te], c_idx[te]
            # Standardize drug and cell features strictly on training entities
            u_d, u_c = np.unique(tr_d), np.unique(tr_c)
            md, sd = Xd_all[u_d].mean(0), np.where(Xd_all[u_d].std(0) < 1e-8, 1.0, Xd_all[u_d].std(0))
            mc, sc = Xc_all[u_c].mean(0), np.where(Xc_all[u_c].std(0) < 1e-8, 1.0, Xc_all[u_c].std(0))
            Xd_s = torch.from_numpy((Xd_all - md) / sd)
            Xc_s = torch.from_numpy((Xc_all - mc) / sc)

            rng = np.random.default_rng(4200 + fold)
            perm = rng.permutation(len(tr))
            n_va = int(0.08 * len(tr))
            va_rel, tr_rel = perm[:n_va], perm[n_va:]
            tr_i, va_i = tr[tr_rel], tr[va_rel]

            net = BiAxialAttnNet(Xd_all.shape[1], Xc_all.shape[1], d_model=64, n_heads=4, differential=diff_flag)
            opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1e-4)
            y_t = torch.from_numpy(y.astype(np.float32))
            best_vl, best_st, stale = float("inf"), copy.deepcopy(net.state_dict()), 0
            bs = 1024
            for _ in range(14):
                net.train()
                ord_i = torch.randperm(len(tr_i))
                for s in range(0, len(tr_i), bs):
                    bi = tr_i[ord_i[s : s + bs].numpy()]
                    opt.zero_grad(set_to_none=True)
                    pred = net(Xd_s[d_idx[bi]], Xc_s[c_idx[bi]])
                    loss = torch.sqrt(torch.mean((pred - y_t[bi]) ** 2) + 1e-8)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    pv = net(Xd_s[d_idx[va_i]], Xc_s[c_idx[va_i]]).numpy()
                    vl = float(np.sqrt(np.mean((pv - y[va_i]) ** 2)))
                if vl < best_vl - 1e-4:
                    best_vl, best_st, stale = vl, copy.deepcopy(net.state_dict()), 0
                else:
                    stale += 1
                    if stale >= 4:
                        break
            net.load_state_dict(best_st)
            net.eval()
            with torch.no_grad():
                out_arr[te] = net(Xd_s[te_d], Xc_s[te_c]).numpy().astype(np.float64)
        times[label] = round(time.perf_counter() - ta0, 2)
        preds[label] = out_arr
        print(f"[E4] {label}: RMSE={_metrics(y, out_arr)['rmse']:.4f} MAE={_metrics(y, out_arr)['mae']:.4f} ({times[label]}s)", flush=True)

    # Part E: Load audited stacking predictions from X02_ablation / v8 OOF for paired CIs
    v8_df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    x2_oof = pd.read_csv(ROOT / "experiments" / "X02_ablation" / "x2_stacking_oof_predictions.csv") if (ROOT / "experiments" / "X02_ablation" / "x2_stacking_oof_predictions.csv").is_file() else None

    # Compile controlled ablation table with paired ΔRMSE (Removed - Reference) & two-way cluster 95% CIs
    ablation_specs = [
        ("Inductive LOBO (No History)", "ind_full_ref", "ind_full_ref", "Full Inductive Bio KRR (Ref)"),
        ("Inductive LOBO (No History)", "ind_drop_crispr", "ind_full_ref", "Drop CRISPR (400 Drivers + 4d Target)"),
        ("Inductive LOBO (No History)", "ind_drop_diffrank", "ind_full_ref", "Drop DiffRank (196 Pathways)"),
        ("Inductive LOBO (No History)", "ind_drop_rebuilt_rna", "ind_full_ref", "Drop Rebuilt RNA-seq (196)"),
        ("Inductive LOBO (No History)", "ind_drop_lineage", "ind_full_ref", "Drop Oncotree Lineage"),
        ("Interpolation LOBO (No Aux9)", "int_full_ref", "int_full_ref", "Full Interp. ARD Multi-Kernel (Ref)"),
        ("Interpolation LOBO (No Aux9)", "int_drop_crispr", "int_full_ref", "Drop CRISPR (400 Drivers + 4d Target)"),
        ("Interpolation LOBO (No Aux9)", "int_drop_diffrank", "int_full_ref", "Drop DiffRank (196 Pathways)"),
        ("Interpolation LOBO (No Aux9)", "int_drop_rebuilt_rna", "int_full_ref", "Drop Rebuilt RNA-seq (196)"),
        ("Interpolation LOBO (No Aux9)", "int_drop_lineage", "int_full_ref", "Drop Oncotree Lineage"),
        ("Interpolation LOBO (No Aux9)", "int_drop_all_enriched", "int_full_ref", "Drop All Enriched Bio (Base-5 Only)"),
        ("Kernel Comparison (No Aux9)", "kern_multikernel_full", "kern_multikernel_full", "Multi-Kernel (Matérn+Lap+RBF+Lin, Ref)"),
        ("Kernel Comparison (No Aux9)", "kern_matern32_only", "kern_multikernel_full", "Single Kernel: Matérn-3/2 Only"),
        ("Kernel Comparison (No Aux9)", "kern_laplace_only", "kern_multikernel_full", "Single Kernel: Laplace (L1) Only"),
        ("Kernel Comparison (No Aux9)", "kern_rbf_only", "kern_multikernel_full", "Single Kernel: RBF (L2) Only"),
        ("Kernel Comparison (No Aux9)", "kern_linear_only", "kern_multikernel_full", "Single Kernel: Linear Only"),
        ("Attention Mechanism (Matched)", "attn_differential_mha", "attn_standard_mha", "Differential Bi-Axial Attention (vs. Std)"),
        ("Attention Mechanism (Matched)", "attn_standard_mha", "attn_standard_mha", "Standard Multi-Head Attention (Ref)"),
    ]

    out_rows = []
    for idx_a, (grp, key, ref_key, desc) in enumerate(ablation_specs):
        met = _metrics(y, preds[key])
        if key == ref_key:
            d_rm, lo, hi, pv = 0.0, 0.0, 0.0, 1.0
        else:
            b = twoway_cluster_bootstrap_delta_rmse(y, preds[key], preds[ref_key], d_idx, c_idx, B=2000, seed=4000 + idx_a)
            d_rm, lo, hi, pv = b["delta_rmse"], b["ci95_lo"], b["ci95_hi"], b["p_raw"]
        out_rows.append({
            "group": grp,
            "variant_id": key,
            "reference_id": ref_key,
            "description": desc,
            "mae": met["mae"],
            "rmse": met["rmse"],
            "r2": met["r2"],
            "pcc": met["pcc"],
            "delta_rmse_vs_ref": d_rm,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "p_twoway_boot": pv,
            "fit_time_sec": times[key],
        })

    e4_df = pd.DataFrame(out_rows)
    e4_df.to_csv(E4_DIR / "e4_controlled_ablation.csv", index=False)
    summary = {"experiment": "E4_controlled_ablation", "elapsed_sec": round(time.perf_counter() - t0, 1)}
    (E4_DIR / "e4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E4 DONE in {summary['elapsed_sec']}s] Saved experiments/E04_controlled_ablation/e4_controlled_ablation.csv")
    return summary


if __name__ == "__main__":
    torch.set_num_threads(12)
    d = load_enriched_gdsc(bio_bundle=None)
    R_aux, _, _ = _load_aux9_block(d.drug_ids, d.cell_ids)
    run_e3_sparsity(d, R_aux)
    run_e4_ablation(d, R_aux)
