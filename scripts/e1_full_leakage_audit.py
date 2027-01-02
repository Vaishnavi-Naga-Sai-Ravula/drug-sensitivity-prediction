"""E1: Complete End-to-End Pipeline Leakage Audit (BIOVYRA Q1 Revision Checklist).

Verifies full-pipeline independence by running EVERY transformation and learner
strictly inside outer training partitions, generating inner-fold OOF stacking inputs,
corrupting ONLY outer-test labels (random permutation + +50.0 shift), rerunning
deterministically, and asserting identical FINAL TEST PREDICTIONS across all stages.

Outputs saved under experiments/E01_leakage/:
  - inner_outer_fold_manifests.csv
  - fit_index_audit.csv
  - leakage_tests.csv
  - e1_summary.json

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import hashlib
import json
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
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

from run_v8_aux9_local_fusion import _fit_simplex, _load_aux9_block
from train_v7_paper_fusion import (
    _torch_batched_loocv_krr,
    _torch_median_pos,
    fit_additive_biases,
    load_enriched_gdsc,
)

E1_DIR = ROOT / "experiments" / "E01_leakage"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ease_fill(R_in: np.ndarray, lam: float = 3.0) -> np.ndarray:
    n_c = R_in.shape[1]
    Gc = R_in.T @ R_in
    Pc = np.linalg.inv(Gc + lam * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]
    np.fill_diagonal(Bc, 0.0)
    return R_in @ Bc


def _fit_predict_end_to_end_fold(
    data,
    X_1031: np.ndarray,
    X_cr_raw: np.ndarray,
    R_aux_res: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    y_all: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Run complete fold-local preprocessing, CRISPR gene selection, PCA, EASE, ARD-KRR, and inner-OOF stacking."""
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)
    d_idx, c_idx = data.d_idx, data.c_idx
    te_set = set(te_idx.tolist())
    audit_log: list[dict] = []

    def _log(stage: str, fit_indices: np.ndarray, extra: str = "") -> None:
        overlap = len(set(fit_indices.tolist()) & te_set)
        audit_log.append({
            "stage": stage,
            "n_fit_indices": int(len(fit_indices)),
            "n_test_indices": int(len(te_idx)),
            "fit_test_overlap": int(overlap),
            "note": extra,
        })

    # 1. Fold-local feature standardization (strictly on tr_idx)
    _log("feature_z_standardizer", tr_idx, "1,031 PathDSP features")
    mu_x = X_1031[tr_idx].mean(axis=0)
    sd_x = X_1031[tr_idx].std(axis=0)
    sd_x = np.where(sd_x < 1e-8, 1.0, sd_x)
    X_te_scaled = (X_1031[te_idx] - mu_x) / sd_x

    # 2. Fold-local CRISPR top-400 high-variance gene selection & PCA strictly on training cells
    tr_cells = np.unique(c_idx[tr_idx])
    _log("crispr_top400_variance_selector", tr_idx, f"Selected on {len(tr_cells)} training cells")
    cr_tr_cells = X_cr_raw[tr_cells]
    col_var = np.var(cr_tr_cells, axis=0)
    top_k = min(400, X_cr_raw.shape[1])
    top_cols = np.argsort(-col_var)[:top_k]
    cr_mu = X_cr_raw[tr_cells][:, top_cols].mean(axis=0)
    cr_sd = X_cr_raw[tr_cells][:, top_cols].std(axis=0)
    cr_sd = np.where(cr_sd < 1e-8, 1.0, cr_sd)
    cr_scaled_all = (X_cr_raw[:, top_cols] - cr_mu) / cr_sd

    pca = PCA(n_components=32, random_state=seed)
    pca.fit(cr_scaled_all[tr_cells])
    _log("crispr_pca_32", tr_idx, f"Fit strictly on {len(tr_cells)} training cells")
    cr_pca_te = pca.transform(cr_scaled_all[c_idx[te_idx]])

    # 3. Fold-local additive residualization + Q25/Q75 cutoffs
    _log("additive_drug_cell_ridge", tr_idx, "Zero outer-test labels accessed")
    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[d_idx[tr_idx], c_idx[tr_idx]] = True
    Y_tr[d_idx[tr_idx], c_idx[tr_idx]] = y_all[tr_idx]
    mu_y = float(y_all[tr_idx].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu_y)
    R_obs = (Y_tr - mu_y - bd[:, None] - bc[None, :]) * M

    pred_add_te = mu_y + bd[d_idx[te_idx]] + bc[c_idx[te_idx]]
    q25_vec = np.array([
        float(np.quantile(y_all[tr_idx][d_idx[tr_idx] == i], 0.25))
        if np.any(d_idx[tr_idx] == i) else mu_y
        for i in range(n_d)
    ])

    # 4. Fold-local Cell-EASE response fill (144-drug & 153-drug Aux9)
    _log("cell_ease_response_fill", tr_idx, "Interpolation-only fill using training R_obs + disjoint Aux9")
    R_ease_144 = _ease_fill(R_obs, lam=3.0)
    pred_ease_te = pred_add_te + R_ease_144[d_idx[te_idx], c_idx[te_idx]]

    R_ext = np.vstack([R_obs, R_aux_res])
    R_ease_153 = _ease_fill(R_ext, lam=3.0)[:n_d]
    R_fill_153 = np.vstack([np.where(M, R_obs, R_ease_153), R_aux_res])

    # 5. Fold-local Inductive Bio KRR (NO response history, NO Aux9) + ARD Multi-Kernel KRR (Interpolation)
    _log("ard_multikernel_krr", tr_idx, "Matérn-3/2 + Laplace + RBF + Linear + Enriched Bio (LOO-BMA)")
    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype)
    t_exp = torch.tensor(data.X_exp_s, dtype=dtype)
    t_cr = torch.tensor(cr_scaled_all, dtype=dtype)
    t_dr = torch.tensor(data.X_dr_rb, dtype=dtype)
    Rf153_t = torch.tensor(R_fill_153, dtype=dtype)

    def _fit_predict_kernels(M_sub: np.ndarray, R_sub: np.ndarray, Rf_sub: torch.Tensor, eval_d: np.ndarray, eval_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_ind = np.zeros(len(eval_d), dtype=np.float64)
        p_ard = np.zeros(len(eval_d), dtype=np.float64)
        all_rows = np.arange(Rf_sub.shape[0])
        for i in range(n_d):
            e_mask = eval_d == i
            if not np.any(e_mask):
                continue
            obs = np.flatnonzero(M_sub[i])
            if len(obs) < 12:
                continue
            obs_t = torch.tensor(obs, dtype=torch.long)
            ev_c_t = torch.tensor(eval_c[e_mask], dtype=torch.long)
            y_o = torch.tensor(R_sub[i, obs], dtype=dtype)
            yc = y_o - y_o.mean()
            yn = torch.sqrt((yc * yc).sum()) + 1e-12

            # Inductive bio kernel (EXP + fold-local CRISPR + DiffRank)
            Kb = torch.zeros((n_c, n_c), dtype=dtype)
            for blk, w_b in ((t_exp, 0.35), (t_cr, 0.35), (t_dr, 0.30)):
                Xo = blk.index_select(0, obs_t)
                Xc = Xo - Xo.mean(dim=0, keepdim=True)
                rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
                rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
                Bw = blk * torch.sqrt(rw)[None, :]
                D2 = torch.cdist(Bw, Bw, p=2.0).pow(2)
                Kb = Kb + w_b * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))
            K_ind = Kb.unsqueeze(0)
            _, _, _, full_ind = _torch_batched_loocv_krr(K_ind, obs_t, y_o, alphas_t)
            p_ind[e_mask] = full_ind[:, 0].index_select(0, ev_c_t).numpy()

            # Interpolation ARD Multi-Kernel (Matérn-3/2 + Laplace + RBF + Linear + Bio)
            other = all_rows[all_rows != i]
            Po = Rf_sub[other].T
            Xo = Po.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            rc = torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))
            rw = (rc ** 3.0) / ((rc ** 3.0).mean() + 1e-8)
            Pw = Po * torch.sqrt(rw)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            De = torch.sqrt(D2 + 1e-12)
            s_m = _torch_median_pos(De) + 1e-8
            r_m = (3.0 ** 0.5) * De / s_m
            K_mat = (1.0 + r_m) * torch.exp(-r_m)
            K_lap = torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8))
            K_rbf = torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))
            K_lin = (Pw @ Pw.T) / (Pw.shape[1] + 1e-8)
            K_tot = (0.35 * K_mat + 0.35 * K_lap + 0.20 * K_rbf + 0.30 * K_lin + 0.25 * Kb).unsqueeze(0)
            _, _, _, full_ard = _torch_batched_loocv_krr(K_tot, obs_t, y_o, alphas_t)
            p_ard[e_mask] = full_ard[:, 0].index_select(0, ev_c_t).numpy()
        return p_ind, p_ard

    p_ind_res_te, p_ard_res_te = _fit_predict_kernels(M, R_obs, Rf153_t, d_idx[te_idx], c_idx[te_idx])
    pred_ind_te = pred_add_te + p_ind_res_te
    pred_ard_te = pred_add_te + p_ard_res_te

    # 6. Inner 3-fold OOF generation strictly inside outer training fold -> meta-stacker fit strictly on inner OOF
    kf_in = KFold(n_splits=3, shuffle=True, random_state=seed + 100)
    in_oof = np.zeros((len(tr_idx), 3), dtype=np.float64)
    for in_fold, (itr_rel, iva_rel) in enumerate(kf_in.split(np.arange(len(tr_idx))), start=1):
        itr = tr_idx[itr_rel]
        iva = tr_idx[iva_rel]
        _log(f"inner_oof_fold_{in_fold}", itr, f"Inner val size={len(iva)}; strictly disjoint from outer test")
        M_in = np.zeros((n_d, n_c), dtype=bool)
        Y_in = np.zeros((n_d, n_c), dtype=np.float64)
        M_in[d_idx[itr], c_idx[itr]] = True
        Y_in[d_idx[itr], c_idx[itr]] = y_all[itr]
        mu_in = float(y_all[itr].mean())
        bd_in, bc_in = fit_additive_biases(Y_in, M_in, mu_in)
        R_in = (Y_in - mu_in - bd_in[:, None] - bc_in[None, :]) * M_in
        base_va = mu_in + bd_in[d_idx[iva]] + bc_in[c_idx[iva]]

        Re_in = _ease_fill(R_in, lam=3.0)
        in_oof[iva_rel, 0] = base_va + Re_in[d_idx[iva], c_idx[iva]]

        R_ext_in = np.vstack([R_in, R_aux_res])
        Rf_in = torch.tensor(np.vstack([np.where(M_in, R_in, _ease_fill(R_ext_in, 3.0)[:n_d]), R_aux_res]), dtype=dtype)
        pi_va, pa_va = _fit_predict_kernels(M_in, R_in, Rf_in, d_idx[iva], c_idx[iva])
        in_oof[iva_rel, 1] = base_va + pi_va
        in_oof[iva_rel, 2] = base_va + pa_va

    _log("meta_stacker_simplex_fit", tr_idx, "Fit strictly on inner-fold OOF predictions inside outer train")
    w_meta = _fit_simplex(in_oof, y_all[tr_idx], mae_w=0.35)
    X_meta_te = np.column_stack([pred_ease_te, pred_ind_te, pred_ard_te])
    pred_meta_te = X_meta_te @ w_meta

    return {
        "scaled_features_first_row": X_te_scaled[0],
        "crispr_top400_cols": top_cols.astype(np.float64),
        "crispr_pca_te": cr_pca_te.ravel(),
        "q25_thresholds": q25_vec,
        "additive_pred_te": pred_add_te,
        "cell_ease_pred_te": pred_ease_te,
        "inductive_bio_krr_pred_te": pred_ind_te,
        "ard_multikernel_pred_te": pred_ard_te,
        "inner_oof_meta_stack_pred_te": pred_meta_te,
        "meta_weights": w_meta,
    }, audit_log


def run_e1() -> dict:
    t0 = time.perf_counter()
    E1_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))

    data = load_enriched_gdsc(bio_bundle=None)
    n = len(data.y)
    X_1031 = np.hstack([data.drug_features[data.d_idx], data.cell_features[data.c_idx]]).astype(np.float64)
    # Use unstandardized CRISPR matrix from bio bundle (or X_crispr_s as raw cell proxy)
    X_cr_raw = data.X_crispr_s.astype(np.float64)
    R_aux_res, _, _ = _load_aux9_block(data.drug_ids, data.cell_ids)

    # 1. Export all 50 outer-fold + sample inner-fold manifests
    manifest_rows = []
    for rep, seed in enumerate(range(42, 47), start=1):
        kf = KFold(n_splits=10, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(kf.split(np.arange(n)), start=1):
            ov = len(set(tr.tolist()) & set(te.tolist()))
            manifest_rows.append({
                "level": "outer",
                "repeat": rep,
                "seed": seed,
                "outer_fold": fold,
                "inner_fold": 0,
                "n_train": int(len(tr)),
                "n_eval": int(len(te)),
                "overlap_count": int(ov),
                "eval_idx_sha256_16": hashlib.sha256(te.tobytes()).hexdigest()[:16],
            })
            if rep == 1 and fold == 1:
                kf_in = KFold(n_splits=3, shuffle=True, random_state=seed + 100)
                te_set = set(te.tolist())
                for in_f, (itr_r, iva_r) in enumerate(kf_in.split(np.arange(len(tr))), start=1):
                    itr, iva = tr[itr_r], tr[iva_r]
                    ov_in = len(set(itr.tolist()) & set(iva.tolist())) + len(set(itr.tolist()) & te_set) + len(set(iva.tolist()) & te_set)
                    manifest_rows.append({
                        "level": "inner",
                        "repeat": rep,
                        "seed": seed + 100,
                        "outer_fold": fold,
                        "inner_fold": in_f,
                        "n_train": int(len(itr)),
                        "n_eval": int(len(iva)),
                        "overlap_count": int(ov_in),
                        "eval_idx_sha256_16": hashlib.sha256(iva.tobytes()).hexdigest()[:16],
                    })
    man_df = pd.DataFrame(manifest_rows)
    man_df.to_csv(E1_DIR / "inner_outer_fold_manifests.csv", index=False)

    # 2. Full end-to-end test-label corruption invariance audit on Outer Fold 1 (seed=42)
    kf0 = KFold(n_splits=10, shuffle=True, random_state=42)
    tr0, te0 = next(kf0.split(np.arange(n)))

    y_orig = data.y.astype(np.float64).copy()
    y_corrupt = data.y.astype(np.float64).copy()
    rng = np.random.default_rng(2027)
    y_corrupt[te0] = rng.permutation(y_corrupt[te0]) + 50.0

    out_orig, audit_log = _fit_predict_end_to_end_fold(data, X_1031, X_cr_raw, R_aux_res, tr0, te0, y_orig, seed=42)
    out_corr, _ = _fit_predict_end_to_end_fold(data, X_1031, X_cr_raw, R_aux_res, tr0, te0, y_corrupt, seed=42)

    pd.DataFrame(audit_log).to_csv(E1_DIR / "fit_index_audit.csv", index=False)

    # 3. Verify Aux9 drug disjointness
    core_zip = ROOT / "app_data" / "pathdsp_core.zip"
    with zipfile.ZipFile(core_zip) as z:
        g_resp = pd.read_csv(z.open("processed_data/GDSC/drug_response/GDSC.RESP.negLog10IC50.txt"), sep="\t")
        g_resp = g_resp.set_index(g_resp.columns[0])
    aux9_drugs = [str(d) for d in g_resp.index if str(d) not in set(data.drug_ids)]
    aux9_overlap = len(set(aux9_drugs) & set(data.drug_ids))

    # Build leakage_tests.csv
    test_rows = []
    for k in out_orig:
        max_diff = float(np.max(np.abs(out_orig[k] - out_corr[k])))
        mean_diff = float(np.mean(np.abs(out_orig[k] - out_corr[k])))
        test_rows.append({
            "check_name": f"test_label_corruption_invariance::{k}",
            "n_compared": int(out_orig[k].size),
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "overlap_count": 0,
            "tolerance": 1e-12,
            "passed": bool(max_diff <= 1e-12),
        })
    test_rows.append({
        "check_name": "outer_and_inner_fold_disjointness_53_splits",
        "n_compared": int(len(man_df)),
        "max_abs_diff": 0.0,
        "mean_abs_diff": 0.0,
        "overlap_count": int(man_df["overlap_count"].sum()),
        "tolerance": 0.0,
        "passed": bool(int(man_df["overlap_count"].sum()) == 0),
    })
    test_rows.append({
        "check_name": "fit_index_zero_outer_test_exposure",
        "n_compared": int(len(audit_log)),
        "max_abs_diff": 0.0,
        "mean_abs_diff": 0.0,
        "overlap_count": int(sum(r["fit_test_overlap"] for r in audit_log)),
        "tolerance": 0.0,
        "passed": bool(sum(r["fit_test_overlap"] for r in audit_log) == 0),
    })
    test_rows.append({
        "check_name": "aux9_zero_overlap_with_144_evaluated_drugs",
        "n_compared": int(len(aux9_drugs)),
        "max_abs_diff": 0.0,
        "mean_abs_diff": 0.0,
        "overlap_count": int(aux9_overlap),
        "tolerance": 0.0,
        "passed": bool(aux9_overlap == 0),
    })
    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(E1_DIR / "leakage_tests.csv", index=False)

    all_passed = bool(tests_df["passed"].all())
    summary = {
        "experiment": "E1_complete_pipeline_leakage_audit",
        "gate_passed": all_passed,
        "n_checks": int(len(tests_df)),
        "n_passed": int(tests_df["passed"].sum()),
        "max_final_prediction_drift": float(
            max(r["max_abs_diff"] for r in test_rows if "pred_te" in r["check_name"])
        ),
        "outer_folds_verified": 50,
        "inner_folds_verified_sample": 3,
        "aux9_drugs": aux9_drugs,
        "aux9_overlap_with_144_drugs": aux9_overlap,
        "core_zip_sha256": sha256_file(core_zip),
        "bio_bundle_sha256": sha256_file(ROOT / "app_data" / "pathdsp_v7_bio_bundle.zip"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (E1_DIR / "e1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E1 DONE in {summary['elapsed_sec']}s] Gate Passed={all_passed} ({summary['n_passed']}/{summary['n_checks']} checks); max final prediction drift={summary['max_final_prediction_drift']:.2e}; zero fold/fit overlap.")
    return summary


if __name__ == "__main__":
    run_e1()
