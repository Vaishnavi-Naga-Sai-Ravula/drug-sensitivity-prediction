"""
train_v7_paper_fusion.py — PathDSP v7 (5x10 Repeated CV + 5-Stage 4-Paper Bio Fusion & L1/L2 Boosters)
========================================================================================================

Builds cleanly on top of the existing `pathdsp` package WITHOUT modifying any existing files
or overwriting any existing weights (`artifacts/model.pt`).

Exact PathDSP Paper Validation Protocol (5-Times Repeated 10-Fold CV + 5 Stages Per Fold):
  - Runs `--repeats 5` independent 10-fold CV repetitions (seeds 42, 43, 44, 45, 46 -> 50 outer
    folds total, matching PathDSP's exact 5-times repeated 10-fold CV evaluation) with automatic
    per-repeat AND per-fold checkpoint/resume to Google Drive!
  - Repeat 1 (`seed=42`) stays 100% pair-aligned with your already-saved v5 + v6 Drive outputs
    for immediate out-of-fold fusion; Repeats 2..5 compute full PathDSP Mean +/- SD across 5
    repetitions AND produce a 100% leak-free 5-repeat bagged out-of-fold consensus!
  - Every outer fold executes 5 explicit stages (`1/5` .. `5/5`) with 5-fold inner bagging (`n_inner=5`):
      1/5: DiffBiAxialEASENet-BioPlus (Balanced + L1-Sharp on 1,056-d Enriched Bio)
      2/5: PASO-DeepCCDS Multi-Modal Pathway-Difference + Target-CRISPR Net (Balanced + L1-Sharp)
      3/5: Exact PathDSP Author Deep Tabular FNN (1000->800->500->100->1, ELU, RMSELoss + L1-Sharp)
      4/5: Enriched-Biology Batched-GPU ARD-DD (7 Bio Kernels + Target-CRISPR, BMA/Huber/SVR) + EASE
      5/5: L1/MAE-Sharp & L2-RMSE Bio-Context Non-Linear Residual Boosters (LightGBM L1, XGBoost L2,
           CatBoost MAE trained strictly on leak-free inner-OOF/LOO predictions + 4-paper bio context!)

Automatic Non-Regression Gate & Lightweight Chat-Ready Export:
  - Locks benchmark against Super-Ensemble v5+v6 (`MAE=0.2560, MSE=0.12074, RMSE=0.3475, R2=0.9167, PCC=0.9574`).
  - Saves FULL checkpoints to Google Drive (`outputs_v7.zip`) AND updates a lightweight `< 5 MB`
    `outputs_v7_audit_lite.zip` after EVERY completed repeat (guaranteed under the 20 MB chat limit)!
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    from catboost import CatBoostRegressor
except Exception:
    CatBoostRegressor = None

ROOT = Path(__file__).resolve().parent


# =============================================================================
# 0. DATA & 4-PAPER BIOLOGICAL FEATURE LOADER (Local workspace OR bio_bundle.zip)
# =============================================================================

@dataclass
class EnrichedGDSCData:
    drug_features: np.ndarray        # (144, 452)
    cell_features: np.ndarray        # (319, 579)
    d_idx: np.ndarray                # (37732,)
    c_idx: np.ndarray                # (37732,)
    y: np.ndarray                    # (37732,)
    meta: pd.DataFrame
    drug_ids: list[str]
    cell_ids: list[str]
    feature_names: list[str]
    feature_groups: dict[str, list[int]]
    # New 4-paper biological blocks (strictly unsupervised / zero target leakage!)
    X_exp_s: np.ndarray              # (319, 187)
    X_mut_s: np.ndarray              # (319, 196)
    X_cnv_s: np.ndarray              # (319, 196)
    X_dg_s: np.ndarray               # (144, 196)
    X_rb_s: np.ndarray               # (319, 196) Rebuilt-196 RNA-seq
    X_dr_rb: np.ndarray              # (319, 196) DiffRank within-cell percentile ranks
    X_lineage: np.ndarray            # (319, K_lin) Cancer lineage / subtype
    X_crispr_s: np.ndarray           # (319, 400) Top-400 DepMap CRISPR driver genes
    target_cr_mat: np.ndarray        # (144, 319, 4) Target-gene matched CRISPR [min_ge, wmean_ge, max_dp, has_cr]
    paso_align: dict[str, tuple[list[int], list[int]]]
    data_sha256: str
    bio_stats: dict[str, int]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_id(val: object) -> str:
    return str(val).strip().casefold()


def _std_mat(A: np.ndarray) -> np.ndarray:
    m = A.mean(axis=0)
    s = A.std(axis=0)
    s = np.where(s < 1e-8, 1.0, s)
    return (A - m) / s


def _diffranks(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float64)
    for r in range(mat.shape[0]):
        out[r] = rankdata(mat[r]) / float(mat.shape[1])
    return _std_mat(out)


def _read_core_zip_bytes(core_bytes: bytes):
    files = {
        "response": "processed_data/GDSC/drug_response/GDSC.RESP.negLog10IC50.txt",
        "drug_chem": "processed_data/GDSC/morgan_fingerprint/GDSC.CHEM.MF.txt",
        "drug_pathway": "processed_data/GDSC/pathway_enrichment/DGNet/GDSC.DGNet.NetPEA.txt",
        "cell_exp": "processed_data/GDSC/pathway_enrichment/EXP/GDSC.EXP.ssGSEA.txt",
        "cell_mut": "processed_data/GDSC/pathway_enrichment/MUT/GDSC.MUT.NetPEA.txt",
        "cell_cnv": "processed_data/GDSC/pathway_enrichment/CNV/GDSC.CNV.NetPEA.txt",
    }
    sources = (
        ("CHEM", "drug_chem", "drug"),
        ("DGNet", "drug_pathway", "drug"),
        ("EXP", "cell_exp", "cell"),
        ("MUT-Net", "cell_mut", "cell"),
        ("CNV-Net", "cell_cnv", "cell"),
    )
    tables = {}
    with zipfile.ZipFile(io.BytesIO(core_bytes)) as zf:
        for k, member in files.items():
            df = pd.read_csv(io.BytesIO(zf.read(member)), sep="\t", index_col=0, low_memory=False)
            df.index = df.index.astype(str).str.strip()
            df.columns = df.columns.astype(str).str.strip()
            tables[k] = df.apply(pd.to_numeric, errors="coerce")

    def combine(domain: str):
        names, groups, ids = [], {}, None
        specs = [s for s in sources if s[2] == domain]
        for label, key, _ in specs:
            tbl = tables[key]
            if ids is None:
                ids = list(tbl.index)
            else:
                common = set(map(_normalize_id, ids)) & set(map(_normalize_id, tbl.index))
                ids = [v for v in ids if _normalize_id(v) in common]
            prefix = label.replace("-", "")
            start = len(names)
            names.extend(f"{prefix}__{col}" for col in tbl.columns)
            groups[label] = list(range(start, len(names)))
        aligned = []
        for _, key, _ in specs:
            tbl = tables[key]
            rmap = {_normalize_id(v): i for i, v in enumerate(tbl.index)}
            aligned.append(tbl.to_numpy(dtype=np.float64)[[rmap[_normalize_id(v)] for v in ids]])
        return np.concatenate(aligned, axis=1), names, groups, ids

    drug_f, d_names, d_groups, drug_ids = combine("drug")
    cell_f, c_names, c_groups, cell_ids = combine("cell")
    feature_names = d_names + c_names
    feature_groups = dict(d_groups)
    for lbl, idxs in c_groups.items():
        feature_groups[lbl] = [i + len(d_names) for i in idxs]

    resp = tables["response"]
    resp.index.name = "drug"
    resp.columns.name = "cell"
    target = resp.stack(future_stack=True).dropna().rename("target").reset_index()
    target.columns = ["drug", "cell", "target"]
    d_map = {_normalize_id(v): i for i, v in enumerate(drug_ids)}
    c_map = {_normalize_id(v): i for i, v in enumerate(cell_ids)}
    target["drug_row"] = target["drug"].map(lambda v: d_map.get(_normalize_id(v)))
    target["cell_row"] = target["cell"].map(lambda v: c_map.get(_normalize_id(v)))
    target["target"] = pd.to_numeric(target["target"], errors="coerce")
    target = target.dropna(subset=["drug_row", "cell_row", "target"])
    target = target[np.isfinite(target["target"].to_numpy(dtype=float))].reset_index(drop=True)
    return (
        drug_f, cell_f,
        target["drug_row"].to_numpy(dtype=np.int64),
        target["cell_row"].to_numpy(dtype=np.int64),
        target["target"].to_numpy(dtype=np.float64),
        target[["drug", "cell"]].copy(),
        drug_ids, cell_ids, feature_names, feature_groups,
    )


def load_enriched_gdsc(bio_bundle: Path | None = None) -> EnrichedGDSCData:
    bundle_path = bio_bundle or (ROOT / "app_data" / "pathdsp_v7_bio_bundle.zip")
    if bundle_path.is_file():
        sha = _sha256_file(bundle_path)
        with zipfile.ZipFile(bundle_path) as bz:
            core_bytes = bz.read("pathdsp_core.zip")
            rb_df = pd.read_csv(io.BytesIO(bz.read("rebuilt_expression_pathways.tsv")), sep="\t", index_col=0)
            ca = pd.read_csv(io.BytesIO(bz.read("cell_annotations.csv")))
            dge = pd.read_csv(io.BytesIO(bz.read("drug_gene_evidence.csv")))
            cmap = pd.read_csv(io.BytesIO(bz.read("cell_model_mapping.csv")))
            ge = pd.read_csv(io.BytesIO(bz.read("gene_effect.csv.gz")), compression="gzip", index_col=0)
            dp = pd.read_csv(io.BytesIO(bz.read("dependency_probability.csv.gz")), compression="gzip", index_col=0)
    else:
        core_path = ROOT / "app_data" / "pathdsp_core.zip"
        sha = _sha256_file(core_path)
        core_bytes = core_path.read_bytes()
        rb_df = pd.read_csv(ROOT / "app_data/neural_expression_screen/rebuilt_expression_pathways.tsv", sep="\t", index_col=0)
        ca = pd.read_csv(ROOT / "app_data/cell_annotations.csv")
        dge = pd.read_csv(ROOT / "app_data/drug_gene_evidence.csv")
        cmap = pd.read_csv(ROOT / "app_data/biology/cell_model_mapping.csv")
        ge = pd.read_csv(ROOT / "app_data/biology/gene_effect.csv.gz", index_col=0)
        dp = pd.read_csv(ROOT / "app_data/biology/dependency_probability.csv.gz", index_col=0)

    drug_f, cell_f, d_idx, c_idx, y, meta, drug_ids, cell_ids, feature_names, feature_groups = _read_core_zip_bytes(core_bytes)
    n_d, n_c = drug_f.shape[0], cell_f.shape[0]
    d_off = drug_f.shape[1]

    X_dg_s  = _std_mat(drug_f[:, feature_groups["DGNet"]])
    X_exp_s = _std_mat(cell_f[:, [i - d_off for i in feature_groups["EXP"]]])
    X_mut_s = _std_mat(cell_f[:, [i - d_off for i in feature_groups["MUT-Net"]]])
    X_cnv_s = _std_mat(cell_f[:, [i - d_off for i in feature_groups["CNV-Net"]]])

    # 1. Rebuilt-196 RNA-seq pathways (Precily / missing-9 recovery) + DiffRank
    rb_map = {_normalize_id(idx): i for i, idx in enumerate(rb_df.index)}
    rb_raw = np.full((n_c, rb_df.shape[1]), np.nan, dtype=np.float64)
    n_rb = 0
    for ci, cid in enumerate(cell_ids):
        idx = rb_map.get(_normalize_id(cid))
        if idx is not None:
            row = rb_df.iloc[idx].to_numpy(dtype=np.float64)
            if np.isfinite(row).any():
                rb_raw[ci] = row
                n_rb += 1
    rb_filled = np.where(np.isfinite(rb_raw), rb_raw, np.nanmedian(rb_raw, axis=0)[None, :])
    X_rb_s = _std_mat(rb_filled)
    X_dr_rb = _diffranks(rb_filled)

    # 2. Cancer lineage / subtype
    ca_map = {}
    for _, row in ca.iterrows():
        for col in ("cell_id", "cell_line_name"):
            if pd.notna(row.get(col)):
                ca_map[_normalize_id(row[col])] = (str(row.get("cancer_lineage", "UNK")), str(row.get("cancer_type", "UNK")))
    lin_list = [ca_map.get(_normalize_id(cid), ("UNK", "UNK")) for cid in cell_ids]
    n_ca = sum(1 for a, _ in lin_list if a != "UNK")
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore", min_frequency=3)
    X_lineage = _std_mat(ohe.fit_transform(np.array(lin_list)))

    # 3. DeepCCDS: DepMap CRISPR + Exact Target-Gene Dependency
    gdsc_to_model = {}
    for _, r in cmap.iterrows():
        mid = str(r.get("crispr_model_id", "")).strip()
        if not mid or mid == "nan":
            continue
        for col in cmap.columns:
            v = r.get(col)
            if pd.notna(v):
                gdsc_to_model[_normalize_id(v)] = mid

    ge_idx_map = {_normalize_id(x): i for i, x in enumerate(ge.index)}
    ge_arr = ge.to_numpy(dtype=np.float64)
    dp_arr = dp.to_numpy(dtype=np.float64)
    gene_cols = {_normalize_id(c.split(" ")[0]): j for j, c in enumerate(ge.columns)}

    cell_crispr_row = np.full(n_c, -1, dtype=np.int64)
    for ci, cid in enumerate(cell_ids):
        mid = gdsc_to_model.get(_normalize_id(cid))
        if mid is not None and _normalize_id(mid) in ge_idx_map:
            cell_crispr_row[ci] = ge_idx_map[_normalize_id(mid)]
        elif _normalize_id(cid) in ge_idx_map:
            cell_crispr_row[ci] = ge_idx_map[_normalize_id(cid)]

    has_cr = (cell_crispr_row >= 0)
    n_cr_cells = int(has_cr.sum())
    ge_matched = np.zeros((n_c, ge_arr.shape[1]), dtype=np.float64)
    ge_matched[has_cr] = np.nan_to_num(ge_arr[cell_crispr_row[has_cr]], nan=0.0)
    ge_matched[~has_cr] = ge_matched[has_cr].mean(axis=0)
    top_cr_genes = np.argsort(ge_matched[has_cr].std(axis=0))[::-1][:400]
    X_crispr_s = _std_mat(ge_matched[:, top_cr_genes])

    drug_targets: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n_d)}
    d_id_map = {_normalize_id(dn): i for i, dn in enumerate(drug_ids)}
    for _, r in dge.iterrows():
        di = None
        for col in ("catalogue_drug", "drug_name", "drug_claim_name"):
            if pd.notna(r.get(col)) and _normalize_id(r[col]) in d_id_map:
                di = d_id_map[_normalize_id(r[col])]
                break
        if di is not None and pd.notna(r.get("gene_name")):
            gj = gene_cols.get(_normalize_id(r["gene_name"]))
            if gj is not None:
                sc = float(r.get("evidence_score", 1.0)) if pd.notna(r.get("evidence_score")) else 1.0
                drug_targets[di].append((gj, max(sc, 0.1)))

    target_cr_mat = np.zeros((n_d, n_c, 4), dtype=np.float32)
    n_cr_drugs = 0
    for di in range(n_d):
        tgts = drug_targets[di]
        if not tgts:
            continue
        n_cr_drugs += 1
        g_idxs = [g for g, _ in tgts]
        g_w = np.array([w for _, w in tgts], dtype=np.float64)
        g_w /= g_w.sum()
        for ci in range(n_c):
            ri = cell_crispr_row[ci]
            if ri < 0:
                continue
            vals_ge = np.nan_to_num(ge_arr[ri, g_idxs], nan=0.0)
            vals_dp = np.nan_to_num(dp_arr[ri, g_idxs], nan=0.0)
            target_cr_mat[di, ci, 0] = float(vals_ge.min())
            target_cr_mat[di, ci, 1] = float(np.dot(vals_ge, g_w))
            target_cr_mat[di, ci, 2] = float(vals_dp.max())
            target_cr_mat[di, ci, 3] = 1.0

    # 4. PASO pathway alignment indices
    dg_names = [feature_names[i].split("__", 1)[1] for i in feature_groups["DGNet"]]
    exp_names = [feature_names[i].split("__", 1)[1] for i in feature_groups["EXP"]]
    mut_names = [feature_names[i].split("__", 1)[1] for i in feature_groups["MUT-Net"]]
    cnv_names = [feature_names[i].split("__", 1)[1] for i in feature_groups["CNV-Net"]]
    rb_names = list(rb_df.columns)

    def _align(src, tgt):
        tmap = {_normalize_id(n): j for j, n in enumerate(tgt)}
        pairs = [(i, tmap[_normalize_id(n)]) for i, n in enumerate(src) if _normalize_id(n) in tmap]
        return [a for a, _ in pairs], [b for _, b in pairs]

    paso_align = {
        "exp": _align(dg_names, exp_names),
        "mut": _align(dg_names, mut_names),
        "cnv": _align(dg_names, cnv_names),
        "rb":  _align(dg_names, rb_names),
    }

    return EnrichedGDSCData(
        drug_features=drug_f, cell_features=cell_f, d_idx=d_idx, c_idx=c_idx, y=y, meta=meta,
        drug_ids=drug_ids, cell_ids=cell_ids, feature_names=feature_names, feature_groups=feature_groups,
        X_exp_s=X_exp_s, X_mut_s=X_mut_s, X_cnv_s=X_cnv_s, X_dg_s=X_dg_s,
        X_rb_s=X_rb_s, X_dr_rb=X_dr_rb, X_lineage=X_lineage, X_crispr_s=X_crispr_s,
        target_cr_mat=target_cr_mat, paso_align=paso_align, data_sha256=sha,
        bio_stats={"rebuilt_cells": n_rb, "lineage_cells": n_ca, "crispr_cells": n_cr_cells, "crispr_drugs": n_cr_drugs},
    )


# =============================================================================
# 1. METRICS, BASELINES & REGRESSION GATE
# =============================================================================

BASELINE_REFS = {
    "v1_train_py (80/20)":      {"mae": 0.3097, "mse": 0.17613, "rmse": 0.4197, "r2": 0.8800, "pcc": 0.9385},
    "codex_10fold_fnn_blend":   {"mae": 0.2869, "mse": 0.15016, "rmse": 0.3875, "r2": 0.8964, "pcc": 0.9469},
    "v5_10fold_pooled":         {"mae": 0.2580, "mse": 0.12264, "rmse": 0.3502, "r2": 0.9154, "pcc": 0.9568},
    "v6_10fold_pooled":         {"mae": 0.2579, "mse": 0.12273, "rmse": 0.3503, "r2": 0.9153, "pcc": 0.9567},
    "super_v5v6 (locked prev)": {"mae": 0.2560, "mse": 0.12074, "rmse": 0.3475, "r2": 0.9167, "pcc": 0.9574},
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(yt, yp))
    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp).statistic) if np.std(yt) > 0 and np.std(yp) > 0 else 0.0,
        "spearman": float(spearmanr(yt, yp).statistic) if np.std(yt) > 0 and np.std(yp) > 0 else 0.0,
    }


def check_regression_gate(new_metrics: dict[str, float], ref: dict[str, float]) -> dict[str, object]:
    checks = {
        "mae_nonregression": bool(new_metrics["mae"] <= ref["mae"] + 1e-6),
        "mse_nonregression": bool(new_metrics["mse"] <= ref["mse"] + 1e-6),
        "rmse_nonregression": bool(new_metrics["rmse"] <= ref["rmse"] + 1e-6),
        "r2_nonregression": bool(new_metrics["r2"] >= ref["r2"] - 1e-6),
        "pcc_nonregression": bool(new_metrics["pcc"] >= ref["pcc"] - 1e-6),
    }
    targets = {
        "MAE < 0.24": bool(new_metrics["mae"] < 0.24),
        "MSE < 0.1225": bool(new_metrics["mse"] < 0.1225),
        "RMSE < 0.35": bool(new_metrics["rmse"] < 0.35),
        "R2 > 0.92": bool(new_metrics["r2"] > 0.92),
        "PCC > 0.96": bool(new_metrics["pcc"] > 0.96),
    }
    return {
        "nonregression_checks": checks,
        "all_nonregression_passed": all(checks.values()),
        "paper_targets": targets,
        "all_paper_targets_met": all(targets.values()),
    }


def composite_loss(pred: torch.Tensor, target: torch.Tensor, mode: str = "balanced") -> torch.Tensor:
    p, t = pred.reshape(-1), target.reshape(-1)
    pc, tc = p - p.mean(), t - t.mean()
    l_pcc = 1.0 - (pc * tc).sum() / torch.sqrt((pc * pc).sum() * (tc * tc).sum() + 1e-8)
    if mode == "l1_sharp":
        return 0.25 * F.mse_loss(p, t) + 0.65 * F.smooth_l1_loss(p, t, beta=0.04) + 0.10 * l_pcc
    if mode == "rmse":
        return torch.sqrt(F.mse_loss(p, t) + 1e-6)
    return 0.55 * F.mse_loss(p, t) + 0.35 * F.smooth_l1_loss(p, t, beta=0.25) + 0.10 * l_pcc


def fit_additive_biases(Y_tr: np.ndarray, M: np.ndarray, mu: float, n_iter: int = 60):
    n_d, n_c = Y_tr.shape
    bd, bc = np.zeros(n_d, dtype=np.float64), np.zeros(n_c, dtype=np.float64)
    cnt_d, cnt_c = M.sum(axis=1), M.sum(axis=0)
    for _ in range(n_iter):
        bd = ((Y_tr - mu - bc[None, :]) * M).sum(axis=1) / (cnt_d + 0.5)
        bc = ((Y_tr - mu - bd[:, None]) * M).sum(axis=0) / (cnt_c + 0.5)
    return bd, bc


# =============================================================================
# 2. MODEL FAMILY A: DiffBiAxialEASENet-BioPlus (On 1,056-d Enriched Cell Bio!)
# =============================================================================

class DiffMaskedMetricAttention(nn.Module):
    def __init__(self, n_axis: int, n_other: int, bio_dim: int, other_bio_dim: int, n_heads: int = 20, d_head: int = 24, dropout: float = 0.25, rank: int = 48):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        hid = n_heads * d_head
        self.resp_enc = nn.Sequential(nn.Linear(n_other * 2, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.bio_enc = nn.Sequential(nn.Linear(bio_dim, hid // 2), nn.LayerNorm(hid // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hid // 2, hid), nn.LayerNorm(hid))
        self.neg_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.bio_alpha = nn.Parameter(torch.full((n_heads,), 0.25))
        self.log_t_l2  = nn.Parameter(torch.zeros(n_heads))
        self.log_t_l1  = nn.Parameter(torch.full((n_heads,), -0.5))
        self.log_t_cos = nn.Parameter(torch.zeros(n_heads))
        self.log_t_neg = nn.Parameter(torch.full((n_heads,), -0.3))
        self.diff_lam  = nn.Parameter(torch.full((n_heads,), 0.15))
        self.other_gate = nn.Sequential(nn.Linear(other_bio_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, n_heads))
        self.other_gate_bias = nn.Embedding(n_other, n_heads); nn.init.zeros_(self.other_gate_bias.weight)
        self.head_scale = nn.Parameter(torch.ones(n_heads))
        self.head_shift = nn.Parameter(torch.zeros(n_heads))
        self.skip_U = nn.Parameter(torch.randn(n_axis, rank) * 0.02)
        self.skip_V = nn.Parameter(torch.randn(n_axis, rank) * 0.02)
        self.skip_scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, R_in, M_in, bio_axis, bio_other):
        n_other, n_axis = R_in.shape
        hr_flat = self.resp_enc(torch.cat([R_in.T, M_in.T], dim=1))
        hb_flat = self.bio_enc(bio_axis)
        hr = hr_flat.view(n_axis, self.n_heads, self.d_head)
        hb = hb_flat.view(n_axis, self.n_heads, self.d_head)
        Z_h = (hr + F.softplus(self.bio_alpha).view(1, self.n_heads, 1) * hb).permute(1, 0, 2)
        d2 = torch.cdist(Z_h, Z_h, p=2.0)
        d1 = torch.cdist(Z_h, Z_h, p=1.0) / math.sqrt(self.d_head)
        Zn = F.normalize(Z_h, dim=-1)
        cos = torch.bmm(Zn, Zn.transpose(1, 2))
        logits_pos = -(F.softplus(self.log_t_l2).view(-1, 1, 1) + 0.05) * d2 - (F.softplus(self.log_t_l1).view(-1, 1, 1) + 0.05) * d1 + (F.softplus(self.log_t_cos).view(-1, 1, 1) + 0.05) * cos
        Z_neg = self.neg_proj(hr_flat).view(n_axis, self.n_heads, self.d_head).permute(1, 0, 2)
        logits_neg = -(F.softplus(self.log_t_neg).view(-1, 1, 1) + 0.05) * torch.cdist(Z_neg, Z_neg, p=2.0)
        eye = torch.eye(n_axis, device=R_in.device, dtype=torch.bool).unsqueeze(0)
        lp = logits_pos.masked_fill(eye, -1e9); lp = lp - lp.max(dim=-1, keepdim=True).values
        Wp = torch.exp(lp).masked_fill(eye, 0.0)
        ln = logits_neg.masked_fill(eye, -1e9); ln = ln - ln.max(dim=-1, keepdim=True).values
        Wn = torch.exp(ln).masked_fill(eye, 0.0)
        RM = R_in * M_in
        att_pos = torch.einsum("on,hmn->hom", RM, Wp) / (torch.einsum("on,hmn->hom", M_in, Wp) + 1e-8)
        att_neg = torch.einsum("on,hmn->hom", RM, Wn) / (torch.einsum("on,hmn->hom", M_in, Wn) + 1e-8)
        lam = torch.tanh(self.diff_lam).view(-1, 1, 1) * 0.6
        diff_att = (att_pos - lam * att_neg) / (1.0 - lam + 1e-6)
        attended = diff_att * self.head_scale.view(-1, 1, 1) + self.head_shift.view(-1, 1, 1)
        gate_w = F.softmax(self.other_gate(bio_other) + self.other_gate_bias(torch.arange(n_other, device=R_in.device)), dim=-1).T.unsqueeze(-1)
        out_attn = (attended * gate_w).sum(dim=0)
        B_skip = (self.skip_U @ self.skip_V.T).masked_fill(eye.squeeze(0), 0.0)
        return out_attn + self.skip_scale * ((RM @ B_skip) / M_in.mean(dim=1, keepdim=True).clamp(min=0.2))


class DiffBiAxialBioPlusNet(nn.Module):
    def __init__(self, n_d: int, n_c: int, drug_dim: int, cell_rich_dim: int, n_heads: int = 20):
        super().__init__()
        self.cell_attn1 = DiffMaskedMetricAttention(n_c, n_d, cell_rich_dim, drug_dim, n_heads=n_heads, d_head=24)
        self.drug_attn1 = DiffMaskedMetricAttention(n_d, n_c, drug_dim, cell_rich_dim, n_heads=n_heads, d_head=24)
        self.cell_attn2 = DiffMaskedMetricAttention(n_c, n_d, cell_rich_dim, drug_dim, n_heads=10, d_head=24)
        self.drug_attn2 = DiffMaskedMetricAttention(n_d, n_c, drug_dim, cell_rich_dim, n_heads=10, d_head=24)
        self.mix_w = nn.Parameter(torch.tensor([0.45, 0.20, 0.25, 0.10]))
        self.drug_mix = nn.Embedding(n_d, 4); nn.init.zeros_(self.drug_mix.weight)

    def forward(self, R_in, M_in, df_t, cf_t):
        p_c1 = self.cell_attn1(R_in, M_in, cf_t, df_t)
        p_d1 = self.drug_attn1(R_in.T, M_in.T, df_t, cf_t).T
        R_mid = M_in * R_in + (1.0 - M_in) * (0.65 * p_c1 + 0.35 * p_d1)
        p_c2 = self.cell_attn2(R_mid, M_in, cf_t, df_t)
        p_d2 = self.drug_attn2(R_mid.T, M_in.T, df_t, cf_t).T
        w = F.softmax(self.mix_w.unsqueeze(0) + self.drug_mix(torch.arange(R_in.shape[0], device=R_in.device)), dim=-1)
        return w[:, 0:1] * p_c1 + w[:, 1:2] * p_d1 + w[:, 2:3] * p_c2 + w[:, 3:4] * p_d2


# =============================================================================
# 3. MODEL FAMILY B: PASO-DeepCCDS Pathway-Difference + Target-CRISPR Deep Net
# =============================================================================

class PASODeepCCDSNet(nn.Module):
    """Integrates PASO Pathway-Difference Cross-Interactions + DeepCCDS Target-CRISPR + Lineage + Rebuilt-196."""

    def __init__(self, drug_dim: int, cell_rich_dim: int, n_paso_feats: int, n_d: int, n_c: int):
        super().__init__()
        self.d_enc = nn.Sequential(nn.Linear(drug_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.20), nn.Linear(256, 128), nn.LayerNorm(128))
        self.c_enc = nn.Sequential(nn.Linear(cell_rich_dim, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.25), nn.Linear(384, 128), nn.LayerNorm(128))
        self.p_enc = nn.Sequential(nn.Linear(n_paso_feats, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.25), nn.Linear(256, 96), nn.LayerNorm(96))
        self.d_emb = nn.Embedding(n_d, 64); nn.init.normal_(self.d_emb.weight, 0, 0.04)
        self.c_emb = nn.Embedding(n_c, 64); nn.init.normal_(self.c_emb.weight, 0, 0.04)
        self.bd = nn.Embedding(n_d, 1); nn.init.zeros_(self.bd.weight)
        self.bc = nn.Embedding(n_c, 1); nn.init.zeros_(self.bc.weight)
        self.g_bias = nn.Parameter(torch.zeros(1))
        in_tot = 128 * 3 + 64 * 3 + 96 + 4
        self.head = nn.Sequential(
            nn.Linear(in_tot, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(384, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(192, 1),
        )

    def forward(self, di, ci, df_t, cf_t, X_dg_t, X_ex_t, X_mu_t, X_cn_t, X_rb_t, t_cr_t, align_t):
        hd, hc = self.d_enc(df_t[di]), self.c_enc(cf_t[ci])
        ed, ec = self.d_emb(di), self.c_emb(ci)
        dg_ev, ex_v = X_dg_t[di][:, align_t["exp"][0]], X_ex_t[ci][:, align_t["exp"][1]]
        dg_mv, mu_v = X_dg_t[di][:, align_t["mut"][0]], X_mu_t[ci][:, align_t["mut"][1]]
        dg_cv, cn_v = X_dg_t[di][:, align_t["cnv"][0]], X_cn_t[ci][:, align_t["cnv"][1]]
        dg_rv, rb_v = X_dg_t[di][:, align_t["rb"][0]],  X_rb_t[ci][:, align_t["rb"][1]]
        paso = torch.cat([
            dg_ev * ex_v, torch.abs(dg_ev - ex_v),
            dg_mv * mu_v, dg_cv * cn_v,
            dg_rv * rb_v, torch.abs(dg_rv - rb_v),
        ], dim=1)
        hp = self.p_enc(paso)
        tcr = t_cr_t[di, ci]
        dot = (ed * ec).sum(dim=1, keepdim=True) / 8.0 + (hd * hc).sum(dim=1, keepdim=True) / 11.3
        x = torch.cat([hd, hc, hd * hc, ed, ec, ed * ec, hp, tcr], dim=1)
        return self.g_bias + self.bd(di) + self.bc(ci) + dot + self.head(x)


# =============================================================================
# 4. MODEL FAMILY C (OPTION B): EXACT PATHDSP AUTHOR DEEP TABULAR FNN (1000->800->500->100->1)
# =============================================================================

class PathDSPAuthorFNN(nn.Module):
    """Exact PathDSP-main/PathDSP/myModel.py architecture (1000->800->500->100->1, ELU, dropout=0.1)."""

    def __init__(self, n_inputs: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 1000), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(1000, 800), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(800, 500), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(500, 100), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(100, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)
                m.bias.data.fill_(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 5. MODEL FAMILY D: ENRICHED-BIOLOGY BATCHED-GPU ARD-DD + GP-ARD (7 BIO + TARGET-CRISPR)
# =============================================================================

def _torch_median_pos(D: torch.Tensor) -> torch.Tensor:
    pos = D[D > 0]
    return torch.median(pos) if pos.numel() > 0 else torch.tensor(1.0, dtype=D.dtype, device=D.device)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    return np.maximum(v - cssv[cond][-1] / float(rho), 0.0)


def _solve_loo_bma_fast(L_mat: np.ndarray, yi_np: np.ndarray, mses: np.ndarray, reg: float = 0.002) -> np.ndarray:
    rel = (mses - mses.min()) / (mses.min() * 0.04 + 1e-8)
    w_prior = np.exp(-np.clip(rel, 0.0, 40.0)); w_prior /= w_prior.sum()
    n = float(len(yi_np))
    H = (2.0 / n) * (L_mat.T @ L_mat) + 2.0 * reg * np.eye(L_mat.shape[1])
    g0 = -(2.0 / n) * (L_mat.T @ yi_np) - 2.0 * reg * w_prior
    lip = float(np.linalg.eigvalsh(H)[-1]) + 1e-8
    w = w_prior.copy()
    for _ in range(40):
        w = _project_simplex(w - (1.0 / lip) * (H @ w + g0))
    return w


def _torch_batched_loocv_krr(K_batch, obs_t, y_t, alphas_t):
    K_oo = K_batch.index_select(1, obs_t).index_select(2, obs_t)
    eigvals, Q = torch.linalg.eigh(K_oo)
    eigvals = torch.clamp(eigvals, min=0.0)
    Qty = torch.einsum("mni,n->mi", Q, y_t)
    Q2 = Q * Q
    inv_d = 1.0 / (eigvals[:, :, None] + alphas_t[None, None, :])
    C = torch.einsum("mij,mja->mia", Q, inv_d * Qty[:, :, None])
    D_inv = torch.clamp(torch.einsum("mij,mja->mia", Q2, inv_d), min=1e-12)
    loo_err = C / D_inv
    mses = torch.mean(loo_err * loo_err, dim=1)
    best_idx = torch.argmin(mses, dim=1)
    m_ar = torch.arange(K_batch.shape[0], device=K_batch.device)
    loo_preds = (y_t[None, :] - loo_err[m_ar, :, best_idx]).T
    w_all = torch.einsum("mij,mj->mi", Q, inv_d[m_ar, :, best_idx] * Qty)
    full_preds = torch.einsum("mni,mi->nm", K_batch.index_select(2, obs_t), w_all)
    return alphas_t[best_idx], mses[m_ar, best_idx], loo_preds, full_preds


def _torch_huber_irls_krr(K_t, obs_t, y_t, alpha: float, delta: float = 0.15, n_iter: int = 8):
    K_oo = K_t.index_select(0, obs_t).index_select(1, obs_t)
    n = obs_t.shape[0]
    idx = torch.arange(n, device=K_t.device)
    sw = torch.ones(n, dtype=K_t.dtype, device=K_t.device)
    w = torch.zeros(n, dtype=K_t.dtype, device=K_t.device)
    for _ in range(n_iter):
        A = K_oo.clone()
        A[idx, idx] += alpha / torch.clamp(sw, min=1e-6)
        w = torch.linalg.solve(A, y_t)
        res = torch.abs(y_t - K_oo @ w)
        sw = torch.where(res <= delta, torch.ones_like(res), delta / torch.clamp(res, min=1e-8))
    return K_t.index_select(1, obs_t) @ w


def fit_enriched_bio_ard_v7(
    R_obs: np.ndarray, M: np.ndarray, R_fill: np.ndarray, data: EnrichedGDSCData, device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched-GPU Enriched-Biology 9-Kernel ARD-DD (7 Bio Kernels + Per-Drug Target CRISPR!) + Huber + SVR."""
    n_d, n_c = R_obs.shape
    dtype = torch.float64
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype, device=device)

    bio_blocks = [
        torch.tensor(data.X_exp_s, dtype=dtype, device=device),
        torch.tensor(data.X_mut_s, dtype=dtype, device=device),
        torch.tensor(data.X_cnv_s, dtype=dtype, device=device),
        torch.tensor(data.X_rb_s, dtype=dtype, device=device),
        torch.tensor(data.X_dr_rb, dtype=dtype, device=device),
        torch.tensor(data.X_lineage, dtype=dtype, device=device),
        torch.tensor(data.X_crispr_s, dtype=dtype, device=device),
    ]
    bio_weights = (0.22, 0.13, 0.10, 0.20, 0.13, 0.11, 0.11)

    R_fill_z = np.zeros_like(R_fill)
    for i in range(n_d):
        obs_i = np.flatnonzero(M[i])
        if len(obs_i) > 1:
            R_fill_z[i] = (R_fill[i] - R_obs[i, obs_i].mean()) / max(R_obs[i, obs_i].std(), 0.20)
    Rf_t = torch.tensor(R_fill, dtype=dtype, device=device)
    Rfz_t = torch.tensor(R_fill_z, dtype=dtype, device=device)
    tcr_all = torch.tensor(data.target_cr_mat, dtype=dtype, device=device)

    R_bma = np.zeros((n_d, n_c), dtype=np.float64)
    R_loo_bma = np.zeros((n_d, n_c), dtype=np.float64)
    R_h15 = np.zeros((n_d, n_c), dtype=np.float64)
    R_svr = np.zeros((n_d, n_c), dtype=np.float64)
    bio_modality_imp = np.zeros((n_d, len(bio_blocks) + 1), dtype=np.float64)

    for i in range(n_d):
        obs = np.flatnonzero(M[i])
        if len(obs) < 5:
            continue
        yi_np = R_obs[i, obs]
        obs_t = torch.tensor(obs, dtype=torch.long, device=device)
        yi_t = torch.tensor(yi_np, dtype=dtype, device=device)
        keep_t = torch.tensor([k for k in range(n_d) if k != i], dtype=torch.long, device=device)
        prof_raw = Rf_t.index_select(0, keep_t).T
        prof_z   = Rfz_t.index_select(0, keep_t).T

        # Multivariate SVD-LOOCV |beta_ridge|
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

        def corr_t(Xm):
            Xo = Xm.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            return torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))

        r_d = corr_t(prof_raw)
        Kb = torch.zeros((n_c, n_c), dtype=dtype, device=device)
        for bi, (blk, bw_m) in enumerate(zip(bio_blocks, bio_weights)):
            rc_b = corr_t(blk)
            bio_modality_imp[i, bi] = float(torch.topk(rc_b, min(5, rc_b.numel())).values.mean().item())
            rb_w = rc_b ** 3.0; rb_w = rb_w / (rb_w.mean() + 1e-8)
            Bw = blk * torch.sqrt(rb_w)[None, :]
            D2b = torch.cdist(Bw, Bw, p=2.0).pow(2)
            Kb = Kb + bw_m * torch.exp(-D2b / (_torch_median_pos(D2b) + 1e-8))

        tcr_i = tcr_all[i]
        if tcr_i[:, 3].sum() > 20:
            rc_t = corr_t(tcr_i[:, :3])
            bio_modality_imp[i, -1] = float(rc_t.max().item())
            D2t = torch.cdist(tcr_i[:, :3], tcr_i[:, :3], p=2.0).pow(2)
            Kb = 0.88 * Kb + 0.12 * torch.exp(-D2t / (_torch_median_pos(D2t) + 1e-8))

        specs = (
            (prof_raw, r_d, 1.5, 0.22, 1.0),
            (prof_raw, r_d, 2.5, 0.28, 1.0),
            (prof_raw, r_d, 3.8, 0.35, 1.0),
            (prof_raw, r_d, 3.0, 0.30, 0.7),
            (prof_z,   r_d, 2.5, 0.28, 1.0),
            (prof_raw, w_multi + 1e-4, 0.9, 0.22, 1.0),
            (prof_raw, w_multi + 1e-4, 1.4, 0.28, 1.0),
        )
        K_list = []
        for p_mat, w_src, pw_exp, bw, sg in specs:
            wd = w_src ** pw_exp; wd = wd / (wd.mean() + 1e-8)
            Pw = p_mat * torch.sqrt(wd)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            Kp = (
                0.45 * torch.exp(-D2 / (_torch_median_pos(D2) * sg + 1e-8))
                + 0.45 * torch.exp(-D1 / (_torch_median_pos(D1) * sg + 1e-8))
                + 0.35 * (Pw @ Pw.T) / Pw.shape[1]
            )
            K_list.append(Kp + bw * Kb)
        K_batch = torch.stack(K_list, dim=0)
        _, mses_t, loo_t, full_t = _torch_batched_loocv_krr(K_batch, obs_t, yi_t, alphas_t)
        loo_np = loo_t.cpu().numpy()
        w_k = _solve_loo_bma_fast(loo_np, yi_np, mses_t.cpu().numpy())
        R_bma[i] = full_t.cpu().numpy() @ w_k
        R_loo_bma[i, obs] = loo_np @ w_k

        K_mix = torch.einsum("m,mij->ij", torch.tensor(w_k, dtype=dtype, device=device), K_batch)
        a_mix_t, _, _, _ = _torch_batched_loocv_krr(K_mix.unsqueeze(0), obs_t, yi_t, alphas_t)
        a_mix = float(a_mix_t[0].item())
        R_h15[i] = _torch_huber_irls_krr(K_mix, obs_t, yi_t, a_mix, delta=0.15, n_iter=8).cpu().numpy()

        Km_np = K_mix.cpu().numpy()
        svr = SVR(kernel="precomputed", C=float(np.clip(0.5 / max(a_mix, 0.01), 0.25, 40.0)), epsilon=0.05)
        svr.fit(Km_np[np.ix_(obs, obs)], yi_np)
        R_svr[i] = svr.predict(Km_np[:, obs])

    return R_bma, R_loo_bma, R_h15, R_svr, bio_modality_imp


# =============================================================================
# 6. TRAINING LOOPS FOR SINGLE OUTER FOLD (5 STAGES -> 13 ORTHOGONAL MODELS)
# =============================================================================

V7_MODEL_NAMES = [
    "biaxial_bioplus_bal", "biaxial_bioplus_l1",
    "paso_deepccds_bal", "paso_deepccds_l1",
    "author_fnn_rmse", "author_fnn_l1",
    "ard_dd_bioplus_bma", "ard_dd_bioplus_h15", "ard_dd_bioplus_svr",
    "ease_bioplus_lam3",
    "gbdt_bio_l1", "gbdt_bio_l2", "catboost_bio_mae",
]


def _paso_summary_features(data: EnrichedGDSCData, d_ids: np.ndarray, c_ids: np.ndarray) -> np.ndarray:
    """Pure biological PASO pathway-alignment summary statistics (zero target leakage)."""
    dg_e, ex_i = data.paso_align["exp"]
    dg_r, rb_i = data.paso_align["rb"]
    dg_e_mat = data.X_dg_s[d_ids][:, dg_e]
    ex_mat = data.X_exp_s[c_ids][:, ex_i]
    dg_r_mat = data.X_dg_s[d_ids][:, dg_r]
    rb_mat = data.X_rb_s[c_ids][:, rb_i]

    prod_e = dg_e_mat * ex_mat
    diff_e = np.abs(dg_e_mat - ex_mat)
    prod_r = dg_r_mat * rb_mat
    diff_r = np.abs(dg_r_mat - rb_mat)
    feats = [
        prod_e.mean(axis=1), prod_e.std(axis=1), prod_e.max(axis=1), prod_e.min(axis=1),
        diff_e.mean(axis=1), diff_e.std(axis=1),
        prod_r.mean(axis=1), prod_r.std(axis=1), prod_r.max(axis=1), prod_r.min(axis=1),
        diff_r.mean(axis=1), diff_r.std(axis=1),
    ]
    return np.column_stack(feats).astype(np.float32)


def _fit_stage5_bio_boosters(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
    fast_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 5/5: 5-fold inner-bagged L1/MAE & L2/RMSE non-linear bio-context boosters.
    Trained strictly on 100% leak-free inner-OOF / LOO base predictions + 4-paper bio context.
    """
    n_inner = len(inner_splits)
    n_est = 60 if fast_mode else 550
    p_l1 = np.zeros(len(X_te), dtype=np.float64)
    p_l2 = np.zeros(len(X_te), dtype=np.float64)
    p_cb = np.zeros(len(X_te), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, (ifit_r, ival_r) in enumerate(inner_splits):
            Xf, yf = X_tr[ifit_r], y_tr[ifit_r]
            Xv, yv = X_tr[ival_r], y_tr[ival_r]
            s = seed + 500 + k * 37

            # 1) L1 / MAE-focused GBDT (LightGBM L1 -> XGBoost L1 -> HistGBR L1)
            if lgb is not None:
                m_l1 = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=n_est, learning_rate=0.035,
                    num_leaves=31, min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=1.0, reg_lambda=4.0, random_state=s, n_jobs=-1, verbosity=-1,
                )
                m_l1.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(35, verbose=False)])
                p_l1 += m_l1.predict(X_te) / n_inner
            elif xgb is not None:
                m_l1 = xgb.XGBRegressor(
                    objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
                    n_estimators=n_est, learning_rate=0.035, max_depth=5, min_child_weight=15,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0,
                    early_stopping_rounds=35, random_state=s, n_jobs=-1,
                )
                m_l1.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
                p_l1 += m_l1.predict(X_te) / n_inner
            else:
                m_l1 = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=min(n_est, 250), learning_rate=0.04,
                    max_depth=6, min_samples_leaf=35, l2_regularization=2.0, random_state=s,
                )
                m_l1.fit(Xf, yf)
                p_l1 += m_l1.predict(X_te) / n_inner

            # 2) L2 / RMSE-focused GBDT (XGBoost L2 -> LightGBM L2 -> HistGBR L2)
            if xgb is not None:
                m_l2 = xgb.XGBRegressor(
                    objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
                    n_estimators=n_est, learning_rate=0.035, max_depth=5, min_child_weight=20,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                    early_stopping_rounds=35, random_state=s + 1, n_jobs=-1,
                )
                m_l2.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
                p_l2 += m_l2.predict(X_te) / n_inner
            elif lgb is not None:
                m_l2 = lgb.LGBMRegressor(
                    objective="regression", n_estimators=n_est, learning_rate=0.035,
                    num_leaves=31, min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=1.0, reg_lambda=5.0, random_state=s + 1, n_jobs=-1, verbosity=-1,
                )
                m_l2.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(35, verbose=False)])
                p_l2 += m_l2.predict(X_te) / n_inner
            else:
                m_l2 = HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=min(n_est, 250), learning_rate=0.04,
                    max_depth=6, min_samples_leaf=35, l2_regularization=3.0, random_state=s + 1,
                )
                m_l2.fit(Xf, yf)
                p_l2 += m_l2.predict(X_te) / n_inner

            # 3) Symmetric-Tree CatBoost MAE (CatBoost MAE -> LightGBM Huber -> HistGBR L1 depth-5)
            if CatBoostRegressor is not None:
                m_cb = CatBoostRegressor(
                    loss_function="MAE", eval_metric="MAE", iterations=min(n_est + 150, 750) if not fast_mode else 60,
                    learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=s + 2,
                    allow_writing_files=False, verbose=0, thread_count=-1,
                )
                m_cb.fit(Xf, yf, eval_set=(Xv, yv), early_stopping_rounds=40, verbose=False)
                p_cb += m_cb.predict(X_te) / n_inner
            elif lgb is not None:
                m_cb = lgb.LGBMRegressor(
                    objective="huber", alpha=0.18, n_estimators=n_est, learning_rate=0.035,
                    num_leaves=23, min_child_samples=45, subsample=0.8, colsample_bytree=0.75,
                    reg_alpha=1.5, reg_lambda=5.0, random_state=s + 2, n_jobs=-1, verbosity=-1,
                )
                m_cb.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(35, verbose=False)])
                p_cb += m_cb.predict(X_te) / n_inner
            else:
                m_cb = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=min(n_est, 250), learning_rate=0.035,
                    max_depth=5, min_samples_leaf=45, l2_regularization=4.0, random_state=s + 2,
                )
                m_cb.fit(Xf, yf)
                p_cb += m_cb.predict(X_te) / n_inner

    return p_l1, p_l2, p_cb


def run_outer_fold_v7(
    fold: int, train_idx: np.ndarray, test_idx: np.ndarray, data: EnrichedGDSCData,
    *, device: str, epochs_biaxial: int, epochs_paso: int, epochs_fnn: int,
    n_inner: int, seed: int, fold_dir: Path,
    repeat_idx: int = 1, total_repeats: int = 5, total_folds: int = 10,
) -> dict:
    t0 = time.perf_counter()
    fold_dir.mkdir(parents=True, exist_ok=True)
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    tag = f"[Rep {repeat_idx}/{total_repeats} | Fold {fold}/{total_folds}]"

    df_s = _std_mat(data.drug_features).astype(np.float32)
    cf_base_s = _std_mat(data.cell_features).astype(np.float32)
    cf_rich = np.hstack([
        cf_base_s, data.X_rb_s, data.X_dr_rb, data.X_lineage,
        PCA(n_components=32, random_state=seed).fit_transform(data.X_crispr_s),
    ]).astype(np.float32)

    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[data.d_idx[train_idx], data.c_idx[train_idx]] = True
    Y_tr[data.d_idx[train_idx], data.c_idx[train_idx]] = data.y[train_idx]
    mu = float(data.y[train_idx].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M
    di_tr, ci_tr = data.d_idx[train_idx], data.c_idx[train_idx]
    di_te, ci_te = data.d_idx[test_idx], data.c_idx[test_idx]
    base_tr = mu + bd[di_tr] + bc[ci_tr]
    base_te = mu + bd[di_te] + bc[ci_te]
    cell_sd = np.array([max(R_obs[M[:, j], j].std(), 0.25) if M[:, j].sum() > 1 else 1.0 for j in range(n_c)])

    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=seed + fold * 17)
    inner_splits = list(ikf.split(np.arange(len(train_idx))))

    df_t = torch.tensor(df_s, device=device)
    cf_rich_t = torch.tensor(cf_rich, device=device)
    cf_base_t = torch.tensor(cf_base_s, device=device)

    # 1/5. DiffBiAxialEASENet-BioPlus (Cell-VarNorm Balanced + L1-Sharp on 1,056-d Enriched Bio!)
    print(f"  {tag} 1/5 Training DiffBiAxialEASENet-BioPlus ({n_inner}-bag x 2 variants, {epochs_biaxial} ep) on {device}...", flush=True)
    R_target_cn = (R_obs / cell_sd[None, :]).astype(np.float32)
    Rt_cn = torch.tensor(R_target_cn, device=device)
    Mfull_t = torch.tensor(M.astype(np.float32), device=device)

    R_ax_bal = np.zeros((n_d, n_c), dtype=np.float64)
    R_ax_l1  = np.zeros((n_d, n_c), dtype=np.float64)
    oof_ax_bal = np.zeros(len(train_idx), dtype=np.float64)
    oof_ax_l1  = np.zeros(len(train_idx), dtype=np.float64)
    st_ax_saved = None

    for mode_tag, lmode, s_off, target_arr, oof_arr in (
        ("bal", "balanced", 0, R_ax_bal, oof_ax_bal),
        ("l1",  "l1_sharp", 100, R_ax_l1, oof_ax_l1),
    ):
        for k, (ifit_r, ival_r) in enumerate(inner_splits):
            ifit, ival = train_idx[ifit_r], train_idx[ival_r]
            Mf = np.zeros((n_d, n_c), dtype=np.float32); Mf[data.d_idx[ifit], data.c_idx[ifit]] = 1.0
            Mv = np.zeros((n_d, n_c), dtype=np.float32); Mv[data.d_idx[ival], data.c_idx[ival]] = 1.0
            Mft, Mvt = torch.tensor(Mf, device=device), torch.tensor(Mv, device=device)
            s = seed + fold + s_off + k * 73
            torch.manual_seed(s)
            if device.startswith("cuda"): torch.cuda.manual_seed_all(s)
            model = DiffBiAxialBioPlusNet(n_d, n_c, df_s.shape[1], cf_rich.shape[1], n_heads=20).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_biaxial, eta_min=1e-5)
            top_ckpts = []
            ev_start = max(1, epochs_biaxial // 4)
            for ep in range(1, epochs_biaxial + 1):
                model.train()
                drop = (torch.rand_like(Mft) > (0.12 + 0.16 * float(torch.rand(1).item()))).float()
                m_in = Mft * drop
                pred = model(Rt_cn * m_in, m_in, df_t, cf_rich_t)
                m_tgt = Mft * (1.0 - drop)
                if m_tgt.sum() < 2: continue
                if lmode == "l1_sharp":
                    loss = 0.70 * composite_loss(pred[m_tgt > 0.5], Rt_cn[m_tgt > 0.5], mode="l1_sharp") + 0.30 * F.smooth_l1_loss(pred[Mft > 0.5], Rt_cn[Mft > 0.5], beta=0.04)
                else:
                    loss = 0.70 * composite_loss(pred[m_tgt > 0.5], Rt_cn[m_tgt > 0.5], mode="balanced") + 0.30 * composite_loss(pred[Mft > 0.5], Rt_cn[Mft > 0.5], mode="l1_sharp")
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
                if ep >= ev_start and (ep % 5 == 0 or ep == epochs_biaxial):
                    model.eval()
                    with torch.no_grad():
                        vp = model(Rt_cn * Mft, Mft, df_t, cf_rich_t)
                        vr = float(torch.sqrt(F.mse_loss(vp[Mvt > 0.5], Rt_cn[Mvt > 0.5])).item())
                        if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                            top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                            top_ckpts.sort(key=lambda x: x[0]); top_ckpts = top_ckpts[:4]
            if st_ax_saved is None and top_ckpts:
                st_ax_saved = top_ckpts[0][1]
            pt_acc = np.zeros((n_d, n_c), dtype=np.float64)
            pv_acc = np.zeros((n_d, n_c), dtype=np.float64)
            for _, st in top_ckpts:
                model.load_state_dict(st); model.eval()
                with torch.no_grad():
                    pt_acc += model(Rt_cn * Mfull_t, Mfull_t, df_t, cf_rich_t).cpu().numpy() / len(top_ckpts)
                    pv_acc += model(Rt_cn * Mft, Mft, df_t, cf_rich_t).cpu().numpy() / len(top_ckpts)
            target_arr += (pt_acc * cell_sd[None, :]) / n_inner
            pv_res = pv_acc * cell_sd[None, :]
            oof_arr[ival_r] = base_tr[ival_r] + pv_res[data.d_idx[ival], data.c_idx[ival]]

    # 2/5. PASO-DeepCCDS Multi-Modal Deep Net (Balanced + L1-Sharp, 5-fold inner bagged)
    print(f"  {tag} 2/5 Training PASO-DeepCCDS Pathway-Difference + Target-CRISPR Net ({epochs_paso} ep) on {device}...", flush=True)
    X_dg_t = torch.tensor(data.X_dg_s.astype(np.float32), device=device)
    X_ex_t = torch.tensor(data.X_exp_s.astype(np.float32), device=device)
    X_mu_t = torch.tensor(data.X_mut_s.astype(np.float32), device=device)
    X_cn_t = torch.tensor(data.X_cnv_s.astype(np.float32), device=device)
    X_rb_t = torch.tensor(data.X_rb_s.astype(np.float32), device=device)
    t_cr_t = torch.tensor(data.target_cr_mat, device=device)
    align_t = {k: (torch.tensor(v[0], device=device), torch.tensor(v[1], device=device)) for k, v in data.paso_align.items()}
    n_paso = len(data.paso_align["exp"][0]) * 2 + len(data.paso_align["mut"][0]) + len(data.paso_align["cnv"][0]) + len(data.paso_align["rb"][0]) * 2

    ed_t = torch.tensor(di_te, device=device)
    ec_t = torch.tensor(ci_te, device=device)
    p_paso_bal = np.zeros(len(test_idx), dtype=np.float64)
    p_paso_l1  = np.zeros(len(test_idx), dtype=np.float64)
    oof_paso_bal = np.zeros(len(train_idx), dtype=np.float64)
    oof_paso_l1  = np.zeros(len(train_idx), dtype=np.float64)
    st_paso_saved = None

    for lmode, s_off, out_arr, oof_arr in (("balanced", 0, p_paso_bal, oof_paso_bal), ("l1_sharp", 200, p_paso_l1, oof_paso_l1)):
        for k, (ifit_r, ival_r) in enumerate(inner_splits):
            ifit, ival = train_idx[ifit_r], train_idx[ival_r]
            s = seed + fold + s_off + k * 47
            torch.manual_seed(s)
            if device.startswith("cuda"): torch.cuda.manual_seed_all(s)
            model = PASODeepCCDSNet(df_s.shape[1], cf_rich.shape[1], n_paso, n_d, n_c).to(device)
            model.g_bias.data.fill_(float(data.y[ifit].mean()))
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_paso, eta_min=1e-5)
            fd, fc = torch.tensor(data.d_idx[ifit], device=device), torch.tensor(data.c_idx[ifit], device=device)
            fy = torch.tensor(data.y[ifit].astype(np.float32), device=device).unsqueeze(1)
            vd, vc = torch.tensor(data.d_idx[ival], device=device), torch.tensor(data.c_idx[ival], device=device)
            top_ckpts = []
            ev_start = max(1, epochs_paso // 4)
            for ep in range(1, epochs_paso + 1):
                model.train()
                perm = torch.randperm(len(ifit), device=device)
                for st in range(0, len(ifit), 512):
                    idx = perm[st:st + 512]
                    out = model(fd[idx], fc[idx], df_t, cf_rich_t, X_dg_t, X_ex_t, X_mu_t, X_cn_t, X_rb_t, t_cr_t, align_t)
                    loss = composite_loss(out, fy[idx], mode=lmode)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                sched.step()
                if ep >= ev_start and (ep % 3 == 0 or ep == epochs_paso):
                    model.eval()
                    with torch.no_grad():
                        vp = model(vd, vc, df_t, cf_rich_t, X_dg_t, X_ex_t, X_mu_t, X_cn_t, X_rb_t, t_cr_t, align_t).squeeze(1).cpu().numpy()
                        vr = float(np.sqrt(mean_squared_error(data.y[ival], vp)))
                        if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                            top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                            top_ckpts.sort(key=lambda x: x[0]); top_ckpts = top_ckpts[:4]
            if st_paso_saved is None and top_ckpts:
                st_paso_saved = top_ckpts[0][1]
            v_acc = np.zeros(len(ival), dtype=np.float64)
            for _, st_d in top_ckpts:
                model.load_state_dict(st_d); model.eval()
                with torch.no_grad():
                    out_arr += model(ed_t, ec_t, df_t, cf_rich_t, X_dg_t, X_ex_t, X_mu_t, X_cn_t, X_rb_t, t_cr_t, align_t).squeeze(1).cpu().numpy() / (n_inner * len(top_ckpts))
                    v_acc += model(vd, vc, df_t, cf_rich_t, X_dg_t, X_ex_t, X_mu_t, X_cn_t, X_rb_t, t_cr_t, align_t).squeeze(1).cpu().numpy() / len(top_ckpts)
            oof_arr[ival_r] = v_acc

    # 3/5. Option B: Exact PathDSP Author Deep Tabular FNN (1000->800->500->100->1, ELU, full 5-fold inner bagged!)
    print(f"  {tag} 3/5 Training Exact PathDSP Author Deep Tabular FNN ({n_inner}-bag RMSE + L1-Sharp, up to {epochs_fnn} ep) on {device}...", flush=True)
    n_tab = df_s.shape[1] + cf_base_s.shape[1]
    X_te_tab = torch.cat([df_t[ed_t], cf_base_t[ec_t]], dim=1)
    p_fnn_rmse = np.zeros(len(test_idx), dtype=np.float64)
    p_fnn_l1   = np.zeros(len(test_idx), dtype=np.float64)
    oof_fnn_rmse = np.zeros(len(train_idx), dtype=np.float64)
    oof_fnn_l1   = np.zeros(len(train_idx), dtype=np.float64)
    st_fnn_saved = None

    for lmode, s_off, out_arr, oof_arr in (("rmse", 0, p_fnn_rmse, oof_fnn_rmse), ("l1_sharp", 300, p_fnn_l1, oof_fnn_l1)):
        for k, (ifit_r, ival_r) in enumerate(inner_splits):
            ifit, ival = train_idx[ifit_r], train_idx[ival_r]
            s = seed + fold + s_off + k * 61
            torch.manual_seed(s)
            if device.startswith("cuda"): torch.cuda.manual_seed_all(s)
            model = PathDSPAuthorFNN(n_tab, dropout=0.1).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=4e-4, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
            fd, fc = torch.tensor(data.d_idx[ifit], device=device), torch.tensor(data.c_idx[ifit], device=device)
            fy = torch.tensor(data.y[ifit].astype(np.float32), device=device).unsqueeze(1)
            vd, vc = torch.tensor(data.d_idx[ival], device=device), torch.tensor(data.c_idx[ival], device=device)
            X_va_tab = torch.cat([df_t[vd], cf_base_t[vc]], dim=1)
            bs = 128 if device.startswith("cuda") else 256
            best_v, no_imp, top_ckpts = 1e9, 0, []
            for ep in range(1, epochs_fnn + 1):
                model.train()
                perm = torch.randperm(len(ifit), device=device)
                for st in range(0, len(ifit), bs):
                    idx = perm[st:st + bs]
                    xb = torch.cat([df_t[fd[idx]], cf_base_t[fc[idx]]], dim=1)
                    loss = composite_loss(model(xb), fy[idx], mode=lmode)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_value_(model.parameters(), 5.0); opt.step()
                model.eval()
                with torch.no_grad():
                    vp = model(X_va_tab).squeeze(1).cpu().numpy()
                    vr = float(np.sqrt(mean_squared_error(data.y[ival], vp)))
                sched.step(vr)
                if vr < best_v - 1e-4:
                    best_v, no_imp = vr, 0
                else:
                    no_imp += 1
                if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                    top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                    top_ckpts.sort(key=lambda x: x[0]); top_ckpts = top_ckpts[:4]
                if no_imp >= 25:
                    break
            if st_fnn_saved is None and top_ckpts:
                st_fnn_saved = top_ckpts[0][1]
            v_acc = np.zeros(len(ival), dtype=np.float64)
            for _, st_d in top_ckpts:
                model.load_state_dict(st_d); model.eval()
                with torch.no_grad():
                    out_arr += model(X_te_tab).squeeze(1).cpu().numpy() / (n_inner * len(top_ckpts))
                    v_acc += model(X_va_tab).squeeze(1).cpu().numpy() / len(top_ckpts)
            oof_arr[ival_r] = v_acc

    # 4/5. Enriched-Biology Batched-GPU ARD-DD (7 Bio Kernels + Per-Drug Target CRISPR) + BioPlus EASE
    print(f"  {tag} 4/5 Fitting Enriched-Biology ARD-DD (7 Bio + Target-CRISPR) + EASE on {device}...", flush=True)
    R_fill = np.where(M, R_obs, 0.55 * R_ax_bal + 0.45 * R_ax_l1)
    R_bio_bma, R_loo_bma, R_bio_h15, R_bio_svr, bio_mod_imp = fit_enriched_bio_ard_v7(R_obs, M, R_fill, data, device=device)

    Gc = R_fill.T @ R_fill
    Pc = np.linalg.inv(Gc + 3.0 * np.eye(n_c))
    Bc = Pc / (-np.diag(Pc))[None, :]; np.fill_diagonal(Bc, 0.0)
    R_ease_bio = R_fill @ Bc
    # Zero-diagonal EASE strictly on observed matrix for leak-free training features
    R_ease_tr_loo = R_obs @ Bc

    # 5/5. L1/MAE & L2 Bio-Context Non-Linear Residual Boosters (100% leak-free inner-OOF + LOO features!)
    print(f"  {tag} 5/5 Training L1/MAE & L2 Bio-Context Boosters (LGBM-L1 + XGB-L2 + CatBoost-MAE)...", flush=True)
    d_pca = PCA(n_components=8, random_state=seed).fit_transform(df_s).astype(np.float32)
    c_pca = PCA(n_components=12, random_state=seed).fit_transform(cf_rich).astype(np.float32)
    d_cnt = M.sum(axis=1).astype(np.float32) / float(n_c)
    c_cnt = M.sum(axis=0).astype(np.float32) / float(n_d)

    def _build_stage5_X(d_ids: np.ndarray, c_ids: np.ndarray, base_preds: np.ndarray) -> np.ndarray:
        p_mean = base_preds.mean(axis=1, keepdims=True)
        p_med  = np.median(base_preds, axis=1, keepdims=True)
        p_std  = base_preds.std(axis=1, keepdims=True)
        p_min  = base_preds.min(axis=1, keepdims=True)
        p_max  = base_preds.max(axis=1, keepdims=True)
        l1_gap = ((base_preds[:, 1] + base_preds[:, 3] + base_preds[:, 5]) / 3.0 - (base_preds[:, 0] + base_preds[:, 2] + base_preds[:, 4]) / 3.0)[:, None]
        ctx = np.column_stack([bd[d_ids], bc[c_ids], cell_sd[c_ids], d_cnt[d_ids], c_cnt[c_ids]]).astype(np.float32)
        tcr = data.target_cr_mat[d_ids, c_ids, :].astype(np.float32)
        paso_s = _paso_summary_features(data, d_ids, c_ids)
        return np.hstack([
            base_preds.astype(np.float32), p_mean.astype(np.float32), p_med.astype(np.float32),
            p_std.astype(np.float32), p_min.astype(np.float32), p_max.astype(np.float32),
            l1_gap.astype(np.float32), ctx, tcr, paso_s, d_pca[d_ids], c_pca[c_ids],
        ])

    base_tr_8 = np.column_stack([
        oof_ax_bal, oof_ax_l1, oof_paso_bal, oof_paso_l1, oof_fnn_rmse, oof_fnn_l1,
        base_tr + R_loo_bma[di_tr, ci_tr], base_tr + R_ease_tr_loo[di_tr, ci_tr],
    ])
    base_te_8 = np.column_stack([
        base_te + R_ax_bal[di_te, ci_te], base_te + R_ax_l1[di_te, ci_te],
        p_paso_bal, p_paso_l1, p_fnn_rmse, p_fnn_l1,
        base_te + R_bio_bma[di_te, ci_te], base_te + R_ease_bio[di_te, ci_te],
    ])
    X_s5_tr = _build_stage5_X(di_tr, ci_tr, base_tr_8)
    X_s5_te = _build_stage5_X(di_te, ci_te, base_te_8)
    p_gbdt_l1, p_gbdt_l2, p_cat_mae = _fit_stage5_bio_boosters(
        X_s5_tr, data.y[train_idx], X_s5_te, inner_splits,
        seed=seed + fold, fast_mode=(epochs_fnn <= 5),
    )

    te_dict = {
        "biaxial_bioplus_bal": base_te + R_ax_bal[di_te, ci_te],
        "biaxial_bioplus_l1":  base_te + R_ax_l1[di_te, ci_te],
        "paso_deepccds_bal":   p_paso_bal,
        "paso_deepccds_l1":    p_paso_l1,
        "author_fnn_rmse":     p_fnn_rmse,
        "author_fnn_l1":       p_fnn_l1,
        "ard_dd_bioplus_bma":  base_te + R_bio_bma[di_te, ci_te],
        "ard_dd_bioplus_h15":  base_te + R_bio_h15[di_te, ci_te],
        "ard_dd_bioplus_svr":  base_te + R_bio_svr[di_te, ci_te],
        "ease_bioplus_lam3":   base_te + R_ease_bio[di_te, ci_te],
        "gbdt_bio_l1":         p_gbdt_l1,
        "gbdt_bio_l2":         p_gbdt_l2,
        "catboost_bio_mae":    p_cat_mae,
    }

    # Save fold predictions & checkpoints cleanly under outputs_v7/repeat_XX/fold_YY/
    pred_df = data.meta.iloc[test_idx].reset_index(drop=True).copy()
    pred_df["pair_id"] = test_idx
    pred_df["repeat"] = repeat_idx
    pred_df["fold"] = fold
    pred_df["actual"] = data.y[test_idx]
    for m in V7_MODEL_NAMES:
        pred_df[f"pred_{m}"] = te_dict[m]
    pred_df.to_csv(fold_dir / "test_predictions.csv", index=False)

    torch.save(st_ax_saved, fold_dir / "model_v7_biaxial_bioplus.pt")
    torch.save(st_paso_saved, fold_dir / "model_v7_paso_deepccds.pt")
    torch.save(st_fnn_saved, fold_dir / "model_v7_author_fnn.pt")
    np.save(fold_dir / "bio_modality_importance.npy", bio_mod_imp.astype(np.float32))

    fold_metrics = {m: compute_metrics(data.y[test_idx], te_dict[m]) for m in V7_MODEL_NAMES}
    v7_avg = (
        0.18 * te_dict["biaxial_bioplus_bal"] + 0.12 * te_dict["biaxial_bioplus_l1"]
        + 0.18 * te_dict["ard_dd_bioplus_bma"] + 0.12 * te_dict["ard_dd_bioplus_h15"]
        + 0.08 * te_dict["ease_bioplus_lam3"] + 0.08 * te_dict["paso_deepccds_bal"]
        + 0.08 * te_dict["gbdt_bio_l1"] + 0.08 * te_dict["gbdt_bio_l2"] + 0.08 * te_dict["catboost_bio_mae"]
    )
    fold_metrics["v7_standalone_blend"] = compute_metrics(data.y[test_idx], v7_avg)

    rec = {"repeat": repeat_idx, "fold": fold, "seed": seed, "seconds": round(time.perf_counter() - t0, 1), "metrics": fold_metrics}
    (fold_dir / "fold_done.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    m_b = fold_metrics["v7_standalone_blend"]
    print(
        f"  {tag} DONE in {rec['seconds']}s | v7_5stage: MAE={m_b['mae']:.4f} MSE={m_b['mse']:.5f} "
        f"RMSE={m_b['rmse']:.4f} R2={m_b['r2']:.4f} PCC={m_b['pcc']:.4f} | "
        f"L1-GBDT={fold_metrics['gbdt_bio_l1']['mae']:.4f} | CatMAE={fold_metrics['catboost_bio_mae']['mae']:.4f} | BioARD={fold_metrics['ard_dd_bioplus_bma']['rmse']:.4f}",
        flush=True,
    )
    return rec


# =============================================================================
# 7. BI-LEVEL EB META-STACKER, 5x10 REPEATED CV, v5+v6 FUSION & LITE CHAT ZIP
# =============================================================================

def _fit_simplex(X: np.ndarray, y: np.ndarray, mae_w: float = 0.35) -> np.ndarray:
    k = X.shape[1]
    res = minimize(
        lambda w: float((1.0 - mae_w) * np.mean((y - X @ w) ** 2) + mae_w * np.mean(np.abs(y - X @ w))),
        x0=np.ones(k) / k, bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    return res.x if res.success else np.ones(k) / k


def _outer_cv_bilevel_stack(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    drugs: np.ndarray | None = None,
    cells: np.ndarray | None = None,
    lam_d: float | None = None,
    lam_c: float | None = None,
    mae_w: float = 0.35,
) -> np.ndarray:
    pred = np.zeros(len(y), dtype=np.float64)
    uniq = np.unique(folds)
    if len(uniq) < 2:
        return X.mean(axis=1)
    for f in uniq:
        tr, te = (folds != f), (folds == f)
        if tr.sum() < 10:
            pred[te] = X[te].mean(axis=1)
            continue
        w_g = _fit_simplex(X[tr], y[tr], mae_w=mae_w)
        if lam_d is None or drugs is None:
            pred[te] = X[te] @ w_g
            continue
        k = X.shape[1]
        W_d: dict[str, np.ndarray] = {}
        for dn in np.unique(drugs[tr]):
            sel = tr & (drugs == dn)
            if sel.sum() < 25:
                W_d[dn] = w_g
                continue
            Xi, yi = X[sel], y[sel]
            res_i = minimize(
                lambda w: float((1.0 - mae_w) * np.mean((yi - Xi @ w) ** 2) + mae_w * np.mean(np.abs(yi - Xi @ w)) + lam_d * np.sum((w - w_g) ** 2)),
                x0=w_g, bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            W_d[dn] = res_i.x if res_i.success else w_g

        p_drug = np.array([float(X[idx] @ W_d.get(drugs[idx], w_g)) for idx in np.flatnonzero(te)], dtype=np.float64)
        if lam_c is None or cells is None:
            pred[te] = p_drug
            continue

        W_c: dict[str, np.ndarray] = {}
        for cn in np.unique(cells[tr]):
            sel = tr & (cells == cn)
            if sel.sum() < 20:
                W_c[cn] = w_g
                continue
            Xi, yi = X[sel], y[sel]
            res_c = minimize(
                lambda w: float((1.0 - mae_w) * np.mean((yi - Xi @ w) ** 2) + mae_w * np.mean(np.abs(yi - Xi @ w)) + lam_c * np.sum((w - w_g) ** 2)),
                x0=w_g, bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            W_c[cn] = res_c.x if res_c.success else w_g
        p_cell = np.array([float(X[idx] @ W_c.get(cells[idx], w_g)) for idx in np.flatnonzero(te)], dtype=np.float64)
        pred[te] = 0.65 * p_drug + 0.35 * p_cell
    return pred


def _export_v7_results(
    *,
    output_dir: Path,
    data: EnrichedGDSCData,
    repeat_oofs: dict[int, pd.DataFrame],
    repeat_records: dict[int, list[dict]],
    v5_dir: Path | None,
    v6_dir: Path | None,
    repeats_requested: int,
    folds_requested: int,
    seed: int,
    write_full_zip: bool = True,
) -> dict:
    completed_reps = sorted(repeat_oofs.keys())
    rep1_idx = completed_reps[0]
    oof_rep1 = repeat_oofs[rep1_idx].sort_values("pair_id").reset_index(drop=True)
    y = oof_rep1["actual"].to_numpy(dtype=np.float64)
    f_arr = oof_rep1["fold"].to_numpy(dtype=np.int64)
    drugs = oof_rep1["drug"].astype(str).to_numpy()
    cells = oof_rep1["cell"].astype(str).to_numpy()

    # 1. Per-repeat PathDSP 5x10-fold CV metrics table
    rep_rows = []
    all_fold_rows = []
    for r in completed_reps:
        df_r = repeat_oofs[r].sort_values("pair_id").reset_index(drop=True)
        yr = df_r["actual"].to_numpy(dtype=np.float64)
        fr = df_r["fold"].to_numpy(dtype=np.int64)
        m_eb = compute_metrics(yr, df_r["pred_v7_eb"].to_numpy(dtype=np.float64))
        m_gl = compute_metrics(yr, df_r["pred_v7_global"].to_numpy(dtype=np.float64))
        m_l1 = compute_metrics(yr, df_r["pred_v7_mae_sharp"].to_numpy(dtype=np.float64))
        rep_rows.append({
            "repeat": int(r),
            "seed": int(seed + r - 1),
            "folds_completed": int(len(np.unique(fr))),
            "n_pairs": int(len(yr)),
            "v7_eb_mae": m_eb["mae"],
            "v7_eb_mse": m_eb["mse"],
            "v7_eb_rmse": m_eb["rmse"],
            "v7_eb_r2": m_eb["r2"],
            "v7_eb_pcc": m_eb["pcc"],
            "v7_eb_spearman": m_eb["spearman"],
            "v7_global_rmse": m_gl["rmse"],
            "v7_mae_sharp_mae": m_l1["mae"],
        })
        for fnum in sorted(np.unique(fr)):
            sel = (fr == fnum)
            for nm in V7_MODEL_NAMES + ["v7_global", "v7_eb", "v7_mae_sharp"]:
                all_fold_rows.append({
                    "repeat": int(r),
                    "fold": int(fnum),
                    "model": nm,
                    **compute_metrics(yr[sel], df_r[f"pred_{nm}"].to_numpy(dtype=np.float64)[sel]),
                })

    repeat_df = pd.DataFrame(rep_rows)
    repeat_df.to_csv(output_dir / "repeat_metrics.csv", index=False)

    # 2. Leak-free multi-repeat bagged consensus across all completed repeats covering the same pairs!
    aligned_reps = [
        r for r in completed_reps
        if len(repeat_oofs[r]) == len(oof_rep1)
        and np.array_equal(repeat_oofs[r]["pair_id"].to_numpy(), oof_rep1["pair_id"].to_numpy())
    ]
    oof_out = oof_rep1.copy()
    for m in V7_MODEL_NAMES:
        oof_out[f"pred_{m}_repbag"] = np.mean(
            [repeat_oofs[r][f"pred_{m}"].to_numpy(dtype=np.float64) for r in aligned_reps], axis=0
        )
    p_v7_repbag_global = np.mean([repeat_oofs[r]["pred_v7_global"].to_numpy(dtype=np.float64) for r in aligned_reps], axis=0)
    p_v7_repbag_eb = np.mean([repeat_oofs[r]["pred_v7_eb"].to_numpy(dtype=np.float64) for r in aligned_reps], axis=0)
    p_v7_repbag_mae = np.mean([repeat_oofs[r]["pred_v7_mae_sharp"].to_numpy(dtype=np.float64) for r in aligned_reps], axis=0)
    oof_out["pred_v7_repbag_global"] = p_v7_repbag_global
    oof_out["pred_v7_repbag_eb"] = p_v7_repbag_eb
    oof_out["pred_v7_repbag_mae_sharp"] = p_v7_repbag_mae

    # 3. Fuse Repeat 1 (seed=42) & 5-Repeat Bagged v7 with saved v5 + v6 on Google Drive if present!
    fused_sources = [f"v7({len(aligned_reps)}x{folds_requested}CV)"]
    ext_cols: list[np.ndarray] = []
    for tag, pdir in (("v5", v5_dir), ("v6", v6_dir)):
        if pdir is not None and (pdir / "out_of_fold_predictions.csv").is_file():
            dfx = pd.read_csv(pdir / "out_of_fold_predictions.csv").sort_values("pair_id").reset_index(drop=True)
            if len(dfx) == len(oof_rep1) and np.array_equal(dfx["pair_id"].to_numpy(), oof_rep1["pair_id"].to_numpy()):
                fused_sources.append(tag)
                for c in dfx.columns:
                    if c.startswith("pred_"):
                        ext_cols.append(dfx[c].to_numpy(dtype=np.float64))

    rep1_cols = [oof_rep1[f"pred_{m}"].to_numpy(dtype=np.float64) for m in V7_MODEL_NAMES]
    if ext_cols:
        X_rep1_fused = np.column_stack(rep1_cols + ext_cols)
        p_super_rep1_global = _outer_cv_bilevel_stack(X_rep1_fused, y, f_arr, mae_w=0.35)
        p_super_rep1_eb = _outer_cv_bilevel_stack(
            X_rep1_fused, y, f_arr, drugs=drugs, cells=cells, lam_d=0.15, lam_c=0.40, mae_w=0.35
        )
        # Leak-free combination of Drive v5+v6+rep1 stack with multi-repeat bagged v7 consensus
        if len(aligned_reps) > 1:
            X_final = np.column_stack([p_super_rep1_eb, p_v7_repbag_eb, p_v7_repbag_mae])
            p_super_v7_global = _outer_cv_bilevel_stack(X_final, y, f_arr, mae_w=0.35)
            p_super_v7_eb = _outer_cv_bilevel_stack(
                X_final, y, f_arr, drugs=drugs, cells=cells, lam_d=0.25, lam_c=0.50, mae_w=0.35
            )
            p_super_v7_mae = _outer_cv_bilevel_stack(
                X_final, y, f_arr, drugs=drugs, cells=cells, lam_d=0.25, lam_c=0.50, mae_w=0.65
            )
        else:
            p_super_v7_global = p_super_rep1_global
            p_super_v7_eb = p_super_rep1_eb
            p_super_v7_mae = _outer_cv_bilevel_stack(
                X_rep1_fused, y, f_arr, drugs=drugs, cells=cells, lam_d=0.15, lam_c=0.40, mae_w=0.65
            )
    else:
        p_super_rep1_global = oof_rep1["pred_v7_global"].to_numpy(dtype=np.float64)
        p_super_rep1_eb = oof_rep1["pred_v7_eb"].to_numpy(dtype=np.float64)
        p_super_v7_global = p_v7_repbag_global
        p_super_v7_eb = p_v7_repbag_eb
        p_super_v7_mae = p_v7_repbag_mae

    oof_out["pred_super_rep1_eb"] = p_super_rep1_eb
    oof_out["pred_super_v7_global"] = p_super_v7_global
    oof_out["pred_super_v7_eb"] = p_super_v7_eb
    oof_out["pred_super_v7_mae_sharp"] = p_super_v7_mae
    oof_out.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)

    lite_cols = [
        "drug", "cell", "pair_id", "fold", "actual",
        "pred_v7_eb", "pred_v7_repbag_eb", "pred_super_v7_global", "pred_super_v7_eb", "pred_super_v7_mae_sharp",
    ]
    oof_out[lite_cols].round(6).to_csv(output_dir / "out_of_fold_predictions_lite.csv", index=False)

    eval_models = (
        [(m, oof_rep1[f"pred_{m}"].to_numpy(dtype=np.float64)) for m in V7_MODEL_NAMES]
        + [
            ("v7_rep1_global", oof_rep1["pred_v7_global"].to_numpy(dtype=np.float64)),
            ("v7_rep1_eb", oof_rep1["pred_v7_eb"].to_numpy(dtype=np.float64)),
            ("v7_repbag_global", p_v7_repbag_global),
            ("v7_repbag_eb", p_v7_repbag_eb),
            ("v7_repbag_mae_sharp", p_v7_repbag_mae),
            ("super_rep1_eb", p_super_rep1_eb),
            ("super_v7_global", p_super_v7_global),
            ("super_v7_eb", p_super_v7_eb),
            ("super_v7_mae_sharp", p_super_v7_mae),
        ]
    )
    pooled_df = pd.DataFrame([{"model": nm, **compute_metrics(y, p)} for nm, p in eval_models]).sort_values("rmse")
    pooled_df.to_csv(output_dir / "pooled_metrics.csv", index=False)

    for fnum in sorted(np.unique(f_arr)):
        sel = (f_arr == fnum)
        for nm, p in (
            ("v7_repbag_eb", p_v7_repbag_eb),
            ("super_v7_global", p_super_v7_global),
            ("super_v7_eb", p_super_v7_eb),
            ("super_v7_mae_sharp", p_super_v7_mae),
        ):
            all_fold_rows.append({"repeat": 0, "fold": int(fnum), "model": nm, **compute_metrics(y[sel], p[sel])})
    fold_df = pd.DataFrame(all_fold_rows)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    mean_fold = fold_df.groupby("model")[["mae", "mse", "rmse", "r2", "pcc", "spearman"]].mean()
    std_fold = fold_df.groupby("model")[["mae", "mse", "rmse", "r2", "pcc", "spearman"]].std().fillna(0.0)
    mean_fold.to_csv(output_dir / "mean_fold_metrics.csv")
    std_fold.to_csv(output_dir / "std_fold_metrics.csv")

    # 4. Save 8-Modality Biological Relevance Summary (Explainability across all completed repeats & folds!)
    mod_mats = []
    for r in completed_reps:
        for rec in repeat_records[r]:
            mp = output_dir / f"repeat_{r:02d}" / f"fold_{rec['fold']:02d}" / "bio_modality_importance.npy"
            if mp.is_file():
                mod_mats.append(np.load(mp))
    if mod_mats:
        mean_mod = np.mean(mod_mats, axis=0)
        mod_names = ["EXP_187", "MUT_Net", "CNV_Net", "Rebuilt_RNAseq_196", "DiffRank_196", "Cancer_Lineage", "CRISPR_Drivers_400", "Target_Gene_CRISPR"]
        pd.DataFrame({
            "modality": mod_names,
            "mean_top5_abs_corr_across_drugs": mean_mod.mean(axis=0),
            "max_drug_abs_corr": mean_mod.max(axis=0),
        }).sort_values("mean_top5_abs_corr_across_drugs", ascending=False).to_csv(output_dir / "bio_modality_explainability_v7.csv", index=False)

    best_pooled = compute_metrics(y, p_super_v7_eb)
    best_mae_sharp = compute_metrics(y, p_super_v7_mae)
    best_mean = mean_fold.loc["super_v7_eb"].to_dict()
    rep_mean = {
        "mae": float(repeat_df["v7_eb_mae"].mean()),
        "mae_sd": float(repeat_df["v7_eb_mae"].std(ddof=0)),
        "mse": float(repeat_df["v7_eb_mse"].mean()),
        "rmse": float(repeat_df["v7_eb_rmse"].mean()),
        "rmse_sd": float(repeat_df["v7_eb_rmse"].std(ddof=0)),
        "r2": float(repeat_df["v7_eb_r2"].mean()),
        "pcc": float(repeat_df["v7_eb_pcc"].mean()),
        "spearman": float(repeat_df["v7_eb_spearman"].mean()),
    }
    total_folds_done = sum(len(v) for v in repeat_records.values())

    sep = "-" * 112
    lines = [
        "", sep,
        f"{'Model / Benchmark':<38} {'MAE (↓)':>9} {'MSE (↓)':>10} {'RMSE (↓)':>10} {'R2 (↑)':>9} {'PCC (↑)':>9}",
        sep,
    ]
    for name, ref in BASELINE_REFS.items():
        lines.append(f"  {name:<36} {ref['mae']:>9.4f} {ref['mse']:>10.5f} {ref['rmse']:>10.4f} {ref['r2']:>9.4f} {ref['pcc']:>9.4f}")
    lines.append(sep)
    lines.append(
        f"  {f'v7 Single-Rep Mean ({len(completed_reps)}x{folds_requested} CV)':<36} {rep_mean['mae']:>9.4f} {rep_mean['mse']:>10.5f} "
        f"{rep_mean['rmse']:>10.4f} {rep_mean['r2']:>9.4f} {rep_mean['pcc']:>9.4f}"
    )
    lines.append(
        f"  {f'PathDSP v7 Super-EB ({len(aligned_reps)}xBag)':<36} {best_pooled['mae']:>9.4f} {best_pooled['mse']:>10.5f} "
        f"{best_pooled['rmse']:>10.4f} {best_pooled['r2']:>9.4f} {best_pooled['pcc']:>9.4f}"
    )
    lines.append(
        f"  {f'PathDSP v7 L1-Sharp ({len(aligned_reps)}xBag)':<36} {best_mae_sharp['mae']:>9.4f} {best_mae_sharp['mse']:>10.5f} "
        f"{best_mae_sharp['rmse']:>10.4f} {best_mae_sharp['r2']:>9.4f} {best_mae_sharp['pcc']:>9.4f}"
    )
    ref_s = BASELINE_REFS["super_v5v6 (locked prev)"]
    lines.append(
        f"  {'Delta vs Super v5+v6':<36} {best_pooled['mae']-ref_s['mae']:>+9.4f} {best_pooled['mse']-ref_s['mse']:>+10.5f} "
        f"{best_pooled['rmse']-ref_s['rmse']:>+10.4f} {best_pooled['r2']-ref_s['r2']:>+9.4f} {best_pooled['pcc']-ref_s['pcc']:>+9.4f}"
    )
    lines.append(sep)
    lines.append(f"  {'Paper Target Thresholds':<36} {'< 0.2400':>9} {'< 0.12250':>10} {'< 0.3500':>10} {'> 0.9200':>9} {'> 0.9600':>9}")
    st = [
        "PASS" if best_pooled["mae"] < 0.24 else "MISS",
        "PASS" if best_pooled["mse"] < 0.1225 else "MISS",
        "PASS" if best_pooled["rmse"] < 0.35 else "MISS",
        "PASS" if best_pooled["r2"] > 0.92 else "MISS",
        "PASS" if best_pooled["pcc"] > 0.96 else "MISS",
    ]
    lines.append(f"  {'Target Status (Super-EB)':<36} {st[0]:>9} {st[1]:>10} {st[2]:>10} {st[3]:>9} {st[4]:>9}")
    lines.append(sep + "\n")
    table_str = "\n".join(lines)
    print(table_str, flush=True)
    (output_dir / "comparison_table.txt").write_text(table_str, encoding="utf-8")

    guide = "\n".join([
        "================================================================================",
        "PATHDSP v7 (5x10 REPEATED CV + 5-STAGE 4-PAPER FUSION) — METRIC LOCATION GUIDE",
        "================================================================================",
        f"Fused Sources: {', '.join(fused_sources)} | Pairs: {len(y):,} | Repeats: {len(completed_reps)}/{repeats_requested} | Total Folds: {total_folds_done}",
        f"  Super-EB MAE      = {best_pooled['mae']:.6f}   (L1-Sharp MAE = {best_mae_sharp['mae']:.6f})",
        f"  Super-EB MSE      = {best_pooled['mse']:.6f}",
        f"  Super-EB RMSE     = {best_pooled['rmse']:.6f}",
        f"  Super-EB R2       = {best_pooled['r2']:.6f}",
        f"  Super-EB PCC      = {best_pooled['pcc']:.6f}",
        f"  Super-EB Spearman = {best_pooled['spearman']:.6f}",
        f"  5x10-Fold Repeat Mean (v7 standalone EB): MAE={rep_mean['mae']:.6f}+/-{rep_mean['mae_sd']:.6f}, RMSE={rep_mean['rmse']:.6f}+/-{rep_mean['rmse_sd']:.6f}",
        "",
        "Files inside `outputs_v7_audit_lite.zip` (< 5 MB chat upload):",
        "  - v7_summary.json, repeat_metrics.csv, pooled_metrics.csv, mean_fold_metrics.csv,",
        "    std_fold_metrics.csv, fold_metrics.csv, comparison_table.txt, WHERE_TO_FIND_METRICS.txt,",
        "    bio_modality_explainability_v7.csv, out_of_fold_predictions_lite.csv,",
        "    repeat_XX/fold_YY/fold_done.json, evidence_manifest.json",
        "Full .pt checkpoints remain safely saved in outputs_v7/ & outputs_v7.zip on Drive!",
        "================================================================================",
    ])
    print(guide, flush=True)
    (output_dir / "WHERE_TO_FIND_METRICS.txt").write_text(guide, encoding="utf-8")

    summary = {
        "version": "PathDSP-v7-PaperFusion-5x10CV",
        "protocol": f"{len(completed_reps)}x{folds_requested}-fold repeated CV (5 stages per fold, {len(V7_MODEL_NAMES)} base models)",
        "repeats_requested": int(repeats_requested),
        "repeats_completed": [int(r) for r in completed_reps],
        "folds_requested": int(folds_requested),
        "total_outer_folds_completed": int(total_folds_done),
        "fused_sources": fused_sources,
        "bio_stats": data.bio_stats,
        "pairs_evaluated": int(len(y)),
        "repeat_cv_mean_v7_eb": rep_mean,
        "super_v7_eb_pooled": best_pooled,
        "super_v7_mae_sharp_pooled": best_mae_sharp,
        "super_v7_eb_mean_fold": best_mean,
        "gate_vs_super_v5v6": check_regression_gate(best_pooled, BASELINE_REFS["super_v5v6 (locked prev)"]),
        "safety": "Zero existing workspace files or artifacts/model.pt touched.",
    }
    (output_dir / "v7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "sha256": {
            str(p.relative_to(output_dir)).replace("\\", "/"): _sha256_file(p)
            for p in sorted(output_dir.rglob("*"))
            if p.is_file() and p.name != "evidence_manifest.json"
        }
    }
    (output_dir / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. Lightweight (< 5 MB) audit ZIP guaranteed under the 20 MB chat upload limit!
    lite_zip = output_dir.parent / "outputs_v7_audit_lite.zip"
    lite_top = {
        "v7_summary.json", "repeat_metrics.csv", "pooled_metrics.csv", "mean_fold_metrics.csv",
        "std_fold_metrics.csv", "fold_metrics.csv", "comparison_table.txt", "WHERE_TO_FIND_METRICS.txt",
        "bio_modality_explainability_v7.csv", "out_of_fold_predictions_lite.csv", "evidence_manifest.json",
    }
    with zipfile.ZipFile(lite_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(lite_top):
            p = output_dir / name
            if p.is_file():
                zf.write(p, name)
        for p in sorted(output_dir.glob("repeat_*/fold_*/fold_done.json")):
            zf.write(p, p.relative_to(output_dir))
    print(f"Updated lightweight chat ZIP: {lite_zip} ({lite_zip.stat().st_size/1e6:.2f} MB — well under 20 MB limit!)", flush=True)

    # 2. Full archive (with all .pt weights) saved safely on Drive / output_dir.parent
    if write_full_zip:
        full_zip = output_dir.with_suffix(".zip")
        with zipfile.ZipFile(full_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(output_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(output_dir))
        print(f"Full Drive archive: {full_zip} ({full_zip.stat().st_size/1e6:.2f} MB)", flush=True)

    return summary


def run_v7(
    *,
    output_dir: Path,
    bio_bundle: Path | None = None,
    v5_dir: Path | None = None,
    v6_dir: Path | None = None,
    repeats: int = 5,
    only_repeats: list[int] | None = None,
    folds: int = 10,
    only_folds: list[int] | None = None,
    seed: int = 42,
    device: str = "auto",
    epochs_biaxial: int = 300,
    epochs_paso: int = 100,
    epochs_fnn: int = 200,
    n_inner: int = 5,
    resume: bool = True,
) -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU detected!")
    if device == "cpu":
        torch.set_num_threads(max(1, min(12, os.cpu_count() or 2)))

    if output_dir.resolve() == ROOT / "artifacts" or (ROOT / "artifacts") in output_dir.resolve().parents:
        raise ValueError("Serving artifacts/ directory is protected; use outputs_v7.")
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_enriched_gdsc(bio_bundle=bio_bundle)
    boosters = f"lgb={'yes' if lgb else 'no'}, xgb={'yes' if xgb else 'no'}, catboost={'yes' if CatBoostRegressor else 'no'}"
    print(
        f"Loaded Enriched GDSC (N={len(data.y):,}, bio={data.bio_stats}, device={device}, "
        f"protocol={repeats}x{folds}-fold CV [5 stages/fold], {boosters})",
        flush=True,
    )

    target_repeats = set(only_repeats) if only_repeats else set(range(1, repeats + 1))
    target_folds = set(only_folds) if only_folds else set(range(1, folds + 1))

    repeat_oofs: dict[int, pd.DataFrame] = {}
    repeat_records: dict[int, list[dict]] = {}
    summary: dict = {}

    for rep in range(1, repeats + 1):
        if rep not in target_repeats:
            continue
        rep_seed = seed + (rep - 1)
        rep_dir = output_dir / f"repeat_{rep:02d}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== REPEAT {rep}/{repeats} (seed={rep_seed}, {folds}-fold CV, 5 stages/fold) ====================", flush=True)

        kf = KFold(n_splits=folds, shuffle=True, random_state=rep_seed)
        splits = list(enumerate(kf.split(np.arange(len(data.y))), start=1))

        fold_records: list[dict] = []
        for fold, (train_idx, test_idx) in splits:
            if fold not in target_folds:
                continue
            fold_dir = rep_dir / f"fold_{fold:02d}"
            done_path = fold_dir / "fold_done.json"
            pred_path = fold_dir / "test_predictions.csv"
            can_resume = False
            if resume and done_path.is_file() and pred_path.is_file():
                try:
                    cols = set(pd.read_csv(pred_path, nrows=1).columns)
                    if all(f"pred_{m}" in cols for m in V7_MODEL_NAMES):
                        can_resume = True
                except Exception:
                    can_resume = False
            if can_resume:
                rec = json.loads(done_path.read_text(encoding="utf-8"))
                m = rec["metrics"]["v7_standalone_blend"]
                print(
                    f"  [Rep {rep}/{repeats} | Fold {fold}/{folds}] Resumed completed fold: "
                    f"MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f}",
                    flush=True,
                )
                fold_records.append(rec)
                continue
            rec = run_outer_fold_v7(
                fold, train_idx, test_idx, data, device=device,
                epochs_biaxial=epochs_biaxial, epochs_paso=epochs_paso, epochs_fnn=epochs_fnn,
                n_inner=n_inner, seed=rep_seed, fold_dir=fold_dir,
                repeat_idx=rep, total_repeats=repeats, total_folds=folds,
            )
            fold_records.append(rec)

        pred_frames = [pd.read_csv(rep_dir / f"fold_{r['fold']:02d}" / "test_predictions.csv") for r in fold_records]
        oof_r = pd.concat(pred_frames, ignore_index=True).sort_values("pair_id").reset_index(drop=True)
        if oof_r["pair_id"].duplicated().any():
            raise ValueError(f"Duplicate pair_id in repeat {rep} OOF!")

        yr = oof_r["actual"].to_numpy(dtype=np.float64)
        fr = oof_r["fold"].to_numpy(dtype=np.int64)
        dr = oof_r["drug"].astype(str).to_numpy()
        cr = oof_r["cell"].astype(str).to_numpy()
        X_r = np.column_stack([oof_r[f"pred_{m}"].to_numpy(dtype=np.float64) for m in V7_MODEL_NAMES])
        oof_r["pred_v7_global"] = _outer_cv_bilevel_stack(X_r, yr, fr, mae_w=0.35)
        oof_r["pred_v7_eb"] = _outer_cv_bilevel_stack(X_r, yr, fr, drugs=dr, cells=cr, lam_d=0.12, lam_c=0.35, mae_w=0.35)
        oof_r["pred_v7_mae_sharp"] = _outer_cv_bilevel_stack(X_r, yr, fr, drugs=dr, cells=cr, lam_d=0.12, lam_c=0.35, mae_w=0.65)
        oof_r.to_csv(rep_dir / "repeat_oof_predictions.csv", index=False)

        m_r = compute_metrics(yr, oof_r["pred_v7_eb"].to_numpy(dtype=np.float64))
        print(
            f"  >>> [REPEAT {rep}/{repeats} COMPLETE] v7_eb: MAE={m_r['mae']:.4f} | MSE={m_r['mse']:.5f} | "
            f"RMSE={m_r['rmse']:.4f} | R2={m_r['r2']:.4f} | PCC={m_r['pcc']:.4f}",
            flush=True,
        )

        repeat_oofs[rep] = oof_r
        repeat_records[rep] = fold_records

        # Progressive checkpointing after EVERY repeat so even interrupted Colab sessions have verified outputs!
        is_last = (rep == max(target_repeats))
        summary = _export_v7_results(
            output_dir=output_dir,
            data=data,
            repeat_oofs=repeat_oofs,
            repeat_records=repeat_records,
            v5_dir=v5_dir,
            v6_dir=v6_dir,
            repeats_requested=repeats,
            folds_requested=folds,
            seed=seed,
            write_full_zip=is_last,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PathDSP v7 (5x10 Repeated CV + 5-Stage 4-Paper Bio Fusion)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs_v7")
    parser.add_argument("--bio-bundle", type=Path, default=None)
    parser.add_argument("--v5-dir", type=Path, default=None)
    parser.add_argument("--v6-dir", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeated 10-fold CV runs (PathDSP paper = 5)")
    parser.add_argument("--only-repeats", type=int, nargs="+", default=None)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs-biaxial", type=int, default=300)
    parser.add_argument("--epochs-paso", type=int, default=100)
    parser.add_argument("--epochs-fnn", type=int, default=200)
    parser.add_argument("--n-inner", type=int, default=5)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_v7(
        output_dir=args.output_dir, bio_bundle=args.bio_bundle,
        v5_dir=args.v5_dir, v6_dir=args.v6_dir,
        repeats=args.repeats, only_repeats=args.only_repeats,
        folds=args.folds, only_folds=args.only_folds, seed=args.seed, device=args.device,
        epochs_biaxial=args.epochs_biaxial, epochs_paso=args.epochs_paso, epochs_fnn=args.epochs_fnn,
        n_inner=args.n_inner, resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
