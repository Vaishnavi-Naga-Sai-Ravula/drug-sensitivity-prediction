"""
train_v6.py — PathDSP v6 Differential Bi-Axial EASE + Super-ARD + GP-ARD + Bi-Level EB Ensemble
===============================================================================================

Builds cleanly on top of the existing `pathdsp` package WITHOUT modifying
any existing files or overwriting any existing weights (`artifacts/model.pt`).

Key Breakthroughs over PathDSP v5 (v5 10-Fold Pooled: MAE=0.2580, MSE=0.12264, RMSE=0.3502, R2=0.9154, PCC=0.9568):
  1. 4-Variant SWA DiffBiAxialEASENet (MAJOR NEURAL BREAKTHROUGH!):
       - Replaces positive-only softmax attention with Exact-Masked Differential Metric
         Attention `(A+ - lam * A-) / (1 - lam)` + Signed Low-Rank Zero-Diagonal Precision Skip.
       - Can subtract shared background sensitivity confounders and extrapolate extreme responders
         while strictly masking self (j'==j) and missing entries (M_in==0).
       - 4 diverse variants: Cell-VarNorm (R / cell_sd — beats ARD-DD solo!), Cell-VarNorm L1-Sharp
         (SmoothL1 beta=0.04 for MAE), Drug-VarNorm (R / drug_sd), and Raw-Scale Balanced.
  2. Multi-Scale & Z-Scored EASE^R (`lam=3.0` Raw + `lam=10.0` Z-Scored + Drug-view `lam=15.0`):
       - Fixes under-regularization of v5's `lam=0.8` and equalizes tight vs. noisy drugs.
  3. Drug-Adaptive ARD-Kernel-EASE-Cell (`ard_kease_bma`):
       - Per-drug nonlinear zero-diagonal precision matrix `r_hat = r - (P r)/diag(P)` across
         4 raw + z-scored ARD kernels via exact batched eigendecomposition.
  4. Batched-GPU 9-Kernel Super ARD-DD + Regularized GP-ARD v2 (NLML) + Batched ARD-CC +
     Zero-Warning Neighbor-Pathway XGBoost + SWA PathGraphMF (exact 5-group Shapley values).
  5. Nested-CV Bi-Level Empirical-Bayes Meta-Stacker (22 Base Models: Per-Drug EB + Per-Cell EB):
       - Combines per-drug EB convex weights (`144` drugs) and per-cell EB convex weights (`319` cells)
         with shrinkage lambdas and mixing gamma auto-tuned strictly inside nested 5-fold inner CV.

Validation & Anti-Leakage Protocol:
  - Exact same 10-fold CV split as PathDSP, Codex audit, v3, v4, and v5:
      KFold(n_splits=10, shuffle=True, random_state=42) across all 37,732 GDSC pairs.
  - Zero outer-test leakage, zero sample deletion, SHA-256 manifest, resumable folds,
    exact 5-group SHAP + ARD cancer pathway rankings, and regression gate vs v5 & v4.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    xgb = None
    HAS_XGB = False

ROOT = Path(__file__).resolve().parent

try:
    from pathdsp.data import build_dataset as _workspace_build_dataset
    HAS_WORKSPACE_PATHDSP = True
except Exception:
    _workspace_build_dataset = None
    HAS_WORKSPACE_PATHDSP = False


# =============================================================================
# 0. DATA LOADING
# =============================================================================

@dataclass
class GDSCData:
    drug_features: np.ndarray
    cell_features: np.ndarray
    d_idx: np.ndarray
    c_idx: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    drug_ids: list[str]
    cell_ids: list[str]
    feature_names: list[str]
    feature_groups: dict[str, list[int]]
    data_sha256: str
    source_desc: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_id(val: object) -> str:
    return str(val).strip().casefold()


def _load_from_core_zip(zip_path: Path) -> GDSCData:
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
    with zipfile.ZipFile(zip_path) as zf:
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

    return GDSCData(
        drug_features=drug_f, cell_features=cell_f,
        d_idx=target["drug_row"].to_numpy(dtype=np.int64),
        c_idx=target["cell_row"].to_numpy(dtype=np.int64),
        y=target["target"].to_numpy(dtype=np.float64),
        meta=target[["drug", "cell"]].copy(),
        drug_ids=drug_ids, cell_ids=cell_ids,
        feature_names=feature_names, feature_groups=feature_groups,
        data_sha256=_sha256_file(zip_path), source_desc=f"core_zip:{zip_path.name}",
    )


def load_gdsc_data(core_zip: Path | None = None, author_npz: Path | None = None) -> GDSCData:
    default_zip = core_zip or (ROOT / "app_data" / "pathdsp_core.zip")
    default_npz = author_npz or (ROOT / "app_data" / "author_recipe_inputs.npz")

    if HAS_WORKSPACE_PATHDSP and core_zip is None and (ROOT / "app_data" / "pathdsp_core.zip").is_file():
        bundle = _workspace_build_dataset("GDSC", include_examples=False)
        d_idx = bundle.meta["drug"].map(lambda v: bundle.drug_index[_normalize_id(v)]).to_numpy(dtype=np.int64)
        c_idx = bundle.meta["cell"].map(lambda v: bundle.cell_index[_normalize_id(v)]).to_numpy(dtype=np.int64)
        return GDSCData(
            drug_features=bundle.drug_features.astype(np.float64),
            cell_features=bundle.cell_features.astype(np.float64),
            d_idx=d_idx, c_idx=c_idx, y=bundle.y.astype(np.float64),
            meta=bundle.meta[["drug", "cell"]].reset_index(drop=True),
            drug_ids=bundle.drug_ids, cell_ids=bundle.cell_ids,
            feature_names=bundle.feature_names, feature_groups=bundle.feature_groups,
            data_sha256=_sha256_file(ROOT / "app_data" / "pathdsp_core.zip"),
            source_desc="workspace:pathdsp.data.build_dataset('GDSC')",
        )
    if default_zip.is_file():
        return _load_from_core_zip(default_zip)
    if default_npz.is_file():
        with np.load(default_npz, allow_pickle=False) as d:
            drug_f = d["drug_features"].astype(np.float64)
            cell_f = d["cell_features"].astype(np.float64)
            d_idx = d["drug_row"].astype(np.int64)
            c_idx = d["cell_row"].astype(np.int64)
            y = d["y"].astype(np.float64)
            meta = pd.DataFrame({"drug": d["drug"].astype(str), "cell": d["cell"].astype(str)})
            feature_names = d["feature_names"].tolist()
        groups: dict[str, list[int]] = {}
        p2g = {"CHEM": "CHEM", "DGNet": "DGNet", "EXP": "EXP", "MUTNet": "MUT-Net", "CNVNet": "CNV-Net"}
        for i, name in enumerate(feature_names):
            groups.setdefault(p2g.get(name.split("__", 1)[0], name.split("__", 1)[0]), []).append(i)
        drug_ids, cell_ids = [""] * drug_f.shape[0], [""] * cell_f.shape[0]
        for dr, dn in zip(d_idx, meta["drug"]):
            drug_ids[int(dr)] = str(dn)
        for cr, cn in zip(c_idx, meta["cell"]):
            cell_ids[int(cr)] = str(cn)
        return GDSCData(
            drug_features=drug_f, cell_features=cell_f, d_idx=d_idx, c_idx=c_idx, y=y, meta=meta,
            drug_ids=drug_ids, cell_ids=cell_ids, feature_names=feature_names, feature_groups=groups,
            data_sha256=_sha256_file(default_npz), source_desc=f"author_npz:{default_npz.name}",
        )
    raise FileNotFoundError("Could not find app_data/pathdsp_core.zip or app_data/author_recipe_inputs.npz.")


# =============================================================================
# 1. METRICS, BASELINE REFERENCES & NON-REGRESSION GATE
# =============================================================================

BASELINE_REFS = {
    "v1_train_py (80/20)":      {"mae": 0.3097, "mse": 0.17613, "rmse": 0.4197, "r2": 0.8800, "pcc": 0.9385},
    "v2_gated_fnn (80/20)":     {"mae": 0.3074, "mse": 0.17548, "rmse": 0.4189, "r2": 0.8805, "pcc": 0.9388},
    "codex_10fold_fnn_blend":   {"mae": 0.2869, "mse": 0.15016, "rmse": 0.3875, "r2": 0.8964, "pcc": 0.9469},
    "v3_10fold_pooled":         {"mae": 0.2608, "mse": 0.12501, "rmse": 0.3536, "r2": 0.9137, "pcc": 0.9559},
    "v4_10fold_pooled":         {"mae": 0.2593, "mse": 0.12429, "rmse": 0.3525, "r2": 0.9142, "pcc": 0.9562},
    "v5_10fold_pooled (prev)":  {"mae": 0.2580, "mse": 0.12264, "rmse": 0.3502, "r2": 0.9154, "pcc": 0.9568},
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


def check_regression_gate(new_metrics: dict[str, float], reference_metrics: dict[str, float]) -> dict[str, object]:
    checks = {
        "mae_nonregression": bool(new_metrics["mae"] <= reference_metrics["mae"] + 1e-6),
        "mse_nonregression": bool(new_metrics["mse"] <= reference_metrics["mse"] + 1e-6),
        "rmse_nonregression": bool(new_metrics["rmse"] <= reference_metrics["rmse"] + 1e-6),
        "r2_nonregression": bool(new_metrics["r2"] >= reference_metrics["r2"] - 1e-6),
        "pcc_nonregression": bool(new_metrics["pcc"] >= reference_metrics["pcc"] - 1e-6),
    }
    targets_met = {
        "MAE < 0.24": bool(new_metrics["mae"] < 0.24),
        "MSE < 0.1225": bool(new_metrics["mse"] < 0.1225),
        "RMSE < 0.35": bool(new_metrics["rmse"] < 0.35),
        "R2 > 0.92": bool(new_metrics["r2"] > 0.92),
        "PCC > 0.96": bool(new_metrics["pcc"] > 0.96),
    }
    return {
        "nonregression_checks": checks,
        "all_nonregression_passed": all(checks.values()),
        "paper_targets": targets_met,
        "all_paper_targets_met": all(targets_met.values()),
    }


def composite_loss(pred: torch.Tensor, target: torch.Tensor, mode: str = "balanced") -> torch.Tensor:
    p = pred.reshape(-1)
    t = target.reshape(-1)
    pc = p - p.mean()
    tc = t - t.mean()
    l_pcc = 1.0 - (pc * tc).sum() / torch.sqrt((pc * pc).sum() * (tc * tc).sum() + 1e-8)
    if mode == "l1_sharp":
        return 0.25 * F.mse_loss(p, t) + 0.65 * F.smooth_l1_loss(p, t, beta=0.04) + 0.10 * l_pcc
    return 0.55 * F.mse_loss(p, t) + 0.35 * F.smooth_l1_loss(p, t, beta=0.25) + 0.10 * l_pcc


# =============================================================================
# 2. NEURAL FAMILY 1: DiffBiAxialEASENet (Differential Attention + Signed Skip!)
# =============================================================================

class DiffMaskedMetricAttention(nn.Module):
    """Exact missing-masked Differential Attention (A+ - lam * A-) + Signed Zero-Diagonal Skip."""

    def __init__(
        self, n_axis: int, n_other: int, bio_dim: int, other_bio_dim: int,
        n_heads: int = 20, d_head: int = 24, dropout: float = 0.25, rank: int = 48,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        hid = n_heads * d_head
        self.resp_enc = nn.Sequential(
            nn.Linear(n_other * 2, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid),
        )
        self.bio_enc = nn.Sequential(
            nn.Linear(bio_dim, hid // 2), nn.LayerNorm(hid // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hid // 2, hid), nn.LayerNorm(hid),
        )
        self.neg_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.bio_alpha = nn.Parameter(torch.full((n_heads,), 0.25))
        self.log_t_l2  = nn.Parameter(torch.zeros(n_heads))
        self.log_t_l1  = nn.Parameter(torch.full((n_heads,), -0.5))
        self.log_t_cos = nn.Parameter(torch.zeros(n_heads))
        self.log_t_neg = nn.Parameter(torch.full((n_heads,), -0.3))
        self.diff_lam  = nn.Parameter(torch.full((n_heads,), 0.15))

        self.other_gate = nn.Sequential(
            nn.Linear(other_bio_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, n_heads),
        )
        self.other_gate_bias = nn.Embedding(n_other, n_heads)
        nn.init.zeros_(self.other_gate_bias.weight)
        self.head_scale = nn.Parameter(torch.ones(n_heads))
        self.head_shift = nn.Parameter(torch.zeros(n_heads))

        self.skip_U = nn.Parameter(torch.randn(n_axis, rank) * 0.02)
        self.skip_V = nn.Parameter(torch.randn(n_axis, rank) * 0.02)
        self.skip_scale = nn.Parameter(torch.tensor(0.15))

    def forward(
        self, R_in: torch.Tensor, M_in: torch.Tensor, bio_axis: torch.Tensor, bio_other: torch.Tensor
    ) -> torch.Tensor:
        n_other, n_axis = R_in.shape
        x_in = torch.cat([R_in.T, M_in.T], dim=1)
        hr_flat = self.resp_enc(x_in)
        hb_flat = self.bio_enc(bio_axis)
        hr = hr_flat.view(n_axis, self.n_heads, self.d_head)
        hb = hb_flat.view(n_axis, self.n_heads, self.d_head)
        Z_h = (hr + F.softplus(self.bio_alpha).view(1, self.n_heads, 1) * hb).permute(1, 0, 2)

        d2 = torch.cdist(Z_h, Z_h, p=2.0)
        d1 = torch.cdist(Z_h, Z_h, p=1.0) / math.sqrt(self.d_head)
        Zn = F.normalize(Z_h, dim=-1)
        cos = torch.bmm(Zn, Zn.transpose(1, 2))
        t2 = F.softplus(self.log_t_l2).view(self.n_heads, 1, 1) + 0.05
        t1 = F.softplus(self.log_t_l1).view(self.n_heads, 1, 1) + 0.05
        tc = F.softplus(self.log_t_cos).view(self.n_heads, 1, 1) + 0.05
        logits_pos = -t2 * d2 - t1 * d1 + tc * cos

        Z_neg = self.neg_proj(hr_flat).view(n_axis, self.n_heads, self.d_head).permute(1, 0, 2)
        d2_neg = torch.cdist(Z_neg, Z_neg, p=2.0)
        tn = F.softplus(self.log_t_neg).view(self.n_heads, 1, 1) + 0.05
        logits_neg = -tn * d2_neg

        eye = torch.eye(n_axis, device=R_in.device, dtype=torch.bool).unsqueeze(0)
        lp = logits_pos.masked_fill(eye, -1e9)
        lp = lp - lp.max(dim=-1, keepdim=True).values
        Wp = torch.exp(lp).masked_fill(eye, 0.0)

        ln = logits_neg.masked_fill(eye, -1e9)
        ln = ln - ln.max(dim=-1, keepdim=True).values
        Wn = torch.exp(ln).masked_fill(eye, 0.0)

        RM = R_in * M_in
        att_pos = torch.einsum("on,hmn->hom", RM, Wp) / (torch.einsum("on,hmn->hom", M_in, Wp) + 1e-8)
        att_neg = torch.einsum("on,hmn->hom", RM, Wn) / (torch.einsum("on,hmn->hom", M_in, Wn) + 1e-8)

        lam = torch.tanh(self.diff_lam).view(self.n_heads, 1, 1) * 0.6
        diff_att = (att_pos - lam * att_neg) / (1.0 - lam + 1e-6)
        attended = diff_att * self.head_scale.view(self.n_heads, 1, 1) + self.head_shift.view(self.n_heads, 1, 1)

        other_ids = torch.arange(n_other, device=R_in.device)
        gate_w = F.softmax(self.other_gate(bio_other) + self.other_gate_bias(other_ids), dim=-1).T.unsqueeze(-1)
        out_attn = (attended * gate_w).sum(dim=0)

        B_skip = (self.skip_U @ self.skip_V.T).masked_fill(eye.squeeze(0), 0.0)
        obs_frac = M_in.mean(dim=1, keepdim=True).clamp(min=0.2)
        out_skip = (RM @ B_skip) / obs_frac
        return out_attn + self.skip_scale * out_skip


class DiffBiAxialEASENet(nn.Module):
    """2-Pass Differential Bi-Axial Exact-Masked Attention + Signed Precision Skip Network."""

    def __init__(self, n_d: int, n_c: int, drug_dim: int, cell_dim: int, n_heads: int = 20, d_head: int = 24):
        super().__init__()
        self.cell_attn1 = DiffMaskedMetricAttention(n_c, n_d, cell_dim, drug_dim, n_heads=n_heads, d_head=d_head)
        self.drug_attn1 = DiffMaskedMetricAttention(n_d, n_c, drug_dim, cell_dim, n_heads=n_heads, d_head=d_head)
        self.cell_attn2 = DiffMaskedMetricAttention(n_c, n_d, cell_dim, drug_dim, n_heads=max(8, n_heads // 2), d_head=d_head)
        self.drug_attn2 = DiffMaskedMetricAttention(n_d, n_c, drug_dim, cell_dim, n_heads=max(8, n_heads // 2), d_head=d_head)
        self.mix_w = nn.Parameter(torch.tensor([0.45, 0.20, 0.25, 0.10]))
        self.drug_mix = nn.Embedding(n_d, 4)
        nn.init.zeros_(self.drug_mix.weight)

    def forward(self, R_in: torch.Tensor, M_in: torch.Tensor, df_t: torch.Tensor, cf_t: torch.Tensor) -> torch.Tensor:
        p_c1 = self.cell_attn1(R_in, M_in, cf_t, df_t)
        p_d1 = self.drug_attn1(R_in.T, M_in.T, df_t, cf_t).T
        R_mid = M_in * R_in + (1.0 - M_in) * (0.65 * p_c1 + 0.35 * p_d1)
        p_c2 = self.cell_attn2(R_mid, M_in, cf_t, df_t)
        p_d2 = self.drug_attn2(R_mid.T, M_in.T, df_t, cf_t).T
        d_ids = torch.arange(R_in.shape[0], device=R_in.device)
        w = F.softmax(self.mix_w.unsqueeze(0) + self.drug_mix(d_ids), dim=-1)
        return w[:, 0:1] * p_c1 + w[:, 1:2] * p_d1 + w[:, 2:3] * p_c2 + w[:, 3:4] * p_d2


# =============================================================================
# 3. NEURAL FAMILIES 2 & 3: GatedPathDAE & PathGraphMF
# =============================================================================

class GatedPathDAE(nn.Module):
    def __init__(self, n_items: int, bio_dim: int, hidden: int = 384, dropout: float = 0.35):
        super().__init__()
        self.resp_enc = nn.Sequential(
            nn.Linear(n_items * 2, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
        )
        self.bio_enc = nn.Sequential(
            nn.Linear(bio_dim, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(nn.Linear(hidden + hidden // 2, hidden), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Linear(hidden + hidden // 2, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, n_items),
        )

    def forward(self, r_in: torch.Tensor, m_in: torch.Tensor, bio: torch.Tensor) -> torch.Tensor:
        hr = self.resp_enc(torch.cat([r_in, m_in], dim=1))
        hb = self.bio_enc(bio)
        return self.fusion(torch.cat([hr * self.gate(torch.cat([hr, hb], dim=1)), hb], dim=1))


class PathGraphMF(nn.Module):
    """Modular Pathway-Conditioned Bilinear + MLP (extensible for future research papers)."""

    def __init__(
        self, n_drugs: int, n_cells: int, drug_dim: int, cell_dim: int,
        emb_dim: int = 64, hidden: int = 256, dropout: float = 0.25,
    ):
        super().__init__()
        self.drug_bio = nn.Sequential(
            nn.Linear(drug_dim, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(160, emb_dim), nn.LayerNorm(emb_dim),
        )
        self.cell_bio = nn.Sequential(
            nn.Linear(cell_dim, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(160, emb_dim), nn.LayerNorm(emb_dim),
        )
        self.drug_emb = nn.Embedding(n_drugs, emb_dim)
        self.cell_emb = nn.Embedding(n_cells, emb_dim)
        nn.init.normal_(self.drug_emb.weight, 0.0, 0.04)
        nn.init.normal_(self.cell_emb.weight, 0.0, 0.04)
        self.b_d = nn.Embedding(n_drugs, 1)
        self.b_c = nn.Embedding(n_cells, 1)
        nn.init.zeros_(self.b_d.weight)
        nn.init.zeros_(self.b_c.weight)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self, d_i: torch.Tensor, c_i: torch.Tensor,
        drug_feat_table: torch.Tensor, cell_feat_table: torch.Tensor,
    ) -> torch.Tensor:
        ed = self.drug_bio(drug_feat_table[d_i]) + self.drug_emb(d_i)
        ec = self.cell_bio(cell_feat_table[c_i]) + self.cell_emb(c_i)
        dot = (ed * ec).sum(dim=1, keepdim=True) / math.sqrt(ed.shape[1])
        inter = torch.cat([ed, ec, ed * ec, torch.abs(ed - ec)], dim=1)
        return self.global_bias + self.b_d(d_i) + self.b_c(c_i) + dot + self.mlp(inter)


# =============================================================================
# 4. UTILITIES, BIASES, MULTI-SCALE EASE^R & FAST SIMPLEX LOO-BMA
# =============================================================================

def _std_mat(A: np.ndarray) -> np.ndarray:
    m = A.mean(axis=0)
    s = A.std(axis=0)
    s = np.where(s < 1e-8, 1.0, s)
    return (A - m) / s


def fit_additive_biases(Y_tr: np.ndarray, M: np.ndarray, mu: float, n_iter: int = 60):
    n_d, n_c = Y_tr.shape
    bd = np.zeros(n_d, dtype=np.float64)
    bc = np.zeros(n_c, dtype=np.float64)
    cnt_d = M.sum(axis=1)
    cnt_c = M.sum(axis=0)
    for _ in range(n_iter):
        bd = ((Y_tr - mu - bc[None, :]) * M).sum(axis=1) / (cnt_d + 0.5)
        bc = ((Y_tr - mu - bd[:, None]) * M).sum(axis=0) / (cnt_c + 0.5)
    return bd, bc


def fit_ease_triple(
    R_fill: np.ndarray, R_obs: np.ndarray, M: np.ndarray,
    lam_cell: float = 3.0, lam_zcell: float = 10.0, lam_drug: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form EASE^R suite: Tuned Linear Cell (lam=3), Z-Scored Cell (lam=10), Drug (lam=15)."""
    def _solve(G: np.ndarray, lam: float) -> np.ndarray:
        P = np.linalg.inv(G + lam * np.eye(G.shape[0]))
        B = P / (-np.diag(P))[None, :]
        np.fill_diagonal(B, 0.0)
        return B

    R_ease_c3 = R_fill @ _solve(R_fill.T @ R_fill, lam_cell)

    drug_sd = np.array([max(R_obs[i, M[i]].std(), 0.25) if M[i].sum() > 1 else 1.0 for i in range(R_fill.shape[0])])
    Rz = R_fill / drug_sd[:, None]
    R_ease_cz10 = R_fill @ _solve(Rz.T @ Rz, lam_zcell)

    X = R_fill.T
    R_ease_d15 = (X @ _solve(X.T @ X, lam_drug)).T
    return R_ease_c3, R_ease_cz10, R_ease_d15


def _tanimoto_kernel(B: np.ndarray) -> np.ndarray:
    inter = B @ B.T
    norms = np.sum(B, axis=1)
    union = norms[:, None] + norms[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-8), 0.0)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_loo_bma_fast(L_mat: np.ndarray, yi_np: np.ndarray, mses: np.ndarray, reg: float = 0.002) -> np.ndarray:
    rel = (mses - mses.min()) / (mses.min() * 0.04 + 1e-8)
    w_prior = np.exp(-np.clip(rel, 0.0, 40.0))
    w_prior /= w_prior.sum()
    n = float(len(yi_np))
    H = (2.0 / n) * (L_mat.T @ L_mat) + 2.0 * reg * np.eye(L_mat.shape[1])
    g0 = -(2.0 / n) * (L_mat.T @ yi_np) - 2.0 * reg * w_prior
    lip = float(np.linalg.eigvalsh(H)[-1]) + 1e-8
    step = 1.0 / lip
    w = w_prior.copy()
    for _ in range(40):
        w = _project_simplex(w - step * (H @ w + g0))
    return w


# =============================================================================
# 5. BATCHED-GPU SUPER ARD-DD + GP-ARD v2 + ARD-KERNEL-EASE + ARD-CC
# =============================================================================

def _torch_median_pos(D: torch.Tensor) -> torch.Tensor:
    pos = D[D > 0]
    return torch.median(pos) if pos.numel() > 0 else torch.tensor(1.0, dtype=D.dtype, device=D.device)


def _torch_batched_loocv_krr(
    K_batch: torch.Tensor, obs_t: torch.Tensor, y_t: torch.Tensor, alphas_t: torch.Tensor
):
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
    m_arange = torch.arange(K_batch.shape[0], device=K_batch.device)
    best_mses = mses[m_arange, best_idx]
    best_alphas = alphas_t[best_idx]
    loo_preds = (y_t[None, :] - loo_err[m_arange, :, best_idx]).T

    best_inv_d = inv_d[m_arange, :, best_idx]
    w_all = torch.einsum("mij,mj->mi", Q, best_inv_d * Qty)
    full_preds = torch.einsum("mni,mi->nm", K_batch.index_select(2, obs_t), w_all)
    return best_alphas, best_mses, loo_preds, full_preds


def _torch_batched_kease_row(
    K_batch: torch.Tensor, r_row_t: torch.Tensor, obs_t: torch.Tensor, y_t: torch.Tensor, alphas_t: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact zero-diagonal Kernel-EASE across M full 319x319 kernels in ONE `eigh` call!"""
    eigvals, Q = torch.linalg.eigh(K_batch)                           # (M, N), (M, N, N)
    eigvals = torch.clamp(eigvals, min=0.0)
    Qtr = torch.einsum("mni,n->mi", Q, r_row_t)                       # (M, N)
    Q2 = Q * Q
    inv_d = 1.0 / (eigvals[:, :, None] + alphas_t[None, None, :])     # (M, N, A)
    Pr = torch.einsum("mij,mja->mia", Q, inv_d * Qtr[:, :, None])     # (M, N, A)
    diag_P = torch.clamp(torch.einsum("mij,mja->mia", Q2, inv_d), min=1e-12)
    # Zero-diagonal prediction: r_hat = r_row - (P r_row) / diag(P)
    r_hat = r_row_t[None, :, None] - Pr / diag_P                      # (M, N, A)
    err_obs = y_t[None, :, None] - r_hat.index_select(1, obs_t)       # (M, n_obs, A)
    mses = torch.mean(err_obs * err_obs, dim=1)                       # (M, A)
    best_idx = torch.argmin(mses, dim=1)                              # (M,)
    m_arange = torch.arange(K_batch.shape[0], device=K_batch.device)
    best_mses = mses[m_arange, best_idx].cpu().numpy()                # (M,)
    best_preds = r_hat[m_arange, :, best_idx].T.cpu().numpy()         # (N, M)
    return best_preds, best_mses


def _torch_huber_irls_krr(
    K_t: torch.Tensor, obs_t: torch.Tensor, y_t: torch.Tensor, alpha: float,
    delta: float = 0.15, n_iter: int = 8,
) -> torch.Tensor:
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


def fit_super_ard_gp_kease_dd_v6(
    R_obs: np.ndarray, M: np.ndarray, R_fill: np.ndarray,
    X_exp_s: np.ndarray, X_mut_s: np.ndarray, X_cnv_s: np.ndarray,
    device: str = "cpu", gp_steps: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched-GPU 9-Kernel Super ARD-DD + Huber(0.15) + SVR + Reg GP-ARD v2 + ARD-Kernel-EASE."""
    n_d, n_c = R_obs.shape
    dtype = torch.float64
    X_e = torch.tensor(X_exp_s, dtype=dtype, device=device)
    X_m = torch.tensor(X_mut_s, dtype=dtype, device=device)
    X_c = torch.tensor(X_cnv_s, dtype=dtype, device=device)
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype, device=device)
    kease_alphas_t = torch.tensor([0.003, 0.01, 0.03, 0.08, 0.20, 0.50, 1.2], dtype=dtype, device=device)

    R_fill_z = np.zeros_like(R_fill)
    for i in range(n_d):
        obs_i = np.flatnonzero(M[i])
        if len(obs_i) < 2:
            continue
        R_fill_z[i] = (R_fill[i] - R_obs[i, obs_i].mean()) / max(R_obs[i, obs_i].std(), 0.20)

    Rf_t = torch.tensor(R_fill, dtype=dtype, device=device)
    Rfz_t = torch.tensor(R_fill_z, dtype=dtype, device=device)

    R_bma   = np.zeros((n_d, n_c), dtype=np.float64)
    R_h15   = np.zeros((n_d, n_c), dtype=np.float64)
    R_svr   = np.zeros((n_d, n_c), dtype=np.float64)
    R_gp2   = np.zeros((n_d, n_c), dtype=np.float64)
    R_kease = np.zeros((n_d, n_c), dtype=np.float64)
    pathway_rel = np.zeros((n_d, X_exp_s.shape[1] + X_mut_s.shape[1] + X_cnv_s.shape[1]), dtype=np.float64)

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

        # 1. Exact SVD-LOOCV multivariate Ridge weights |beta_ridge|
        Po = prof_raw.index_select(0, obs_t)
        Po_c = Po - Po.mean(dim=0, keepdim=True)
        U, S, Vh = torch.linalg.svd(Po_c, full_matrices=False)
        S2 = S * S
        Uty = U.T @ (yi_t - yi_t.mean())
        U2 = U * U
        best_r_mse, best_beta = 1e18, None
        for lam in (2.0, 8.0, 25.0, 80.0):
            f = S2 / (S2 + lam)
            yhat = yi_t.mean() + U @ (f * Uty)
            loo_e = (yi_t - yhat) / torch.clamp(1.0 - (1.0 / len(obs) + U2 @ f), min=1e-6)
            mse_r = float(torch.mean(loo_e * loo_e).item())
            if mse_r < best_r_mse:
                best_r_mse = mse_r
                best_beta = Vh.T @ ((S / (S2 + lam)) * Uty)
        w_multi = torch.abs(best_beta) * (Po.std(dim=0) + 1e-6)
        w_multi = w_multi / (w_multi.mean() + 1e-8)

        # 2. Marginal correlations & pathway relevance
        yc = yi_t - yi_t.mean()
        yn = torch.sqrt((yc * yc).sum()) + 1e-12

        def corr_t(Xm: torch.Tensor) -> torch.Tensor:
            Xo = Xm.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            return torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))

        r_d = corr_t(prof_raw)
        r_e, r_m, r_c = corr_t(X_e), corr_t(X_m), corr_t(X_c)
        pathway_rel[i] = torch.cat([r_e, r_m, r_c]).cpu().numpy()

        we = r_e ** 3.0; we = we / (we.mean() + 1e-8)
        wm = r_m ** 3.0; wm = wm / (wm.mean() + 1e-8)
        wc = r_c ** 3.0; wc = wc / (wc.mean() + 1e-8)
        D2e = torch.cdist(X_e * torch.sqrt(we)[None, :], X_e * torch.sqrt(we)[None, :], p=2.0).pow(2)
        D2m = torch.cdist(X_m * torch.sqrt(wm)[None, :], X_m * torch.sqrt(wm)[None, :], p=2.0).pow(2)
        D2c = torch.cdist(X_c * torch.sqrt(wc)[None, :], X_c * torch.sqrt(wc)[None, :], p=2.0).pow(2)
        Ke = torch.exp(-D2e / (_torch_median_pos(D2e) + 1e-8))
        Km = torch.exp(-D2m / (_torch_median_pos(D2m) + 1e-8))
        Kc = torch.exp(-D2c / (_torch_median_pos(D2c) + 1e-8))
        Kb = 0.50 * Ke + 0.30 * Km + 0.20 * Kc

        # 3. 9 diverse kernels stacked -> ONE batched `eigh` for KRR + ONE batched `eigh` for ARD-Kernel-EASE!
        specs = (
            (prof_raw, r_d, 1.5, 0.15, 1.0),
            (prof_raw, r_d, 2.5, 0.20, 1.0),
            (prof_raw, r_d, 4.0, 0.25, 1.0),
            (prof_raw, r_d, 3.0, 0.25, 0.7),
            (prof_z,   r_d, 2.5, 0.20, 1.0),
            (prof_z,   r_d, 3.5, 0.25, 0.7),
            (prof_raw, w_multi + 1e-4, 0.8, 0.15, 1.0),
            (prof_raw, w_multi + 1e-4, 1.3, 0.20, 1.0),
            (prof_raw, w_multi + 1e-4, 1.3, 0.20, 0.7),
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
        w_k = _solve_loo_bma_fast(loo_t.cpu().numpy(), yi_np, mses_t.cpu().numpy())
        R_bma[i] = full_t.cpu().numpy() @ w_k

        # Drug-Adaptive ARD-Kernel-EASE across 4 representative kernels (indices 0, 1, 3, 4)
        ke_preds, ke_mses = _torch_batched_kease_row(K_batch[[0, 1, 3, 4]], Rf_t[i], obs_t, yi_t, kease_alphas_t)
        w_ke = np.exp(-np.clip((ke_mses - ke_mses.min()) / (ke_mses.min() * 0.03 + 1e-8), 0.0, 40.0))
        w_ke /= w_ke.sum()
        R_kease[i] = ke_preds @ w_ke

        w_kt = torch.tensor(w_k, dtype=dtype, device=device)
        K_mix = torch.einsum("m,mij->ij", w_kt, K_batch)
        a_mix_t, _, _, _ = _torch_batched_loocv_krr(K_mix.unsqueeze(0), obs_t, yi_t, alphas_t)
        a_mix = float(a_mix_t[0].item())
        R_h15[i] = _torch_huber_irls_krr(K_mix, obs_t, yi_t, a_mix, delta=0.15, n_iter=8).cpu().numpy()

        Km_np = K_mix.cpu().numpy()
        C_svr = float(np.clip(0.5 / max(a_mix, 0.01), 0.25, 40.0))
        svr = SVR(kernel="precomputed", C=C_svr, epsilon=0.05)
        svr.fit(Km_np[np.ix_(obs, obs)], yi_np)
        R_svr[i] = svr.predict(Km_np[:, obs])

        # 4. Regularized GP-ARD v2 (Exact Cholesky NLML)
        prof_o = prof_raw.index_select(0, obs_t)
        Ke_o = Ke.index_select(0, obs_t).index_select(1, obs_t)
        Km_o = Km.index_select(0, obs_t).index_select(1, obs_t)
        Kc_o = Kc.index_select(0, obs_t).index_select(1, obs_t)
        w_init = torch.log(torch.clamp(0.5 * (r_d ** 2.5) + 0.5 * (w_multi ** 1.2), min=1e-3))
        w_prior = w_init.clone().detach()
        log_w = w_init.clone().detach().requires_grad_(True)
        log_amp = torch.tensor([-0.3, -0.3, -0.8, -2.0, -2.5, -3.0], dtype=dtype, device=device, requires_grad=True)
        log_noise = torch.tensor([-2.2], dtype=dtype, device=device, requires_grad=True)
        opt = torch.optim.Adam([log_w, log_amp, log_noise], lr=0.04)
        eye_o = torch.eye(len(obs), dtype=dtype, device=device)

        for _ in range(gp_steps):
            opt.zero_grad()
            w = torch.exp(torch.clamp(log_w, -6.0, 3.0)); w = w / (w.mean() + 1e-8)
            Pw_o = prof_o * torch.sqrt(w)[None, :]
            D2 = torch.cdist(Pw_o, Pw_o, p=2.0).pow(2)
            D1 = torch.cdist(Pw_o, Pw_o, p=1.0)
            amp = F.softplus(log_amp)
            K_oo = (
                amp[0] * torch.exp(-D2 / (_torch_median_pos(D2).detach() + 1e-6))
                + amp[1] * torch.exp(-D1 / (_torch_median_pos(D1).detach() + 1e-6))
                + amp[2] * (Pw_o @ Pw_o.T) / Pw_o.shape[1]
                + amp[3] * Ke_o + amp[4] * Km_o + amp[5] * Kc_o
                + (F.softplus(log_noise) + 2e-4) * eye_o
            )
            L = torch.linalg.cholesky(K_oo)
            av = torch.cholesky_solve(yi_t[:, None], L).squeeze(1)
            loss = 0.5 * torch.dot(yi_t, av) + torch.sum(torch.log(torch.diag(L))) + 0.35 * torch.sum((log_w - w_prior) ** 2)
            loss.backward(); opt.step()

        with torch.no_grad():
            w = torch.exp(torch.clamp(log_w, -6.0, 3.0)); w = w / (w.mean() + 1e-8)
            Pw_all = prof_raw * torch.sqrt(w)[None, :]
            Pw_o = Pw_all.index_select(0, obs_t)
            D2_a = torch.cdist(Pw_all, Pw_o, p=2.0).pow(2)
            D1_a = torch.cdist(Pw_all, Pw_o, p=1.0)
            s2 = _torch_median_pos(D2_a.index_select(0, obs_t)) + 1e-6
            s1 = _torch_median_pos(D1_a.index_select(0, obs_t)) + 1e-6
            amp = F.softplus(log_amp)
            K_ao = (
                amp[0] * torch.exp(-D2_a / s2) + amp[1] * torch.exp(-D1_a / s1)
                + amp[2] * (Pw_all @ Pw_o.T) / Pw_all.shape[1]
                + amp[3] * Ke.index_select(1, obs_t)
                + amp[4] * Km.index_select(1, obs_t)
                + amp[5] * Kc.index_select(1, obs_t)
            )
            L = torch.linalg.cholesky(K_ao.index_select(0, obs_t) + (F.softplus(log_noise) + 2e-4) * eye_o)
            R_gp2[i] = (K_ao @ torch.cholesky_solve(yi_t[:, None], L).squeeze(1)).cpu().numpy()

    return R_bma, R_h15, R_svr, R_gp2, R_kease, pathway_rel


def fit_ard_cell_kernels_v6(
    R_obs: np.ndarray, M: np.ndarray, R_fill: np.ndarray,
    X_chem_raw: np.ndarray, X_chem_s: np.ndarray, X_dg_s: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_d, n_c = R_obs.shape
    dtype = torch.float64
    K_tan_t = torch.tensor(_tanimoto_kernel(X_chem_raw), dtype=dtype, device=device)
    X_ch = torch.tensor(X_chem_s, dtype=dtype, device=device)
    X_dg = torch.tensor(X_dg_s, dtype=dtype, device=device)
    alphas_t = torch.tensor([0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0], dtype=dtype, device=device)

    R_fill_z = np.zeros_like(R_fill)
    for j in range(n_c):
        obs_j = np.flatnonzero(M[:, j])
        if len(obs_j) < 2:
            continue
        R_fill_z[:, j] = (R_fill[:, j] - R_obs[obs_j, j].mean()) / max(R_obs[obs_j, j].std(), 0.20)

    Rf_t = torch.tensor(R_fill, dtype=dtype, device=device)
    Rfz_t = torch.tensor(R_fill_z, dtype=dtype, device=device)

    R_bma = np.zeros((n_d, n_c), dtype=np.float64)
    R_h15 = np.zeros((n_d, n_c), dtype=np.float64)
    R_svr = np.zeros((n_d, n_c), dtype=np.float64)

    for j in range(n_c):
        obs = np.flatnonzero(M[:, j])
        if len(obs) < 5:
            continue
        yj_np = R_obs[obs, j]
        obs_t = torch.tensor(obs, dtype=torch.long, device=device)
        yj_t = torch.tensor(yj_np, dtype=dtype, device=device)
        keep_t = torch.tensor([k for k in range(n_c) if k != j], dtype=torch.long, device=device)
        prof_raw = Rf_t.index_select(1, keep_t)
        prof_z   = Rfz_t.index_select(1, keep_t)

        yc = yj_t - yj_t.mean()
        yn = torch.sqrt((yc * yc).sum()) + 1e-12

        def corr_t(Xm: torch.Tensor) -> torch.Tensor:
            Xo = Xm.index_select(0, obs_t)
            Xc = Xo - Xo.mean(dim=0, keepdim=True)
            return torch.abs((Xc.T @ yc) / (torch.sqrt((Xc * Xc).sum(dim=0)) * yn + 1e-12))

        r_c, r_ch, r_dg = corr_t(prof_raw), corr_t(X_ch), corr_t(X_dg)
        wch = r_ch ** 3.0; wch = wch / (wch.mean() + 1e-8)
        wdg = r_dg ** 3.0; wdg = wdg / (wdg.mean() + 1e-8)
        D2ch = torch.cdist(X_ch * torch.sqrt(wch)[None, :], X_ch * torch.sqrt(wch)[None, :], p=2.0).pow(2)
        D2dg = torch.cdist(X_dg * torch.sqrt(wdg)[None, :], X_dg * torch.sqrt(wdg)[None, :], p=2.0).pow(2)
        Kb = (
            0.25 * K_tan_t
            + 0.35 * torch.exp(-D2ch / (_torch_median_pos(D2ch) + 1e-8))
            + 0.40 * torch.exp(-D2dg / (_torch_median_pos(D2dg) + 1e-8))
        )

        K_list = []
        for prof_use, p_c, bw in (
            (prof_raw, 1.5, 0.15), (prof_raw, 3.0, 0.25), (prof_raw, 4.5, 0.30),
            (prof_z, 2.5, 0.20), (prof_z, 4.0, 0.30),
        ):
            wc = r_c ** p_c; wc = wc / (wc.mean() + 1e-8)
            Pw = prof_use * torch.sqrt(wc)[None, :]
            D2 = torch.cdist(Pw, Pw, p=2.0).pow(2)
            D1 = torch.cdist(Pw, Pw, p=1.0)
            Kp = (
                0.45 * torch.exp(-D2 / (_torch_median_pos(D2) + 1e-8))
                + 0.45 * torch.exp(-D1 / (_torch_median_pos(D1) + 1e-8))
                + 0.35 * (Pw @ Pw.T) / Pw.shape[1]
            )
            K_list.append(Kp + bw * Kb)
        K_batch = torch.stack(K_list, dim=0)

        _, mses_t, loo_t, full_t = _torch_batched_loocv_krr(K_batch, obs_t, yj_t, alphas_t)
        w_k = _solve_loo_bma_fast(loo_t.cpu().numpy(), yj_np, mses_t.cpu().numpy())
        R_bma[:, j] = full_t.cpu().numpy() @ w_k

        w_kt = torch.tensor(w_k, dtype=dtype, device=device)
        K_mix = torch.einsum("m,mij->ij", w_kt, K_batch)
        a_mix_t, _, _, _ = _torch_batched_loocv_krr(K_mix.unsqueeze(0), obs_t, yj_t, alphas_t)
        a_mix = float(a_mix_t[0].item())
        R_h15[:, j] = _torch_huber_irls_krr(K_mix, obs_t, yj_t, a_mix, delta=0.15, n_iter=8).cpu().numpy()

        Km_np = K_mix.cpu().numpy()
        C_svr = float(np.clip(0.5 / max(a_mix, 0.01), 0.25, 40.0))
        svr = SVR(kernel="precomputed", C=C_svr, epsilon=0.03)
        svr.fit(Km_np[np.ix_(obs, obs)], yj_np)
        R_svr[:, j] = svr.predict(Km_np[:, obs])

    return R_bma, R_h15, R_svr


# =============================================================================
# 6. NEIGHBOR-PROFILE + PATHWAY XGBOOST (CLEAN ZERO-WARNING PREDICT)
# =============================================================================

def fit_predict_neighbor_xgb(
    R_obs: np.ndarray, M: np.ndarray, R_fill: np.ndarray,
    bd: np.ndarray, bc: np.ndarray, pca_d: np.ndarray, pca_c: np.ndarray,
    d_idx: np.ndarray, c_idx: np.ndarray, fit_indices: np.ndarray, eval_indices: np.ndarray,
    y_fit_resid: np.ndarray, *, device: str, seed: int, k_nb: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    if not HAS_XGB:
        z = np.zeros(len(eval_indices), dtype=np.float64)
        return z, z

    n_d, n_c = R_obs.shape
    R_d_c = R_fill - R_fill.mean(axis=1, keepdims=True)
    S_dd = R_d_c / (np.linalg.norm(R_d_c, axis=1, keepdims=True) + 1e-8)
    S_dd = S_dd @ S_dd.T
    np.fill_diagonal(S_dd, -2.0)

    R_c_c = R_fill - R_fill.mean(axis=0, keepdims=True)
    S_cc = R_c_c / (np.linalg.norm(R_c_c, axis=0, keepdims=True) + 1e-8)
    S_cc = S_cc.T @ S_cc
    np.fill_diagonal(S_cc, -2.0)

    top_d_idx = np.argsort(S_dd, axis=1)[:, ::-1][:, :k_nb]
    top_d_sim = np.take_along_axis(S_dd, top_d_idx, axis=1)
    top_c_idx = np.argsort(S_cc, axis=1)[:, ::-1][:, :k_nb]
    top_c_sim = np.take_along_axis(S_cc, top_c_idx, axis=1)

    drug_sd = np.array([R_obs[i, M[i]].std() if M[i].sum() > 1 else 0.5 for i in range(n_d)])
    cell_sd = np.array([R_obs[M[:, j], j].std() if M[:, j].sum() > 1 else 0.5 for j in range(n_c)])

    def build_feats(indices: np.ndarray) -> np.ndarray:
        di, ci = d_idx[indices], c_idx[indices]
        nb_d, sim_d = top_d_idx[di], top_d_sim[di]
        val_d = R_fill[nb_d, ci[:, None]]
        obs_d = M[nb_d, ci[:, None]].astype(np.float64)
        w_d = np.maximum(sim_d, 0.0) ** 3
        d_wmean = (val_d * w_d).sum(axis=1, keepdims=True) / (w_d.sum(axis=1, keepdims=True) + 1e-8)
        d_wmed = np.median(val_d[:, :7], axis=1, keepdims=True)
        d_wstd = np.std(val_d[:, :7], axis=1, keepdims=True)

        nb_c, sim_c = top_c_idx[ci], top_c_sim[ci]
        val_c = R_fill[di[:, None], nb_c]
        w_c = np.maximum(sim_c, 0.0) ** 3
        c_wmean = (val_c * w_c).sum(axis=1, keepdims=True) / (w_c.sum(axis=1, keepdims=True) + 1e-8)
        c_wmed = np.median(val_c[:, :7], axis=1, keepdims=True)
        c_wstd = np.std(val_c[:, :7], axis=1, keepdims=True)

        return np.hstack([
            val_d, val_d * sim_d, obs_d.mean(axis=1, keepdims=True),
            d_wmean, d_wmed, d_wstd, sim_d[:, :4],
            val_c, val_c * sim_c,
            c_wmean, c_wmed, c_wstd, sim_c[:, :4],
            bd[di, None], bc[ci, None], drug_sd[di, None], cell_sd[ci, None],
            pca_d[di], pca_c[ci],
        ]).astype(np.float32)

    X_fit, X_ev = build_feats(fit_indices), build_feats(eval_indices)

    def _fit_one(objective: str, extra: dict, s_off: int) -> np.ndarray:
        base_kw = dict(
            n_estimators=750, max_depth=5, learning_rate=0.035,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=15.0, reg_alpha=2.0,
            tree_method="hist", objective=objective, random_state=seed + s_off, **extra,
        )
        if device.startswith("cuda"):
            try:
                m = xgb.XGBRegressor(**base_kw, device="cuda")
                m.fit(X_fit, y_fit_resid)
                m.set_params(device="cpu")
                return m.predict(X_ev).astype(np.float64)
            except Exception:
                pass
        m = xgb.XGBRegressor(**base_kw, n_jobs=max(2, min(12, os.cpu_count() or 2)))
        m.fit(X_fit, y_fit_resid)
        return m.predict(X_ev).astype(np.float64)

    return _fit_one("reg:squarederror", {}, 11), _fit_one("reg:pseudohubererror", {"huber_slope": 0.15}, 29)


# =============================================================================
# 7. NEURAL TRAINING SUBROUTINES (SHARED INNER SPLITS + TOP-4 SWA)
# =============================================================================

def train_swa_diff_biaxial_variant(
    R_target: np.ndarray, scale_back: np.ndarray, M: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    train_idx: np.ndarray, d_idx: np.ndarray, c_idx: np.ndarray,
    df_s: np.ndarray, cf_s: np.ndarray,
    *, loss_mode: str, device: str, epochs: int, n_heads: int, seed: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, dict]:
    n_d, n_c = R_target.shape
    n_inner = len(inner_splits)
    R_oof_vec = np.zeros(len(train_idx), dtype=np.float64)
    R_ifit_mats: list[np.ndarray] = []
    R_full = np.zeros((n_d, n_c), dtype=np.float64)

    df_t = torch.tensor(df_s.astype(np.float32), device=device)
    cf_t = torch.tensor(cf_s.astype(np.float32), device=device)
    Rt = torch.tensor(R_target.astype(np.float32), device=device)
    Mfullt = torch.tensor(M.astype(np.float32), device=device)

    saved_state = None
    eval_start = max(1, epochs // 4)

    for k, (ifit_r, ival_r) in enumerate(inner_splits):
        ifit, ival = train_idx[ifit_r], train_idx[ival_r]
        Mf = np.zeros((n_d, n_c), dtype=np.float32); Mf[d_idx[ifit], c_idx[ifit]] = 1.0
        Mv = np.zeros((n_d, n_c), dtype=np.float32); Mv[d_idx[ival], c_idx[ival]] = 1.0
        Mft = torch.tensor(Mf, device=device)
        Mvt = torch.tensor(Mv, device=device)

        s = seed + k * 73
        torch.manual_seed(s)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(s)

        model = DiffBiAxialEASENet(n_d, n_c, df_s.shape[1], cf_s.shape[1], n_heads=n_heads, d_head=24).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        top_ckpts: list[tuple[float, dict]] = []
        for ep in range(1, epochs + 1):
            model.train()
            p_drop = 0.12 + 0.16 * float(torch.rand(1).item())
            drop = (torch.rand_like(Mft) > p_drop).float()
            m_in = Mft * drop
            pred = model(Rt * m_in, m_in, df_t, cf_t)
            m_tgt = Mft * (1.0 - drop)
            if m_tgt.sum() < 2:
                continue
            if loss_mode == "l1_sharp":
                loss = 0.70 * composite_loss(pred[m_tgt > 0.5], Rt[m_tgt > 0.5], mode="l1_sharp") + 0.30 * F.smooth_l1_loss(pred[Mft > 0.5], Rt[Mft > 0.5], beta=0.04)
            else:
                loss = 0.70 * composite_loss(pred[m_tgt > 0.5], Rt[m_tgt > 0.5], mode="balanced") + 0.30 * composite_loss(pred[Mft > 0.5], Rt[Mft > 0.5], mode="l1_sharp")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= eval_start and (ep % 5 == 0 or ep == epochs):
                model.eval()
                with torch.no_grad():
                    vp = model(Rt * Mft, Mft, df_t, cf_t)
                    vr = float(torch.sqrt(F.mse_loss(vp[Mvt > 0.5], Rt[Mvt > 0.5])).item())
                    if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                        top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                        top_ckpts.sort(key=lambda x: x[0])
                        top_ckpts = top_ckpts[:4]

        if saved_state is None and top_ckpts:
            saved_state = {"n_heads": n_heads, "loss_mode": loss_mode, "state_dict": top_ckpts[0][1]}

        pv_acc = np.zeros((n_d, n_c), dtype=np.float64)
        pt_acc = np.zeros((n_d, n_c), dtype=np.float64)
        for _, st in top_ckpts:
            model.load_state_dict(st)
            model.eval()
            with torch.no_grad():
                pv_acc += model(Rt * Mft, Mft, df_t, cf_t).cpu().numpy() / len(top_ckpts)
                pt_acc += model(Rt * Mfullt, Mfullt, df_t, cf_t).cpu().numpy() / len(top_ckpts)

        pv_acc *= scale_back
        pt_acc *= scale_back
        R_ifit_mats.append(pv_acc)
        R_oof_vec[ival_r] = pv_acc[d_idx[ival], c_idx[ival]]
        R_full += pt_acc / n_inner

    return R_oof_vec, R_ifit_mats, R_full, saved_state


def train_swa_dae_variant(
    R_target: np.ndarray, M: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    train_idx: np.ndarray, d_idx: np.ndarray, c_idx: np.ndarray,
    bio_feat: np.ndarray,
    *, view: str, loss_mode: str, device: str, epochs: int, widths: tuple[int, ...], seed: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, dict]:
    n_d, n_c = R_target.shape
    n_inner = len(inner_splits)
    R_oof_vec = np.zeros(len(train_idx), dtype=np.float64)
    R_ifit_mats: list[np.ndarray] = []
    R_full = np.zeros((n_d, n_c), dtype=np.float64)

    Rm = R_target.astype(np.float32)
    Mfull = M.astype(np.float32)
    B_t = torch.tensor(bio_feat.astype(np.float32), device=device)
    saved_state = None
    total_models = n_inner * len(widths)
    eval_start = max(1, epochs // 4)

    for k, (ifit_r, ival_r) in enumerate(inner_splits):
        ifit, ival = train_idx[ifit_r], train_idx[ival_r]
        Mf = np.zeros((n_d, n_c), dtype=np.float32); Mf[d_idx[ifit], c_idx[ifit]] = 1.0
        Mv = np.zeros((n_d, n_c), dtype=np.float32); Mv[d_idx[ival], c_idx[ival]] = 1.0

        if view == "cell":
            Rt, Mft, Mvt, Mfullt = [torch.tensor(a.T, device=device) for a in (Rm, Mf, Mv, Mfull)]
            n_items = n_d
        else:
            Rt, Mft, Mvt, Mfullt = [torch.tensor(a, device=device) for a in (Rm, Mf, Mv, Mfull)]
            n_items = n_c

        val_mat = np.zeros((n_d, n_c), dtype=np.float64)
        for w_i, hidden in enumerate(widths):
            s = seed + k * 41 + w_i * 1009 + (0 if view == "cell" else 5000)
            torch.manual_seed(s)
            if device.startswith("cuda"):
                torch.cuda.manual_seed_all(s)

            model = GatedPathDAE(n_items, bio_feat.shape[1], hidden=hidden, dropout=0.35).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            top_ckpts: list[tuple[float, dict]] = []
            for ep in range(1, epochs + 1):
                model.train()
                p_drop = 0.15 + 0.15 * float(torch.rand(1).item())
                drop = (torch.rand_like(Mft) > p_drop).float()
                m_in = Mft * drop
                pred = model(Rt * m_in, m_in, B_t)
                m_tgt = Mft * (1.0 - drop)
                if m_tgt.sum() < 2:
                    continue
                loss = composite_loss(pred[m_tgt > 0.5], Rt[m_tgt > 0.5], mode=loss_mode)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                if ep >= eval_start and (ep % 5 == 0 or ep == epochs):
                    model.eval()
                    with torch.no_grad():
                        vp = model(Rt * Mft, Mft, B_t)
                        vr = float(torch.sqrt(F.mse_loss(vp[Mvt > 0.5], Rt[Mvt > 0.5])).item())
                        if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                            top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                            top_ckpts.sort(key=lambda x: x[0])
                            top_ckpts = top_ckpts[:4]

            if saved_state is None and top_ckpts:
                saved_state = {"hidden": hidden, "loss_mode": loss_mode, "state_dict": top_ckpts[0][1]}

            pv_acc = np.zeros((n_d, n_c), dtype=np.float64)
            pt_acc = np.zeros((n_d, n_c), dtype=np.float64)
            for _, st in top_ckpts:
                model.load_state_dict(st); model.eval()
                with torch.no_grad():
                    pv = model(Rt * Mft, Mft, B_t).cpu().numpy()
                    pt = model(Rt * Mfullt, Mfullt, B_t).cpu().numpy()
                    if view == "cell":
                        pv, pt = pv.T, pt.T
                    pv_acc += pv / len(top_ckpts)
                    pt_acc += pt / len(top_ckpts)

            val_mat += pv_acc / len(widths)
            R_full += pt_acc / total_models

        R_ifit_mats.append(val_mat)
        R_oof_vec[ival_r] = val_mat[d_idx[ival], c_idx[ival]]

    return R_oof_vec, R_ifit_mats, R_full, saved_state


def train_swa_pathgraph_mf_bag(
    data: GDSCData, df_s: np.ndarray, cf_s: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    train_idx: np.ndarray, test_idx: np.ndarray,
    *, device: str, epochs: int = 150, batch_size: int = 512, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, PathGraphMF]:
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    n_inner = len(inner_splits)
    df_t = torch.tensor(df_s.astype(np.float32), device=device)
    cf_t = torch.tensor(cf_s.astype(np.float32), device=device)

    oof_tr = np.zeros(len(train_idx), dtype=np.float64)
    pred_te = np.zeros(len(test_idx), dtype=np.float64)
    ed = torch.tensor(data.d_idx[test_idx], device=device)
    ec = torch.tensor(data.c_idx[test_idx], device=device)
    first_model = None
    eval_start = max(1, epochs // 4)

    for k, (ifit_r, ival_r) in enumerate(inner_splits):
        ifit, ival = train_idx[ifit_r], train_idx[ival_r]
        s = seed + k * 53 + 7000
        torch.manual_seed(s)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(s)

        model = PathGraphMF(n_d, n_c, df_s.shape[1], cf_s.shape[1], emb_dim=64, hidden=256, dropout=0.25).to(device)
        model.global_bias.data.fill_(float(data.y[ifit].mean()))
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        fd = torch.tensor(data.d_idx[ifit], device=device)
        fc = torch.tensor(data.c_idx[ifit], device=device)
        fy = torch.tensor(data.y[ifit].astype(np.float32), device=device).unsqueeze(1)
        vd = torch.tensor(data.d_idx[ival], device=device)
        vc = torch.tensor(data.c_idx[ival], device=device)

        top_ckpts: list[tuple[float, dict]] = []
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(ifit), device=device)
            for start in range(0, len(ifit), batch_size):
                idx = perm[start:start + batch_size]
                out = model(fd[idx], fc[idx], df_t, cf_t)
                loss = composite_loss(out, fy[idx], mode="balanced")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= eval_start and (ep % 3 == 0 or ep == epochs):
                model.eval()
                with torch.no_grad():
                    vp = model(vd, vc, df_t, cf_t).squeeze(1).cpu().numpy()
                    vr = float(np.sqrt(mean_squared_error(data.y[ival], vp)))
                    if len(top_ckpts) < 4 or vr < top_ckpts[-1][0]:
                        top_ckpts.append((vr, {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}))
                        top_ckpts.sort(key=lambda x: x[0])
                        top_ckpts = top_ckpts[:4]

        pv_acc = np.zeros(len(ival), dtype=np.float64)
        pt_acc = np.zeros(len(test_idx), dtype=np.float64)
        for _, st in top_ckpts:
            model.load_state_dict(st); model.eval()
            with torch.no_grad():
                pv_acc += model(vd, vc, df_t, cf_t).squeeze(1).cpu().numpy() / len(top_ckpts)
                pt_acc += model(ed, ec, df_t, cf_t).squeeze(1).cpu().numpy() / len(top_ckpts)

        oof_tr[ival_r] = pv_acc
        pred_te += pt_acc / n_inner
        if first_model is None:
            model.load_state_dict(top_ckpts[0][1])
            first_model = model.cpu()

    return oof_tr, pred_te, first_model


# =============================================================================
# 8. NESTED-CV BI-LEVEL EMPIRICAL-BAYES META-STACKER (PER-DRUG + PER-CELL!)
# =============================================================================

def fit_bilevel_eb_stacker_v6(
    X_oof: np.ndarray, y_tr: np.ndarray,
    d_tr: np.ndarray, c_tr: np.ndarray,
    n_drugs: int, n_cells: int, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Nested-CV Bi-Level EB Convex Stacker: Per-Drug EB + Per-Cell EB mixed by optimal gamma."""
    k_m = X_oof.shape[1]

    def _obj(y_v: np.ndarray, p_v: np.ndarray) -> float:
        return 0.70 * float(np.mean((y_v - p_v) ** 2)) + 0.30 * float(np.mean(np.abs(y_v - p_v)))

    def _fit_global(Xm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        res = minimize(
            lambda w: _obj(ym, Xm @ w),
            x0=np.ones(k_m, dtype=np.float64) / k_m,
            bounds=[(0.0, 1.0)] * k_m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        return res.x if res.success else np.ones(k_m, dtype=np.float64) / k_m

    def _fit_entity_weights(Xm: np.ndarray, ym: np.ndarray, ent: np.ndarray, n_ent: int, w_g: np.ndarray, lam_eb: float) -> np.ndarray:
        W = np.tile(w_g[None, :], (n_ent, 1))
        if lam_eb >= 500.0:
            return W
        for i in range(n_ent):
            sel = (ent == i)
            if sel.sum() < 25:
                continue
            Xi, yi = Xm[sel], ym[sel]
            res_i = minimize(
                lambda w: _obj(yi, Xi @ w) + lam_eb * float(np.sum((w - w_g) ** 2)),
                x0=w_g,
                bounds=[(0.0, 1.0)] * k_m,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            if res_i.success:
                W[i] = res_i.x
        return W

    cand_lams_d = [0.02, 0.05, 0.12, 0.30, 1000.0]
    cand_lams_c = [0.05, 0.15, 0.40, 1.00, 1000.0]
    nkf = KFold(n_splits=5, shuffle=True, random_state=seed + 909)
    nested_d = {lam: np.zeros(len(y_tr), dtype=np.float64) for lam in cand_lams_d}
    nested_c = {lam: np.zeros(len(y_tr), dtype=np.float64) for lam in cand_lams_c}

    for ntr, nva in nkf.split(X_oof):
        w_g_n = _fit_global(X_oof[ntr], y_tr[ntr])
        for lam in cand_lams_d:
            Wd = _fit_entity_weights(X_oof[ntr], y_tr[ntr], d_tr[ntr], n_drugs, w_g_n, lam)
            nested_d[lam][nva] = np.sum(X_oof[nva] * Wd[d_tr[nva]], axis=1)
        for lam in cand_lams_c:
            Wc = _fit_entity_weights(X_oof[ntr], y_tr[ntr], c_tr[ntr], n_cells, w_g_n, lam)
            nested_c[lam][nva] = np.sum(X_oof[nva] * Wc[c_tr[nva]], axis=1)

    best_lam_d = min(cand_lams_d, key=lambda lam: _obj(y_tr, nested_d[lam]))
    best_lam_c = min(cand_lams_c, key=lambda lam: _obj(y_tr, nested_c[lam]))

    # Choose convex mix gamma in [0, 1] between Per-Drug EB and Per-Cell EB strictly on nested CV!
    pd_best = nested_d[best_lam_d]
    pc_best = nested_c[best_lam_c]
    gammas = np.linspace(0.0, 1.0, 41)
    best_gamma = float(min(gammas, key=lambda g: _obj(y_tr, g * pd_best + (1.0 - g) * pc_best)))

    w_global = _fit_global(X_oof, y_tr)
    W_drug = _fit_entity_weights(X_oof, y_tr, d_tr, n_drugs, w_global, best_lam_d)
    W_cell = _fit_entity_weights(X_oof, y_tr, c_tr, n_cells, w_global, best_lam_c)
    meta_info = {
        "best_lam_drug": float(best_lam_d),
        "best_lam_cell": float(best_lam_c),
        "best_gamma_drug": best_gamma,
    }
    return w_global, W_drug, W_cell, meta_info


# =============================================================================
# 9. EXPLAINABILITY: EXACT 5-GROUP SHAPLEY ON PathGraphMF
# =============================================================================

def exact_group_shap_pathgraphmf(
    model: PathGraphMF, d_i: int, c_i: int,
    df_s: np.ndarray, cf_s: np.ndarray, feature_groups: dict[str, list[int]],
) -> dict[str, float]:
    model.eval()
    d_off = df_s.shape[1]
    names = list(feature_groups.keys())
    m = len(names)
    coalitions = list(itertools.product((0, 1), repeat=m))

    d_rows = np.zeros((len(coalitions), df_s.shape[1]), dtype=np.float32)
    c_rows = np.zeros((len(coalitions), cf_s.shape[1]), dtype=np.float32)
    for row_i, coal in enumerate(coalitions):
        for g_j, active in enumerate(coal):
            if not active:
                continue
            idxs = feature_groups[names[g_j]]
            if idxs[0] < d_off:
                d_rows[row_i, idxs] = df_s[d_i, idxs]
            else:
                c_rows[row_i, [x - d_off for x in idxs]] = cf_s[c_i, [x - d_off for x in idxs]]

    with torch.no_grad():
        dt, ct = torch.from_numpy(d_rows), torch.from_numpy(c_rows)
        di = torch.full((len(coalitions),), int(d_i), dtype=torch.long)
        ci = torch.full((len(coalitions),), int(c_i), dtype=torch.long)
        ed = model.drug_bio(dt) + model.drug_emb(di)
        ec = model.cell_bio(ct) + model.cell_emb(ci)
        dot = (ed * ec).sum(dim=1, keepdim=True) / math.sqrt(ed.shape[1])
        inter = torch.cat([ed, ec, ed * ec, torch.abs(ed - ec)], dim=1)
        vals = (model.global_bias + model.b_d(di) + model.b_c(ci) + dot + model.mlp(inter)).squeeze(1).numpy()

    val_map = {coal: float(v) for coal, v in zip(coalitions, vals)}
    shap_out: dict[str, float] = {}
    for j, name in enumerate(names):
        contrib = 0.0
        for coal in coalitions:
            if coal[j]:
                continue
            sz = sum(coal)
            w = math.factorial(sz) * math.factorial(m - sz - 1) / math.factorial(m)
            with_g = list(coal); with_g[j] = 1
            contrib += w * (val_map[tuple(with_g)] - val_map[coal])
        shap_out[name] = contrib
    return shap_out


# =============================================================================
# 10. SINGLE OUTER FOLD EXECUTION (22 BASE MODELS, EXACT FRAME-ALIGNED INNER OOF)
# =============================================================================

BASE_MODEL_NAMES = [
    "diff_biaxial_cnorm", "diff_biaxial_cnorm_l1", "diff_biaxial_dnorm", "diff_biaxial_raw",
    "cdae_bal", "cdae_l1", "ddae_bal", "ddae_l1",
    "pathgraphmf",
    "ard_dd_super_bma", "ard_dd_huber15", "ard_dd_svr", "gp_ard_v2", "ard_kease_bma",
    "ard_cc_bma", "ard_cc_huber15", "ard_cc_svr",
    "ease_cell_lam3", "ease_cell_z10", "ease_drug",
    "xgb_neighbor_l2", "xgb_neighbor_huber",
]


def run_outer_fold(
    fold: int, train_idx: np.ndarray, test_idx: np.ndarray, data: GDSCData,
    *, device: str, epochs_biaxial: int, epochs_dae: int, epochs_mf: int,
    dae_widths: tuple[int, ...], n_inner: int, gp_steps: int, seed: int, fold_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    fold_dir.mkdir(parents=True, exist_ok=True)
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    d_off = data.drug_features.shape[1]

    X_chem_raw = data.drug_features[:, data.feature_groups["CHEM"]]
    X_dg_raw   = data.drug_features[:, data.feature_groups["DGNet"]]
    X_exp_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["EXP"]]]
    X_mut_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["MUT-Net"]]]
    X_cnv_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["CNV-Net"]]]

    X_chem_s, X_dg_s = _std_mat(X_chem_raw), _std_mat(X_dg_raw)
    X_exp_s, X_mut_s, X_cnv_s = _std_mat(X_exp_raw), _std_mat(X_mut_raw), _std_mat(X_cnv_raw)
    df_s = _std_mat(data.drug_features)
    cf_s = _std_mat(data.cell_features)
    pca_d = PCA(n_components=16, random_state=seed).fit_transform(df_s)
    pca_c = PCA(n_components=16, random_state=seed).fit_transform(cf_s)

    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[data.d_idx[train_idx], data.c_idx[train_idx]] = True
    Y_tr[data.d_idx[train_idx], data.c_idx[train_idx]] = data.y[train_idx]

    mu = float(data.y[train_idx].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    outer_base_mat = mu + bd[:, None] + bc[None, :]
    R_obs = (Y_tr - outer_base_mat) * M

    base_tr = mu + bd[data.d_idx[train_idx]] + bc[data.c_idx[train_idx]]
    base_te = mu + bd[data.d_idx[test_idx]] + bc[data.c_idx[test_idx]]
    drug_sd = np.array([max(R_obs[i, M[i]].std(), 0.25) if M[i].sum() > 1 else 1.0 for i in range(n_d)])
    cell_sd = np.array([max(R_obs[M[:, j], j].std(), 0.25) if M[:, j].sum() > 1 else 1.0 for j in range(n_c)])
    ones = np.ones((n_d, n_c), dtype=np.float64)

    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=seed + fold * 17)
    inner_splits = list(ikf.split(np.arange(len(train_idx))))

    # 1. Family 1: 4-Variant SWA DiffBiAxialEASENet (Star Breakthrough!)
    print(f"  [Fold {fold}] 1/5 Training 4-Variant SWA DiffBiAxialEASENet ({epochs_biaxial} ep) on {device}...", flush=True)
    ax_cn_oof, ax_cn_ifit, R_ax_cn, st_ax = train_swa_diff_biaxial_variant(
        R_obs / cell_sd[None, :], cell_sd[None, :], M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s, cf_s,
        loss_mode="balanced", device=device, epochs=epochs_biaxial, n_heads=20, seed=seed + fold,
    )
    ax_cl_oof, ax_cl_ifit, R_ax_cl, _ = train_swa_diff_biaxial_variant(
        R_obs / cell_sd[None, :], cell_sd[None, :], M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s, cf_s,
        loss_mode="l1_sharp", device=device, epochs=epochs_biaxial, n_heads=20, seed=seed + fold + 100,
    )
    ax_dn_oof, ax_dn_ifit, R_ax_dn, _ = train_swa_diff_biaxial_variant(
        R_obs / drug_sd[:, None], drug_sd[:, None], M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s, cf_s,
        loss_mode="balanced", device=device, epochs=epochs_biaxial, n_heads=20, seed=seed + fold + 200,
    )
    ax_rw_oof, ax_rw_ifit, R_ax_rw, _ = train_swa_diff_biaxial_variant(
        R_obs, ones, M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s, cf_s,
        loss_mode="balanced", device=device, epochs=epochs_biaxial, n_heads=20, seed=seed + fold + 300,
    )

    # 2. Family 2: 4-Variant SWA GatedPathDAE
    print(f"  [Fold {fold}] 2/5 Training 4-Variant SWA GatedPathDAE ({epochs_dae} ep, bal widths={dae_widths}) on {device}...", flush=True)
    w_single = (dae_widths[0],)
    rc_bal_oof, rc_bal_ifit, Rc_bal, st_cb = train_swa_dae_variant(
        R_obs, M, inner_splits, train_idx, data.d_idx, data.c_idx, cf_s,
        view="cell", loss_mode="balanced", device=device, epochs=epochs_dae, widths=dae_widths, seed=seed + fold,
    )
    rc_l1_oof, rc_l1_ifit, Rc_l1, _ = train_swa_dae_variant(
        R_obs, M, inner_splits, train_idx, data.d_idx, data.c_idx, cf_s,
        view="cell", loss_mode="l1_sharp", device=device, epochs=epochs_dae, widths=w_single, seed=seed + fold + 100,
    )
    rd_bal_oof, rd_bal_ifit, Rd_bal, st_db = train_swa_dae_variant(
        R_obs, M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s,
        view="drug", loss_mode="balanced", device=device, epochs=epochs_dae, widths=dae_widths, seed=seed + fold,
    )
    rd_l1_oof, rd_l1_ifit, Rd_l1, _ = train_swa_dae_variant(
        R_obs, M, inner_splits, train_idx, data.d_idx, data.c_idx, df_s,
        view="drug", loss_mode="l1_sharp", device=device, epochs=epochs_dae, widths=w_single, seed=seed + fold + 100,
    )

    # 3. Family 3: SWA PathGraphMF
    print(f"  [Fold {fold}] 3/5 Training SWA PathGraphMF ({n_inner}-fold bagged, {epochs_mf} ep) on {device}...", flush=True)
    p_mf_oof, p_mf_te, mf_model = train_swa_pathgraph_mf_bag(
        data, df_s, cf_s, inner_splits, train_idx, test_idx,
        device=device, epochs=epochs_mf, seed=seed + fold,
    )

    # 4. Families 4-8: Batched-GPU Super ARD-DD + GP-ARD v2 + ARD-Kernel-EASE + ARD-CC + Triple EASE + XGB!
    print(f"  [Fold {fold}] 4/5 Running {n_inner}-fold inner-OOF + full-fold Batched-GPU Super-ARD/GP-ARD/KEASE/SVR + EASE + XGB...", flush=True)
    oof_dict = {
        "diff_biaxial_cnorm": base_tr + ax_cn_oof,
        "diff_biaxial_cnorm_l1": base_tr + ax_cl_oof,
        "diff_biaxial_dnorm": base_tr + ax_dn_oof,
        "diff_biaxial_raw": base_tr + ax_rw_oof,
        "cdae_bal": base_tr + rc_bal_oof,
        "cdae_l1":  base_tr + rc_l1_oof,
        "ddae_bal": base_tr + rd_bal_oof,
        "ddae_l1":  base_tr + rd_l1_oof,
        "pathgraphmf": p_mf_oof,
        **{m: np.zeros(len(train_idx), dtype=np.float64) for m in BASE_MODEL_NAMES[9:]},
    }

    for k, (ifit_r, ival_r) in enumerate(inner_splits):
        ifit, ival = train_idx[ifit_r], train_idx[ival_r]
        Mi = np.zeros((n_d, n_c), dtype=bool)
        Yi = np.zeros((n_d, n_c), dtype=np.float64)
        Mi[data.d_idx[ifit], data.c_idx[ifit]] = True
        Yi[data.d_idx[ifit], data.c_idx[ifit]] = data.y[ifit]

        mui = float(data.y[ifit].mean())
        bdi, bci = fit_additive_biases(Yi, Mi, mui)
        inner_base_mat = mui + bdi[:, None] + bci[None, :]
        Ri_obs = (Yi - inner_base_mat) * Mi

        R_ax4_k = 0.32 * ax_cn_ifit[k] + 0.24 * ax_cl_ifit[k] + 0.24 * ax_dn_ifit[k] + 0.20 * ax_rw_ifit[k]
        R_dae4_k = 0.30 * rc_bal_ifit[k] + 0.25 * rc_l1_ifit[k] + 0.25 * rd_bal_ifit[k] + 0.20 * rd_l1_ifit[k]
        R_prior_k_aligned = (0.65 * R_ax4_k + 0.35 * R_dae4_k) + (outer_base_mat - inner_base_mat)
        Ri_fill = np.where(Mi, Ri_obs, R_prior_k_aligned)

        base_iv = mui + bdi[data.d_idx[ival]] + bci[data.c_idx[ival]]
        di_iv, ci_iv = data.d_idx[ival], data.c_idx[ival]

        dd_b, dd_h, dd_s, dd_gp, dd_ke, _ = fit_super_ard_gp_kease_dd_v6(
            Ri_obs, Mi, Ri_fill, X_exp_s, X_mut_s, X_cnv_s, device=device, gp_steps=gp_steps,
        )
        cc_b, cc_h, cc_s = fit_ard_cell_kernels_v6(
            Ri_obs, Mi, Ri_fill, X_chem_raw, X_chem_s, X_dg_s, device=device,
        )
        ea_c3, ea_cz10, ea_d = fit_ease_triple(Ri_fill, Ri_obs, Mi, lam_cell=3.0, lam_zcell=10.0, lam_drug=15.0)
        y_ifit_res = data.y[ifit] - (mui + bdi[data.d_idx[ifit]] + bci[data.c_idx[ifit]])
        xg_l2, xg_hb = fit_predict_neighbor_xgb(
            Ri_obs, Mi, Ri_fill, bdi, bci, pca_d, pca_c,
            data.d_idx, data.c_idx, ifit, ival, y_ifit_res,
            device=device, seed=seed + fold * 100 + k,
        )

        oof_dict["ard_dd_super_bma"][ival_r] = base_iv + dd_b[di_iv, ci_iv]
        oof_dict["ard_dd_huber15"][ival_r] = base_iv + dd_h[di_iv, ci_iv]
        oof_dict["ard_dd_svr"][ival_r] = base_iv + dd_s[di_iv, ci_iv]
        oof_dict["gp_ard_v2"][ival_r] = base_iv + dd_gp[di_iv, ci_iv]
        oof_dict["ard_kease_bma"][ival_r] = base_iv + dd_ke[di_iv, ci_iv]
        oof_dict["ard_cc_bma"][ival_r] = base_iv + cc_b[di_iv, ci_iv]
        oof_dict["ard_cc_huber15"][ival_r] = base_iv + cc_h[di_iv, ci_iv]
        oof_dict["ard_cc_svr"][ival_r] = base_iv + cc_s[di_iv, ci_iv]
        oof_dict["ease_cell_lam3"][ival_r] = base_iv + ea_c3[di_iv, ci_iv]
        oof_dict["ease_cell_z10"][ival_r] = base_iv + ea_cz10[di_iv, ci_iv]
        oof_dict["ease_drug"][ival_r] = base_iv + ea_d[di_iv, ci_iv]
        oof_dict["xgb_neighbor_l2"][ival_r] = base_iv + xg_l2
        oof_dict["xgb_neighbor_huber"][ival_r] = base_iv + xg_hb

    # Full training-fold fits (ZERO outer test access!)
    R_ax4_full = 0.32 * R_ax_cn + 0.24 * R_ax_cl + 0.24 * R_ax_dn + 0.20 * R_ax_rw
    R_dae4_full = 0.30 * Rc_bal + 0.25 * Rc_l1 + 0.25 * Rd_bal + 0.20 * Rd_l1
    R_fill_full = np.where(M, R_obs, 0.65 * R_ax4_full + 0.35 * R_dae4_full)

    dd_b_f, dd_h_f, dd_s_f, dd_gp_f, dd_ke_f, pathway_rel = fit_super_ard_gp_kease_dd_v6(
        R_obs, M, R_fill_full, X_exp_s, X_mut_s, X_cnv_s, device=device, gp_steps=gp_steps,
    )
    cc_b_f, cc_h_f, cc_s_f = fit_ard_cell_kernels_v6(
        R_obs, M, R_fill_full, X_chem_raw, X_chem_s, X_dg_s, device=device,
    )
    ea_c3_f, ea_cz10_f, ea_d_f = fit_ease_triple(R_fill_full, R_obs, M, lam_cell=3.0, lam_zcell=10.0, lam_drug=15.0)
    xg_l2_f, xg_hb_f = fit_predict_neighbor_xgb(
        R_obs, M, R_fill_full, bd, bc, pca_d, pca_c,
        data.d_idx, data.c_idx, train_idx, test_idx, data.y[train_idx] - base_tr,
        device=device, seed=seed + fold * 100 + 99,
    )

    di_te, ci_te = data.d_idx[test_idx], data.c_idx[test_idx]
    te_dict = {
        "diff_biaxial_cnorm": base_te + R_ax_cn[di_te, ci_te],
        "diff_biaxial_cnorm_l1": base_te + R_ax_cl[di_te, ci_te],
        "diff_biaxial_dnorm": base_te + R_ax_dn[di_te, ci_te],
        "diff_biaxial_raw": base_te + R_ax_rw[di_te, ci_te],
        "cdae_bal": base_te + Rc_bal[di_te, ci_te],
        "cdae_l1":  base_te + Rc_l1[di_te, ci_te],
        "ddae_bal": base_te + Rd_bal[di_te, ci_te],
        "ddae_l1":  base_te + Rd_l1[di_te, ci_te],
        "pathgraphmf": p_mf_te,
        "ard_dd_super_bma": base_te + dd_b_f[di_te, ci_te],
        "ard_dd_huber15": base_te + dd_h_f[di_te, ci_te],
        "ard_dd_svr": base_te + dd_s_f[di_te, ci_te],
        "gp_ard_v2": base_te + dd_gp_f[di_te, ci_te],
        "ard_kease_bma": base_te + dd_ke_f[di_te, ci_te],
        "ard_cc_bma": base_te + cc_b_f[di_te, ci_te],
        "ard_cc_huber15": base_te + cc_h_f[di_te, ci_te],
        "ard_cc_svr": base_te + cc_s_f[di_te, ci_te],
        "ease_cell_lam3": base_te + ea_c3_f[di_te, ci_te],
        "ease_cell_z10": base_te + ea_cz10_f[di_te, ci_te],
        "ease_drug": base_te + ea_d_f[di_te, ci_te],
        "xgb_neighbor_l2": base_te + xg_l2_f,
        "xgb_neighbor_huber": base_te + xg_hb_f,
    }

    # 5. Nested-CV Bi-Level Empirical-Bayes Meta-Stacker (Per-Drug + Per-Cell!)
    print(f"  [Fold {fold}] 5/5 Fitting Nested-CV Bi-Level EB Meta-Stacker ({len(BASE_MODEL_NAMES)} base models)...", flush=True)
    X_oof = np.column_stack([oof_dict[m] for m in BASE_MODEL_NAMES])
    X_te  = np.column_stack([te_dict[m] for m in BASE_MODEL_NAMES])
    w_global, W_drug, W_cell, meta_info = fit_bilevel_eb_stacker_v6(
        X_oof, data.y[train_idx], data.d_idx[train_idx], data.c_idx[train_idx], n_d, n_c, seed=seed + fold,
    )

    p_global_te = X_te @ w_global
    p_drug_eb_te = np.sum(X_te * W_drug[di_te], axis=1)
    p_cell_eb_te = np.sum(X_te * W_cell[ci_te], axis=1)
    g = meta_info["best_gamma_drug"]
    p_bilevel_te = g * p_drug_eb_te + (1.0 - g) * p_cell_eb_te

    pred_df = data.meta.iloc[test_idx].reset_index(drop=True).copy()
    pred_df["pair_id"] = test_idx
    pred_df["fold"] = fold
    pred_df["actual"] = data.y[test_idx]
    for m in BASE_MODEL_NAMES:
        pred_df[f"pred_{m}"] = te_dict[m]
    pred_df["pred_v6_global_stack"] = p_global_te
    pred_df["pred_v6_drug_eb"] = p_drug_eb_te
    pred_df["pred_v6_ensemble"] = p_bilevel_te
    pred_df.to_csv(fold_dir / "test_predictions.csv", index=False)

    torch.save(mf_model.state_dict(), fold_dir / "model_v6_pathgraphmf.pt")
    torch.save(st_ax, fold_dir / "model_v6_diff_biaxial_cnorm.pt")
    torch.save(st_cb, fold_dir / "model_v6_cdae_bal.pt")
    torch.save(st_db, fold_dir / "model_v6_ddae_bal.pt")
    np.save(fold_dir / "ard_pathway_relevance.npy", pathway_rel.astype(np.float32))
    np.save(fold_dir / "eb_per_drug_weights.npy", W_drug.astype(np.float32))
    np.save(fold_dir / "eb_per_cell_weights.npy", W_cell.astype(np.float32))

    if fold == 1:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(test_idx), size=min(48, len(test_idx)), replace=False)
        shap_rows = [
            exact_group_shap_pathgraphmf(
                mf_model, int(data.d_idx[test_idx[s]]), int(data.c_idx[test_idx[s]]),
                df_s, cf_s, data.feature_groups,
            )
            for s in sel
        ]
        pd.DataFrame(shap_rows).to_csv(fold_dir / "group_shap_sample.csv", index=False)

    all_cols = [(m, te_dict[m]) for m in BASE_MODEL_NAMES] + [
        ("v6_global_stack", p_global_te),
        ("v6_drug_eb", p_drug_eb_te),
        ("v6_ensemble", p_bilevel_te),
    ]
    fold_metrics = {name: compute_metrics(data.y[test_idx], col) for name, col in all_cols}
    fold_record = {
        "fold": fold,
        "seconds": round(time.perf_counter() - t0, 1),
        "bilevel_meta_info": meta_info,
        "global_meta_weights": {k: float(v) for k, v in zip(BASE_MODEL_NAMES, w_global)},
        "metrics": fold_metrics,
    }
    (fold_dir / "fold_done.json").write_text(json.dumps(fold_record, indent=2), encoding="utf-8")

    m_gl = fold_metrics["v6_global_stack"]
    m_eb = fold_metrics["v6_ensemble"]
    print(
        f"  [Fold {fold} DONE in {fold_record['seconds']}s | lam_d={meta_info['best_lam_drug']} lam_c={meta_info['best_lam_cell']} g={g:.2f}] "
        f"v6_global: MAE={m_gl['mae']:.4f} RMSE={m_gl['rmse']:.4f} | "
        f"v6_ensemble (BiLevel-EB): MAE={m_eb['mae']:.4f} MSE={m_eb['mse']:.5f} RMSE={m_eb['rmse']:.4f} "
        f"R2={m_eb['r2']:.4f} PCC={m_eb['pcc']:.4f}",
        flush=True,
    )
    return fold_record


# =============================================================================
# 11. COMPARISON TABLE, METRIC FILE MAP & VERIFIED ZIP EXPORT
# =============================================================================

def format_comparison_table(pooled_v6: dict[str, float], mean_v6: dict[str, float]) -> str:
    sep = "-" * 108
    lines = [
        "",
        sep,
        f"{'Model / Benchmark':<34} {'MAE (↓)':>9} {'MSE (↓)':>10} {'RMSE (↓)':>10} {'R2 (↑)':>9} {'PCC (↑)':>9}",
        sep,
    ]
    for name, ref in BASELINE_REFS.items():
        lines.append(
            f"  {name:<32} {ref['mae']:>9.4f} {ref['mse']:>10.5f} {ref['rmse']:>10.4f} "
            f"{ref['r2']:>9.4f} {ref['pcc']:>9.4f}"
        )
    lines.append(sep)
    lines.append(
        f"  {'PathDSP v6 (Pooled OOF)':<32} {pooled_v6['mae']:>9.4f} {pooled_v6['mse']:>10.5f} "
        f"{pooled_v6['rmse']:>10.4f} {pooled_v6['r2']:>9.4f} {pooled_v6['pcc']:>9.4f}"
    )
    lines.append(
        f"  {'PathDSP v6 (Mean of Folds)':<32} {mean_v6['mae']:>9.4f} {mean_v6['mse']:>10.5f} "
        f"{mean_v6['rmse']:>10.4f} {mean_v6['r2']:>9.4f} {mean_v6['pcc']:>9.4f}"
    )
    v5 = BASELINE_REFS["v5_10fold_pooled (prev)"]
    lines.append(
        f"  {'Delta vs PathDSP v5 (Pooled)':<32} {pooled_v6['mae'] - v5['mae']:>+9.4f} "
        f"{pooled_v6['mse'] - v5['mse']:>+10.5f} {pooled_v6['rmse'] - v5['rmse']:>+10.4f} "
        f"{pooled_v6['r2'] - v5['r2']:>+9.4f} {pooled_v6['pcc'] - v5['pcc']:>+9.4f}"
    )
    lines.append(sep)
    lines.append(
        f"  {'Paper Target Thresholds':<32} {'< 0.2400':>9} {'< 0.12250':>10} "
        f"{'< 0.3500':>10} {'> 0.9200':>9} {'> 0.9600':>9}"
    )
    status = [
        "PASS" if pooled_v6["mae"] < 0.24 else "MISS",
        "PASS" if pooled_v6["mse"] < 0.1225 else "MISS",
        "PASS" if pooled_v6["rmse"] < 0.35 else "MISS",
        "PASS" if pooled_v6["r2"] > 0.92 else "MISS",
        "PASS" if pooled_v6["pcc"] > 0.96 else "MISS",
    ]
    lines.append(
        f"  {'Target Status (Pooled)':<32} {status[0]:>9} {status[1]:>10} "
        f"{status[2]:>10} {status[3]:>9} {status[4]:>9}"
    )
    lines.append(sep)
    lines.append("")
    return "\n".join(lines)


def build_metric_location_guide(pooled_v6: dict[str, float], mean_v6: dict[str, float], n_pairs: int, folds_done: int) -> str:
    return "\n".join([
        "================================================================================",
        "PATHDSP v6 — EXACT METRIC VALUES & WHERE EVERY VALUE IS STORED IN outputs_v6.zip",
        "================================================================================",
        f"Evaluated Pairs: {n_pairs:,} across {folds_done} completed fold(s)",
        "",
        "1) EXACT POOLED OUT-OF-FOLD METRICS (Primary Benchmark — row `v6_ensemble`):",
        f"   - MAE      = {pooled_v6['mae']:.6f}   (lower is better)",
        f"   - MSE      = {pooled_v6['mse']:.6f}   (lower is better)",
        f"   - RMSE     = {pooled_v6['rmse']:.6f}   (lower is better)",
        f"   - R2       = {pooled_v6['r2']:.6f}   (higher is better)",
        f"   - PCC      = {pooled_v6['pcc']:.6f}   (higher is better)",
        f"   - Spearman = {pooled_v6['spearman']:.6f}   (higher is better)",
        "",
        "2) EXACT MEAN-OF-FOLDS METRICS (row `v6_ensemble`):",
        f"   - MAE      = {mean_v6['mae']:.6f}",
        f"   - MSE      = {mean_v6['mse']:.6f}",
        f"   - RMSE     = {mean_v6['rmse']:.6f}",
        f"   - R2       = {mean_v6['r2']:.6f}",
        f"   - PCC      = {mean_v6['pcc']:.6f}",
        f"   - Spearman = {mean_v6['spearman']:.6f}",
        "",
        "3) EXACT FILE MAP INSIDE `outputs_v6.zip` (How to Verify Every Number):",
        "   - v6_summary.json             -> Master JSON containing `pooled_v6_ensemble`,",
        "                                    `mean_fold_v6_ensemble`, `gate_vs_v5_10fold_pooled`,",
        "                                    `gate_vs_v4_10fold_pooled`, and `group_shap_summary`.",
        "   - pooled_metrics.csv          -> Pooled OOF MAE/MSE/RMSE/R2/PCC/Spearman for ALL 22",
        "                                    base models, `v6_global_stack`, `v6_drug_eb`, `v6_ensemble`.",
        "   - mean_fold_metrics.csv       -> Mean across folds for every model.",
        "   - std_fold_metrics.csv        -> Standard deviation across folds for every model.",
        "   - fold_metrics.csv            -> Per-fold MAE/MSE/RMSE/R2/PCC for every fold & model.",
        "   - comparison_table.txt        -> Side-by-side table (v1..v5, v6, delta vs v5, Targets).",
        "   - out_of_fold_predictions.csv -> Exact held-out predictions for all 37,732 drug-cell",
        "                                    pairs (`actual` vs `pred_v6_ensemble` & all 22 models).",
        "   - global_group_shap_v6.csv    -> Exact 5-group Shapley attribution (CHEM, DGNet, EXP,",
        "                                    MUT-Net, CNV-Net) preserving full explainability.",
        "   - top_drug_pathways_v6.csv    -> Top 5 cancer pathways per drug from ARD relevance.",
        "   - fold_XX/fold_done.json      -> Per-fold timings, tuned Bi-Level EB params, global weights.",
        "   - fold_XX/model_v6_*.pt       -> Saved v6 checkpoints (artifacts/model.pt untouched).",
        "   - evidence_manifest.json      -> SHA-256 checksums for every file in the ZIP.",
        "================================================================================",
        "",
    ])


def run_cv(
    *,
    output_dir: Path,
    core_zip: Path | None = None,
    author_npz: Path | None = None,
    folds: int = 10,
    only_folds: list[int] | None = None,
    seed: int = 42,
    device: str = "auto",
    epochs_biaxial: int = 340,
    epochs_dae: int = 400,
    epochs_mf: int = 150,
    dae_widths: tuple[int, ...] = (384, 512),
    n_inner: int = 5,
    gp_steps: int = 22,
    resume: bool = True,
    make_zip: bool = True,
) -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available. Switch Colab runtime to GPU or pass --device cpu.")
    if device == "cpu":
        torch.set_num_threads(max(1, min(12, os.cpu_count() or 2)))

    if output_dir.resolve() == ROOT / "artifacts" or (ROOT / "artifacts") in output_dir.resolve().parents:
        raise ValueError("Serving artifacts/ directory is protected; use a separate output directory such as outputs_v6.")
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_gdsc_data(core_zip=core_zip, author_npz=author_npz)
    print(
        f"Loaded GDSC ({data.source_desc}): N={len(data.y):,}, drugs={len(data.drug_ids)}, "
        f"cells={len(data.cell_ids)}, device={device}, xgboost={'yes' if HAS_XGB else 'no'}",
        flush=True,
    )

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(enumerate(kf.split(np.arange(len(data.y))), start=1))
    target_folds = set(only_folds) if only_folds else set(range(1, folds + 1))

    fold_records = []
    for fold, (train_idx, test_idx) in splits:
        if fold not in target_folds:
            continue
        fold_dir = output_dir / f"fold_{fold:02d}"
        done_path = fold_dir / "fold_done.json"
        if resume and done_path.is_file() and (fold_dir / "test_predictions.csv").is_file():
            rec = json.loads(done_path.read_text(encoding="utf-8"))
            m = rec["metrics"]["v6_ensemble"]
            print(
                f"  [Fold {fold}] Resumed completed fold: "
                f"MAE={m['mae']:.4f} MSE={m['mse']:.5f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f} PCC={m['pcc']:.4f}",
                flush=True,
            )
            fold_records.append(rec)
            continue
        rec = run_outer_fold(
            fold, train_idx, test_idx, data,
            device=device, epochs_biaxial=epochs_biaxial, epochs_dae=epochs_dae, epochs_mf=epochs_mf,
            dae_widths=dae_widths, n_inner=n_inner, gp_steps=gp_steps, seed=seed, fold_dir=fold_dir,
        )
        fold_records.append(rec)

    pred_frames = [pd.read_csv(output_dir / f"fold_{r['fold']:02d}" / "test_predictions.csv") for r in fold_records]
    oof_df = pd.concat(pred_frames, ignore_index=True)
    if oof_df["pair_id"].duplicated().any():
        raise ValueError("Duplicate held-out pair_id detected in OOF predictions!")
    oof_df.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)

    model_cols = [(m, f"pred_{m}") for m in BASE_MODEL_NAMES] + [
        ("v6_global_stack", "pred_v6_global_stack"),
        ("v6_drug_eb", "pred_v6_drug_eb"),
        ("v6_ensemble", "pred_v6_ensemble"),
    ]
    fold_rows = []
    for fold_num, grp in oof_df.groupby("fold", sort=True):
        for mname, col in model_cols:
            fold_rows.append({"fold": int(fold_num), "model": mname, **compute_metrics(grp["actual"], grp[col])})
    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(output_dir / "fold_metrics.csv", index=False)

    mean_fold = fold_table.groupby("model")[["mae", "mse", "rmse", "r2", "pcc", "spearman"]].mean()
    std_fold = fold_table.groupby("model")[["mae", "mse", "rmse", "r2", "pcc", "spearman"]].std()
    mean_fold.to_csv(output_dir / "mean_fold_metrics.csv")
    std_fold.to_csv(output_dir / "std_fold_metrics.csv")

    pooled_rows = [
        {"model": mname, **compute_metrics(oof_df["actual"], oof_df[col])}
        for mname, col in model_cols
    ]
    pooled_table = pd.DataFrame(pooled_rows)
    pooled_table.to_csv(output_dir / "pooled_metrics.csv", index=False)

    pooled_v6 = pooled_table.set_index("model").loc["v6_ensemble"].to_dict()
    mean_v6 = mean_fold.loc["v6_ensemble"].to_dict()
    pooled_drug_eb = pooled_table.set_index("model").loc["v6_drug_eb"].to_dict()
    pooled_global = pooled_table.set_index("model").loc["v6_global_stack"].to_dict()

    rel_mats = [np.load(output_dir / f"fold_{r['fold']:02d}" / "ard_pathway_relevance.npy") for r in fold_records]
    mean_rel = np.mean(rel_mats, axis=0)
    d_off = data.drug_features.shape[1]
    cell_feat_names = data.feature_names[d_off:]
    top_pw_rows = []
    for di, dname in enumerate(data.drug_ids):
        top_idx = np.argsort(mean_rel[di])[::-1][:5]
        for rank, fi in enumerate(top_idx, start=1):
            top_pw_rows.append({
                "drug": dname, "rank": rank,
                "pathway_feature": cell_feat_names[int(fi)],
                "mean_abs_correlation": float(mean_rel[di, fi]),
            })
    pd.DataFrame(top_pw_rows).to_csv(output_dir / "top_drug_pathways_v6.csv", index=False)

    shap_path = output_dir / "fold_01" / "group_shap_sample.csv"
    group_shap_summary = []
    if shap_path.is_file():
        sdf = pd.read_csv(shap_path)
        gs = pd.DataFrame({
            "feature_group": sdf.columns,
            "mean_abs_group_shap": [float(sdf[c].abs().mean()) for c in sdf.columns],
            "mean_signed_group_shap": [float(sdf[c].mean()) for c in sdf.columns],
        }).sort_values("mean_abs_group_shap", ascending=False)
        gs.to_csv(output_dir / "global_group_shap_v6.csv", index=False)
        group_shap_summary = gs.to_dict(orient="records")

    table_str = format_comparison_table(pooled_v6, mean_v6)
    guide_str = build_metric_location_guide(pooled_v6, mean_v6, len(oof_df), len(fold_records))
    print(table_str, flush=True)
    print(guide_str, flush=True)
    (output_dir / "comparison_table.txt").write_text(table_str, encoding="utf-8")
    (output_dir / "WHERE_TO_FIND_METRICS.txt").write_text(guide_str, encoding="utf-8")

    gate_vs_v5 = check_regression_gate(pooled_v6, BASELINE_REFS["v5_10fold_pooled (prev)"])
    gate_vs_v4 = check_regression_gate(pooled_v6, BASELINE_REFS["v4_10fold_pooled"])
    summary = {
        "version": "PathDSP-v6",
        "data_source": data.source_desc,
        "data_sha256": data.data_sha256,
        "device": device,
        "folds_completed": len(fold_records),
        "total_folds_configured": folds,
        "full_cv_complete": len(oof_df) == len(data.y),
        "pairs_evaluated": int(len(oof_df)),
        "seed": seed,
        "epochs_biaxial": epochs_biaxial,
        "epochs_dae": epochs_dae,
        "epochs_mf": epochs_mf,
        "dae_widths": list(dae_widths),
        "n_inner": n_inner,
        "gp_steps": gp_steps,
        "base_models": BASE_MODEL_NAMES,
        "pooled_v6_ensemble": pooled_v6,
        "pooled_v6_drug_eb": pooled_drug_eb,
        "pooled_v6_global_stack": pooled_global,
        "mean_fold_v6_ensemble": mean_v6,
        "gate_vs_v5_10fold_pooled": gate_vs_v5,
        "gate_vs_v4_10fold_pooled": gate_vs_v4,
        "baselines_reference": BASELINE_REFS,
        "group_shap_summary": group_shap_summary,
        "safety": "Untouched existing workspace files & artifacts/model.pt. All v6 weights saved inside outputs_v6/.",
    }
    (output_dir / "v6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "sha256": {
            str(p.relative_to(output_dir)).replace("\\", "/"): _sha256_file(p)
            for p in sorted(output_dir.rglob("*"))
            if p.is_file() and p.name != "evidence_manifest.json"
        }
    }
    (output_dir / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if make_zip:
        zip_out = output_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(output_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(output_dir))
        print(f"Exported verified evidence archive: {zip_out}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PathDSP v6 Differential Bi-Axial EASE + Super-ARD + Bi-Level EB")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs_v6")
    parser.add_argument("--core-zip", type=Path, default=None)
    parser.add_argument("--author-npz", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs-biaxial", type=int, default=340)
    parser.add_argument("--epochs-dae", type=int, default=400)
    parser.add_argument("--epochs-mf", type=int, default=150)
    parser.add_argument("--dae-widths", type=int, nargs="+", default=[384, 512])
    parser.add_argument("--n-inner", type=int, default=5)
    parser.add_argument("--gp-steps", type=int, default=22)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    run_cv(
        output_dir=args.output_dir,
        core_zip=args.core_zip,
        author_npz=args.author_npz,
        folds=args.folds,
        only_folds=args.only_folds,
        seed=args.seed,
        device=args.device,
        epochs_biaxial=args.epochs_biaxial,
        epochs_dae=args.epochs_dae,
        epochs_mf=args.epochs_mf,
        dae_widths=tuple(args.dae_widths),
        n_inner=args.n_inner,
        gp_steps=args.gp_steps,
        resume=not args.no_resume,
        make_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
