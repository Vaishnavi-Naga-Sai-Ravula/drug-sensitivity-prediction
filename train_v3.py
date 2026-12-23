"""
train_v3.py — PathDSP v3 Modular Multi-View Pathway-Guided Ensemble
===================================================================

Builds cleanly on top of the existing `pathdsp` package WITHOUT modifying
any existing files or overwriting any existing weights (`artifacts/model.pt`).

Architecture (4 complementary, leak-free, explainable model families):
  1. GatedPathDAE (Cell-view & Drug-view):
       Pathway-gated masked denoising autoencoders conditioned on
       [EXP, MUT-Net, CNV-Net] (Cell view) and [CHEM, DGNet] (Drug view),
       trained with Composite Loss = MSE + SmoothL1 (Laplacian tail) + PCC.
  2. PathGraphMF:
       Modular Dual-Encoder Pathway Bilinear + Interaction MLP
       (plug-in ready for future research papers: swap `drug_bio`/`cell_bio`
       encoders cleanly without breaking CV, stacking, or SHAP).
  3. ARD-DD Multi-Kernel (L2-KRR + Huber-IRLS):
       Per-drug Automatic Relevance Determination (ARD) weighting across
       other drugs + separate EXP / MUT-Net / CNV-Net pathway kernels,
       selected strictly via closed-form training LOOCV, solved with both
       L2 Ridge and Huber-IRLS (for Laplacian residual tails).
  4. ARD-CC Multi-Kernel (L2-KRR + Huber-IRLS):
       Per-cell ARD multi-kernel combining response profiles with CHEM
       (Tanimoto + RBF) and DGNet pathway kernels.

Validation & Anti-Leakage Protocol:
  - Matches PathDSP 10-fold CV & BIOVYRA_benchmark_audit.zip exact splits:
      KFold(n_splits=10, shuffle=True, random_state=42)
  - All biases, scalers, DAE weights, ARD correlations, kernel hyperparameters,
    and meta-stacking weights are fit STRICTLY inside each fold's training set.
  - Outer test fold labels are NEVER accessed during training or weight selection.
  - Every output artifact is SHA-256 hashed in `evidence_manifest.json`.
  - Resumable fold-by-fold (`--resume`) for crash-safe Google Colab GPU runs.

Usage:
  # Full 10-fold GPU run (recommended on Google Colab T4/L4/A100):
  python train_v3.py --device cuda --folds 10 --epochs-dae 500 --epochs-mf 150 --resume

  # Fast local CPU verification (single fold):
  python train_v3.py --device cpu --only-folds 1 --epochs-dae 250 --epochs-mf 60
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
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent

# Optional import from untouched workspace package (works standalone in Colab too)
try:
    from pathdsp.data import build_dataset as _workspace_build_dataset
    HAS_WORKSPACE_PATHDSP = True
except Exception:
    _workspace_build_dataset = None
    HAS_WORKSPACE_PATHDSP = False


# =============================================================================
# 0. DATA LOADING (Uses untouched pathdsp.data locally; standalone zip in Colab)
# =============================================================================

@dataclass
class GDSCData:
    drug_features: np.ndarray        # (n_d, 452) float64
    cell_features: np.ndarray        # (n_c, 579) float64
    d_idx: np.ndarray                # (N,) int64
    c_idx: np.ndarray                # (N,) int64
    y: np.ndarray                    # (N,) float64
    meta: pd.DataFrame               # columns: drug, cell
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
    """Standalone loader identical to pathdsp.data.build_dataset('GDSC')."""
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
        drug_features=drug_f,
        cell_features=cell_f,
        d_idx=target["drug_row"].to_numpy(dtype=np.int64),
        c_idx=target["cell_row"].to_numpy(dtype=np.int64),
        y=target["target"].to_numpy(dtype=np.float64),
        meta=target[["drug", "cell"]].copy(),
        drug_ids=drug_ids,
        cell_ids=cell_ids,
        feature_names=feature_names,
        feature_groups=feature_groups,
        data_sha256=_sha256_file(zip_path),
        source_desc=f"core_zip:{zip_path.name}",
    )


def load_gdsc_data(core_zip: Path | None = None, author_npz: Path | None = None) -> GDSCData:
    """Load GDSC dataset cleanly using untouched pathdsp.data when available."""
    default_zip = core_zip or (ROOT / "app_data" / "pathdsp_core.zip")
    default_npz = author_npz or (ROOT / "app_data" / "author_recipe_inputs.npz")

    if HAS_WORKSPACE_PATHDSP and core_zip is None and (ROOT / "app_data" / "pathdsp_core.zip").is_file():
        bundle = _workspace_build_dataset("GDSC", include_examples=False)
        d_idx = bundle.meta["drug"].map(lambda v: bundle.drug_index[_normalize_id(v)]).to_numpy(dtype=np.int64)
        c_idx = bundle.meta["cell"].map(lambda v: bundle.cell_index[_normalize_id(v)]).to_numpy(dtype=np.int64)
        drug_f = bundle.drug_features.astype(np.float64)
        cell_f = bundle.cell_features.astype(np.float64)
        src = "workspace:pathdsp.data.build_dataset('GDSC')"
        sha = _sha256_file(ROOT / "app_data" / "pathdsp_core.zip")
        return GDSCData(
            drug_features=drug_f,
            cell_features=cell_f,
            d_idx=d_idx,
            c_idx=c_idx,
            y=bundle.y.astype(np.float64),
            meta=bundle.meta[["drug", "cell"]].reset_index(drop=True),
            drug_ids=bundle.drug_ids,
            cell_ids=bundle.cell_ids,
            feature_names=bundle.feature_names,
            feature_groups=bundle.feature_groups,
            data_sha256=sha,
            source_desc=src,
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
        prefix_to_group = {"CHEM": "CHEM", "DGNet": "DGNet", "EXP": "EXP", "MUTNet": "MUT-Net", "CNVNet": "CNV-Net"}
        for i, name in enumerate(feature_names):
            pref = name.split("__", 1)[0]
            g = prefix_to_group.get(pref, pref)
            groups.setdefault(g, []).append(i)
        drug_ids = [""] * drug_f.shape[0]
        cell_ids = [""] * cell_f.shape[0]
        for dr, dn in zip(d_idx, meta["drug"]):
            drug_ids[int(dr)] = str(dn)
        for cr, cn in zip(c_idx, meta["cell"]):
            cell_ids[int(cr)] = str(cn)
        return GDSCData(
            drug_features=drug_f,
            cell_features=cell_f,
            d_idx=d_idx,
            c_idx=c_idx,
            y=y,
            meta=meta,
            drug_ids=drug_ids,
            cell_ids=cell_ids,
            feature_names=feature_names,
            feature_groups=groups,
            data_sha256=_sha256_file(default_npz),
            source_desc=f"author_npz:{default_npz.name}",
        )

    raise FileNotFoundError(
        "Could not find app_data/pathdsp_core.zip or app_data/author_recipe_inputs.npz. "
        "Pass --core-zip /path/to/pathdsp_core.zip."
    )


# =============================================================================
# 1. METRICS & REGRESSION GATE
# =============================================================================

PAPER_TARGETS = {
    "mae": ("<", 0.24),
    "mse": ("<", 0.35 ** 2),   # implied by RMSE < 0.35 (0.1225)
    "rmse": ("<", 0.35),
    "r2": (">", 0.92),
    "pcc": (">", 0.96),
}

BASELINE_REFS = {
    "v1_train_py (80/20)": {"mae": 0.3097, "mse": 0.17613, "rmse": 0.4197, "r2": 0.8800, "pcc": 0.9385},
    "v2_gated_fnn (80/20)": {"mae": 0.3074, "mse": 0.17548, "rmse": 0.4189, "r2": 0.8805, "pcc": 0.9388},
    "codex_10fold_fnn_blend": {"mae": 0.2869, "mse": 0.15016, "rmse": 0.3875, "r2": 0.8964, "pcc": 0.9469},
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
    """Ensure future modifications NEVER regress below our saved best benchmark."""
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


# =============================================================================
# 2. COMPOSITE LOSS: MSE + SmoothL1 (Laplacian MAE) + Pearson Correlation
# =============================================================================

def composite_loss(pred: torch.Tensor, target: torch.Tensor, beta: float = 0.25) -> torch.Tensor:
    p = pred.reshape(-1)
    t = target.reshape(-1)
    l_mse = F.mse_loss(p, t)
    l_l1 = F.smooth_l1_loss(p, t, beta=beta)
    pc = p - p.mean()
    tc = t - t.mean()
    l_pcc = 1.0 - (pc * tc).sum() / torch.sqrt((pc * pc).sum() * (tc * tc).sum() + 1e-8)
    return 0.55 * l_mse + 0.35 * l_l1 + 0.10 * l_pcc


# =============================================================================
# 3. NEURAL FAMILY 1: GatedPathDAE (Cell-view & Drug-view)
# =============================================================================

class GatedPathDAE(nn.Module):
    """Pathway-gated masked denoising autoencoder for drug-cell response matrices.

    Conditions the masked response vector on the entity's biological pathway
    enrichment / chemical fingerprint representation via sigmoid feature gating.
    Fully differentiable and compatible with exact group Shapley attribution.
    """

    def __init__(self, n_items: int, bio_dim: int, hidden: int = 384, dropout: float = 0.35):
        super().__init__()
        self.resp_enc = nn.Sequential(
            nn.Linear(n_items * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.bio_enc = nn.Sequential(
            nn.Linear(bio_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden + hidden // 2, hidden),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden + hidden // 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, n_items),
        )

    def forward(self, r_in: torch.Tensor, m_in: torch.Tensor, bio: torch.Tensor) -> torch.Tensor:
        hr = self.resp_enc(torch.cat([r_in, m_in], dim=1))
        hb = self.bio_enc(bio)
        hr_gated = hr * self.gate(torch.cat([hr, hb], dim=1))
        return self.fusion(torch.cat([hr_gated, hb], dim=1))


# =============================================================================
# 4. NEURAL FAMILY 2: PathGraphMF (Modular Dual-Encoder Bilinear + MLP)
# =============================================================================

class PathGraphMF(nn.Module):
    """Modular Pathway-Conditioned Bilinear + Interaction MLP.

    Designed for extensibility: future papers' encoders (e.g., molecular GNNs,
    gene-expression Transformers, new pathway modules) can replace `drug_bio`
    or `cell_bio` without touching training, CV, stacking, or SHAP code.
    """

    def __init__(
        self,
        n_drugs: int,
        n_cells: int,
        drug_dim: int,
        cell_dim: int,
        emb_dim: int = 64,
        hidden: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.drug_bio = nn.Sequential(
            nn.Linear(drug_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.cell_bio = nn.Sequential(
            nn.Linear(cell_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, emb_dim),
            nn.LayerNorm(emb_dim),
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
            nn.Linear(emb_dim * 4, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self,
        d_i: torch.Tensor,
        c_i: torch.Tensor,
        drug_feat_table: torch.Tensor,
        cell_feat_table: torch.Tensor,
    ) -> torch.Tensor:
        ed = self.drug_bio(drug_feat_table[d_i]) + self.drug_emb(d_i)
        ec = self.cell_bio(cell_feat_table[c_i]) + self.cell_emb(c_i)
        dot = (ed * ec).sum(dim=1, keepdim=True) / math.sqrt(ed.shape[1])
        inter = torch.cat([ed, ec, ed * ec, torch.abs(ed - ec)], dim=1)
        return self.global_bias + self.b_d(d_i) + self.b_c(c_i) + dot + self.mlp(inter)


# =============================================================================
# 5. ANALYTICAL FAMILY 3 & 4: ARD Multi-Kernel KRR + Huber-IRLS (Drug & Cell)
# =============================================================================

def _std_mat(A: np.ndarray) -> np.ndarray:
    m = A.mean(axis=0)
    s = A.std(axis=0)
    s = np.where(s < 1e-8, 1.0, s)
    return (A - m) / s


def _corr_weights(X_mat: np.ndarray, obs: np.ndarray, yi: np.ndarray) -> np.ndarray:
    yc = yi - yi.mean()
    yn = float(np.sqrt(np.sum(yc * yc))) + 1e-12
    Xo = X_mat[obs]
    Xc = Xo - Xo.mean(axis=0)
    denom = np.sqrt(np.sum(Xc * Xc, axis=0)) * yn + 1e-12
    return np.abs((Xc.T @ yc) / denom)


def _fit_loocv_krr(K_full: np.ndarray, obs_idx: np.ndarray, y_obs: np.ndarray, alphas: list[float]):
    """Exact closed-form Leave-One-Out CV via eigendecomposition (zero leakage)."""
    K_oo = K_full[np.ix_(obs_idx, obs_idx)]
    eigvals, Q = np.linalg.eigh(K_oo)
    eigvals = np.maximum(eigvals, 0.0)
    Qty = Q.T @ y_obs
    Q2 = Q * Q
    best_a, best_mse = alphas[0], 1e18
    for a in alphas:
        inv_d = 1.0 / (eigvals + a)
        c = Q @ (inv_d * Qty)
        diag_inv = Q2 @ inv_d
        loo_err = c / np.maximum(diag_inv, 1e-12)
        mse = float(np.mean(loo_err * loo_err))
        if mse < best_mse:
            best_mse = mse
            best_a = a
    w = Q @ ((1.0 / (eigvals + best_a)) * Qty)
    return w, best_a, best_mse


def _fit_huber_irls_krr(
    K_full: np.ndarray, obs_idx: np.ndarray, y_obs: np.ndarray, alpha: float,
    delta: float = 0.35, n_iter: int = 6
) -> np.ndarray:
    """Iteratively Reweighted Least Squares for Huber-loss Kernel Ridge (Laplacian tail)."""
    K_oo = K_full[np.ix_(obs_idx, obs_idx)]
    n = len(obs_idx)
    sample_w = np.ones(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    idx_diag = np.arange(n)
    for _ in range(n_iter):
        A = K_oo.copy()
        A[idx_diag, idx_diag] += alpha / np.maximum(sample_w, 1e-6)
        w = np.linalg.solve(A, y_obs)
        res = np.abs(y_obs - K_oo @ w)
        sample_w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-8))
    return w


def _tanimoto_kernel(B: np.ndarray) -> np.ndarray:
    inter = B @ B.T
    norms = np.sum(B, axis=1)
    union = norms[:, None] + norms[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-8), 0.0)


def fit_ard_drug_kernels(
    R_obs: np.ndarray,
    M: np.ndarray,
    R_fill: np.ndarray,
    X_exp_s: np.ndarray,
    X_mut_s: np.ndarray,
    X_cnv_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-drug ARD Multi-Kernel KRR + Huber-IRLS + pathway relevance matrix."""
    n_d, n_c = R_obs.shape
    alphas = [0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0]
    cfgs = [
        (1.5, 2.5, 0.15, 1.0),
        (2.5, 3.0, 0.20, 1.0),
        (4.0, 4.0, 0.25, 1.0),
        (3.0, 3.0, 0.25, 0.7),
        (3.0, 3.0, 0.25, 1.4),
    ]
    R_krr = np.zeros((n_d, n_c), dtype=np.float64)
    R_hub = np.zeros((n_d, n_c), dtype=np.float64)
    pathway_rel = np.zeros((n_d, X_exp_s.shape[1] + X_mut_s.shape[1] + X_cnv_s.shape[1]), dtype=np.float64)

    for i in range(n_d):
        obs = np.flatnonzero(M[i])
        if len(obs) < 5:
            continue
        yi = R_obs[i, obs]
        prof = np.delete(R_fill, i, axis=0).T
        r_d = _corr_weights(prof, obs, yi)
        r_e = _corr_weights(X_exp_s, obs, yi)
        r_m = _corr_weights(X_mut_s, obs, yi)
        r_c = _corr_weights(X_cnv_s, obs, yi)
        pathway_rel[i] = np.concatenate([r_e, r_m, r_c])

        best_mse, best_w, best_K, best_a = 1e18, None, None, 0.1
        for p_d, p_b, bw, sg in cfgs:
            wd = r_d ** p_d
            wd = wd / (wd.mean() + 1e-8)
            Pw = prof * np.sqrt(wd)[None, :]
            D2 = cdist(Pw, Pw, "sqeuclidean")
            D1 = cdist(Pw, Pw, "cityblock")
            m2 = np.median(D2[D2 > 0]) if np.any(D2 > 0) else 1.0
            m1 = np.median(D1[D1 > 0]) if np.any(D1 > 0) else 1.0
            Kp = (
                0.45 * np.exp(-D2 / (m2 * sg + 1e-8))
                + 0.45 * np.exp(-D1 / (m1 * sg + 1e-8))
                + 0.35 * (Pw @ Pw.T) / Pw.shape[1]
            )

            we = r_e ** p_b; we /= (we.mean() + 1e-8)
            wm = r_m ** p_b; wm /= (wm.mean() + 1e-8)
            wc = r_c ** p_b; wc /= (wc.mean() + 1e-8)
            D2e = cdist(X_exp_s * np.sqrt(we)[None, :], X_exp_s * np.sqrt(we)[None, :], "sqeuclidean")
            D2m = cdist(X_mut_s * np.sqrt(wm)[None, :], X_mut_s * np.sqrt(wm)[None, :], "sqeuclidean")
            D2c = cdist(X_cnv_s * np.sqrt(wc)[None, :], X_cnv_s * np.sqrt(wc)[None, :], "sqeuclidean")
            Kb = (
                0.50 * np.exp(-D2e / (np.median(D2e[D2e > 0]) + 1e-8))
                + 0.30 * np.exp(-D2m / (np.median(D2m[D2m > 0]) + 1e-8))
                + 0.20 * np.exp(-D2c / (np.median(D2c[D2c > 0]) + 1e-8))
            )
            K = Kp + bw * Kb
            w, a, mse = _fit_loocv_krr(K, obs, yi, alphas)
            if mse < best_mse:
                best_mse, best_w, best_K, best_a = mse, w, K, a

        R_krr[i] = best_K[:, obs] @ best_w
        w_hub = _fit_huber_irls_krr(best_K, obs, yi, best_a, delta=0.35, n_iter=6)
        R_hub[i] = best_K[:, obs] @ w_hub

    return R_krr, R_hub, pathway_rel


def fit_ard_cell_kernels(
    R_obs: np.ndarray,
    M: np.ndarray,
    R_fill: np.ndarray,
    X_chem_raw: np.ndarray,
    X_chem_s: np.ndarray,
    X_dg_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell ARD Multi-Kernel KRR + Huber-IRLS (CHEM Tanimoto + RBF + DGNet)."""
    n_d, n_c = R_obs.shape
    alphas = [0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0]
    K_tan = _tanimoto_kernel(X_chem_raw)
    R_krr = np.zeros((n_d, n_c), dtype=np.float64)
    R_hub = np.zeros((n_d, n_c), dtype=np.float64)

    for j in range(n_c):
        obs = np.flatnonzero(M[:, j])
        if len(obs) < 5:
            continue
        yj = R_obs[obs, j]
        prof = np.delete(R_fill, j, axis=1)
        r_c = _corr_weights(prof, obs, yj)
        r_ch = _corr_weights(X_chem_s, obs, yj)
        r_dg = _corr_weights(X_dg_s, obs, yj)

        best_mse, best_w, best_K, best_a = 1e18, None, None, 0.1
        for p_c, p_b, bw in [(1.5, 2.0, 0.15), (3.0, 3.0, 0.25), (4.5, 3.5, 0.30)]:
            wc = r_c ** p_c; wc /= (wc.mean() + 1e-8)
            Pw = prof * np.sqrt(wc)[None, :]
            D2 = cdist(Pw, Pw, "sqeuclidean")
            D1 = cdist(Pw, Pw, "cityblock")
            Kp = (
                0.45 * np.exp(-D2 / (np.median(D2[D2 > 0]) + 1e-8))
                + 0.45 * np.exp(-D1 / (np.median(D1[D1 > 0]) + 1e-8))
                + 0.35 * (Pw @ Pw.T) / Pw.shape[1]
            )
            wch = r_ch ** p_b; wch /= (wch.mean() + 1e-8)
            wdg = r_dg ** p_b; wdg /= (wdg.mean() + 1e-8)
            D2ch = cdist(X_chem_s * np.sqrt(wch)[None, :], X_chem_s * np.sqrt(wch)[None, :], "sqeuclidean")
            D2dg = cdist(X_dg_s * np.sqrt(wdg)[None, :], X_dg_s * np.sqrt(wdg)[None, :], "sqeuclidean")
            Kb = (
                0.25 * K_tan
                + 0.35 * np.exp(-D2ch / (np.median(D2ch[D2ch > 0]) + 1e-8))
                + 0.40 * np.exp(-D2dg / (np.median(D2dg[D2dg > 0]) + 1e-8))
            )
            K = Kp + bw * Kb
            w, a, mse = _fit_loocv_krr(K, obs, yj, alphas)
            if mse < best_mse:
                best_mse, best_w, best_K, best_a = mse, w, K, a

        R_krr[:, j] = best_K[:, obs] @ best_w
        w_hub = _fit_huber_irls_krr(best_K, obs, yj, best_a, delta=0.35, n_iter=6)
        R_hub[:, j] = best_K[:, obs] @ w_hub

    return R_krr, R_hub


# =============================================================================
# 6. TRAINING SUBROUTINES (Strict training-only, GPU-accelerated)
# =============================================================================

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


def train_gated_dae_bag(
    R_obs: np.ndarray,
    M: np.ndarray,
    train_idx: np.ndarray,
    d_idx: np.ndarray,
    c_idx: np.ndarray,
    bio_feat: np.ndarray,
    *,
    view: str,
    device: str,
    n_inner: int = 5,
    epochs: int = 400,
    widths: tuple[int, ...] = (384, 512),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train inner-bagged multi-width GatedPathDAE; returns (R_oof, R_full_pred, first_state)."""
    n_d, n_c = R_obs.shape
    R_oof = np.zeros((n_d, n_c), dtype=np.float64)
    R_full = np.zeros((n_d, n_c), dtype=np.float64)
    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=seed + (101 if view == "cell" else 202))
    Rm = R_obs.astype(np.float32)
    Mfull = M.astype(np.float32)
    B_t = torch.tensor(bio_feat.astype(np.float32), device=device)

    saved_state = None
    total_models = n_inner * len(widths)

    for k, (ifit_r, ival_r) in enumerate(ikf.split(train_idx)):
        ifit, ival = train_idx[ifit_r], train_idx[ival_r]
        Mf = np.zeros((n_d, n_c), dtype=np.float32)
        Mf[d_idx[ifit], c_idx[ifit]] = 1.0
        Mv = np.zeros((n_d, n_c), dtype=np.float32)
        Mv[d_idx[ival], c_idx[ival]] = 1.0

        if view == "cell":
            Rt = torch.tensor(Rm.T, device=device)
            Mft = torch.tensor(Mf.T, device=device)
            Mvt = torch.tensor(Mv.T, device=device)
            Mfullt = torch.tensor(Mfull.T, device=device)
            n_items = n_d
        else:
            Rt = torch.tensor(Rm, device=device)
            Mft = torch.tensor(Mf, device=device)
            Mvt = torch.tensor(Mv, device=device)
            Mfullt = torch.tensor(Mfull, device=device)
            n_items = n_c

        val_sum = np.zeros((n_d, n_c), dtype=np.float64)
        for w_i, hidden in enumerate(widths):
            s = seed + k * 37 + w_i * 1009 + (0 if view == "cell" else 5000)
            torch.manual_seed(s)
            if device.startswith("cuda"):
                torch.cuda.manual_seed_all(s)
            model = GatedPathDAE(n_items, bio_feat.shape[1], hidden=hidden, dropout=0.35).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_v, best_st = 1e9, None
            eval_start = max(1, epochs // 5)
            for ep in range(1, epochs + 1):
                model.train()
                drop = (torch.rand_like(Mft) > 0.25).float()
                m_in = Mft * drop
                pred = model(Rt * m_in, m_in, B_t)
                m_tgt = Mft * (1.0 - drop)
                if m_tgt.sum() < 2:
                    continue
                loss = composite_loss(pred[m_tgt > 0.5], Rt[m_tgt > 0.5], beta=0.25)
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
                        if vr < best_v:
                            best_v = vr
                            best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

            model.load_state_dict(best_st)
            if saved_state is None:
                saved_state = {"hidden": hidden, "state_dict": best_st}
            model.eval()
            with torch.no_grad():
                pv = model(Rt * Mft, Mft, B_t).cpu().numpy()
                pt = model(Rt * Mfullt, Mfullt, B_t).cpu().numpy()
                if view == "cell":
                    pv, pt = pv.T, pt.T
                val_sum += pv / len(widths)
                R_full += pt / total_models

        R_oof[d_idx[ival], c_idx[ival]] = val_sum[d_idx[ival], c_idx[ival]]

    return R_oof, R_full, saved_state


def train_pathgraph_mf_bag(
    data: GDSCData,
    df_s: np.ndarray,
    cf_s: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    device: str,
    n_inner: int = 5,
    epochs: int = 120,
    batch_size: int = 512,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, PathGraphMF]:
    """Train 5-fold inner-bagged PathGraphMF; returns (oof_on_train, pred_on_test, first_model)."""
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    df_t = torch.tensor(df_s.astype(np.float32), device=device)
    cf_t = torch.tensor(cf_s.astype(np.float32), device=device)

    oof_tr = np.zeros(len(train_idx), dtype=np.float64)
    pred_te = np.zeros(len(test_idx), dtype=np.float64)
    ed = torch.tensor(data.d_idx[test_idx], device=device)
    ec = torch.tensor(data.c_idx[test_idx], device=device)

    ikf = KFold(n_splits=n_inner, shuffle=True, random_state=seed + 303)
    first_model = None

    for k, (ifit_r, ival_r) in enumerate(ikf.split(train_idx)):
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

        best_v, best_st = 1e9, None
        eval_start = max(1, epochs // 4)
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(ifit), device=device)
            for start in range(0, len(ifit), batch_size):
                idx = perm[start:start + batch_size]
                out = model(fd[idx], fc[idx], df_t, cf_t)
                loss = composite_loss(out, fy[idx], beta=0.25)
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
                    if vr < best_v:
                        best_v = vr
                        best_st = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            oof_tr[ival_r] = model(vd, vc, df_t, cf_t).squeeze(1).cpu().numpy()
            pred_te += model(ed, ec, df_t, cf_t).squeeze(1).cpu().numpy() / n_inner
        if first_model is None:
            first_model = model.cpu()

    return oof_tr, pred_te, first_model


# =============================================================================
# 7. EXPLAINABILITY: EXACT 5-GROUP SHAPLEY ON PathGraphMF + ARD PATHWAY RANKS
# =============================================================================

def exact_group_shap_pathgraphmf(
    model: PathGraphMF,
    d_i: int,
    c_i: int,
    df_s: np.ndarray,
    cf_s: np.ndarray,
    feature_groups: dict[str, list[int]],
) -> dict[str, float]:
    """Exact 5-group Shapley values (32 coalitions) over CHEM, DGNet, EXP, MUT-Net, CNV-Net."""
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
                local = [x - d_off for x in idxs]
                c_rows[row_i, local] = cf_s[c_i, local]

    with torch.no_grad():
        dt = torch.from_numpy(d_rows)
        ct = torch.from_numpy(c_rows)
        di = torch.full((len(coalitions),), int(d_i), dtype=torch.long)
        ci = torch.full((len(coalitions),), int(c_i), dtype=torch.long)
        # Evaluate using each row's ablated pathway vector directly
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
            with_g = list(coal)
            with_g[j] = 1
            contrib += w * (val_map[tuple(with_g)] - val_map[coal])
        shap_out[name] = contrib
    return shap_out


# =============================================================================
# 8. SINGLE OUTER FOLD EXECUTION (With Inner-CV Leak-Free Stacking!)
# =============================================================================

def run_outer_fold(
    fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    data: GDSCData,
    *,
    device: str,
    epochs_dae: int,
    epochs_mf: int,
    dae_widths: tuple[int, ...],
    seed: int,
    fold_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    fold_dir.mkdir(parents=True, exist_ok=True)
    n_d, n_c = data.drug_features.shape[0], data.cell_features.shape[0]
    d_off = data.drug_features.shape[1]

    # Split biological modalities
    X_chem_raw = data.drug_features[:, data.feature_groups["CHEM"]]
    X_dg_raw   = data.drug_features[:, data.feature_groups["DGNet"]]
    X_exp_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["EXP"]]]
    X_mut_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["MUT-Net"]]]
    X_cnv_raw  = data.cell_features[:, [i - d_off for i in data.feature_groups["CNV-Net"]]]

    X_chem_s, X_dg_s = _std_mat(X_chem_raw), _std_mat(X_dg_raw)
    X_exp_s, X_mut_s, X_cnv_s = _std_mat(X_exp_raw), _std_mat(X_mut_raw), _std_mat(X_cnv_raw)
    df_s = _std_mat(data.drug_features)
    cf_s = _std_mat(data.cell_features)

    # Training-only response matrix & alternating biases (ZERO test access!)
    M = np.zeros((n_d, n_c), dtype=bool)
    Y_tr = np.zeros((n_d, n_c), dtype=np.float64)
    M[data.d_idx[train_idx], data.c_idx[train_idx]] = True
    Y_tr[data.d_idx[train_idx], data.c_idx[train_idx]] = data.y[train_idx]

    mu = float(data.y[train_idx].mean())
    bd, bc = fit_additive_biases(Y_tr, M, mu)
    R_obs = (Y_tr - mu - bd[:, None] - bc[None, :]) * M

    base_tr = mu + bd[data.d_idx[train_idx]] + bc[data.c_idx[train_idx]]
    base_te = mu + bd[data.d_idx[test_idx]] + bc[data.c_idx[test_idx]]

    # 1. GatedPathDAE (Cell-view & Drug-view)
    print(f"  [Fold {fold}] Training GatedPathDAE (Cell + Drug views, {epochs_dae} ep, widths={dae_widths}) on {device}...", flush=True)
    Rc_oof, Rc_tst, st_c = train_gated_dae_bag(
        R_obs, M, train_idx, data.d_idx, data.c_idx, cf_s,
        view="cell", device=device, n_inner=5, epochs=epochs_dae, widths=dae_widths, seed=seed + fold,
    )
    Rd_oof, Rd_tst, st_d = train_gated_dae_bag(
        R_obs, M, train_idx, data.d_idx, data.c_idx, df_s,
        view="drug", device=device, n_inner=5, epochs=epochs_dae, widths=dae_widths, seed=seed + fold,
    )

    p_cdae_te = base_te + Rc_tst[data.d_idx[test_idx], data.c_idx[test_idx]]
    p_ddae_te = base_te + Rd_tst[data.d_idx[test_idx], data.c_idx[test_idx]]

    # 2. PathGraphMF (Modular Dual-Encoder Bilinear + MLP)
    print(f"  [Fold {fold}] Training PathGraphMF (5-fold inner bagged, {epochs_mf} ep) on {device}...", flush=True)
    p_mf_oof, p_mf_te, mf_model = train_pathgraph_mf_bag(
        data, df_s, cf_s, train_idx, test_idx,
        device=device, n_inner=5, epochs=epochs_mf, seed=seed + fold,
    )

    # 3. Clean DAE-filled matrix (training-only!) -> ARD-DD & ARD-CC Multi-Kernel (L2 + Huber-IRLS)
    # Also run a clean inner-validation split (90/10 of train_idx) to learn unbiased meta-weights!
    print(f"  [Fold {fold}] Fitting ARD Multi-Kernel KRR + Huber-IRLS (inner meta-calibration + full fold)...", flush=True)
    in_fit_rel, in_val_rel = train_test_split(np.arange(len(train_idx)), test_size=0.12, random_state=seed + fold * 13)
    in_fit_idx = train_idx[in_fit_rel]
    in_val_idx = train_idx[in_val_rel]

    M_in = np.zeros((n_d, n_c), dtype=bool)
    Y_in = np.zeros((n_d, n_c), dtype=np.float64)
    M_in[data.d_idx[in_fit_idx], data.c_idx[in_fit_idx]] = True
    Y_in[data.d_idx[in_fit_idx], data.c_idx[in_fit_idx]] = data.y[in_fit_idx]
    mu_in = float(data.y[in_fit_idx].mean())
    bd_in, bc_in = fit_additive_biases(Y_in, M_in, mu_in)
    R_in_obs = (Y_in - mu_in - bd_in[:, None] - bc_in[None, :]) * M_in
    # Use inner OOF DAE predictions for filling missing entries on inner split (zero leakage into in_val!)
    R_in_fill = np.where(M_in, R_in_obs, 0.55 * Rc_oof + 0.45 * Rd_oof)
    R_dd_in_krr, R_dd_in_hub, _ = fit_ard_drug_kernels(R_in_obs, M_in, R_in_fill, X_exp_s, X_mut_s, X_cnv_s)
    R_cc_in_krr, R_cc_in_hub = fit_ard_cell_kernels(R_in_obs, M_in, R_in_fill, X_chem_raw, X_chem_s, X_dg_s)

    base_iv = mu_in + bd_in[data.d_idx[in_val_idx]] + bc_in[data.c_idx[in_val_idx]]
    iv_cdae = base_tr[in_val_rel] + Rc_oof[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]
    iv_ddae = base_tr[in_val_rel] + Rd_oof[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]
    iv_mf   = p_mf_oof[in_val_rel]
    iv_dd_k = base_iv + R_dd_in_krr[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]
    iv_dd_h = base_iv + R_dd_in_hub[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]
    iv_cc_k = base_iv + R_cc_in_krr[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]
    iv_cc_h = base_iv + R_cc_in_hub[data.d_idx[in_val_idx], data.c_idx[in_val_idx]]

    # Fit convex stacking weights STRICTLY on inner validation fold `in_val_idx`!
    X_meta = np.column_stack([iv_cdae, iv_ddae, iv_mf, iv_dd_k, iv_dd_h, iv_cc_k, iv_cc_h])
    y_meta = data.y[in_val_idx]

    def meta_obj(w):
        p = X_meta @ w
        mse = np.mean((y_meta - p) ** 2)
        mae = np.mean(np.abs(y_meta - p))
        return 0.75 * mse + 0.25 * mae

    res = minimize(
        meta_obj,
        x0=np.array([0.20, 0.12, 0.08, 0.22, 0.22, 0.08, 0.08]),
        bounds=[(0.0, 1.0)] * 7,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_meta = res.x

    # Now fit full-training-fold ARD-DD & ARD-CC (using full train_idx, ZERO test access!)
    R_fill_full = np.where(M, R_obs, 0.55 * Rc_tst + 0.45 * Rd_tst)
    R_dd_krr, R_dd_hub, pathway_rel = fit_ard_drug_kernels(R_obs, M, R_fill_full, X_exp_s, X_mut_s, X_cnv_s)
    R_cc_krr, R_cc_hub = fit_ard_cell_kernels(R_obs, M, R_fill_full, X_chem_raw, X_chem_s, X_dg_s)

    p_dd_k_te = base_te + R_dd_krr[data.d_idx[test_idx], data.c_idx[test_idx]]
    p_dd_h_te = base_te + R_dd_hub[data.d_idx[test_idx], data.c_idx[test_idx]]
    p_cc_k_te = base_te + R_cc_krr[data.d_idx[test_idx], data.c_idx[test_idx]]
    p_cc_h_te = base_te + R_cc_hub[data.d_idx[test_idx], data.c_idx[test_idx]]

    P_te = np.column_stack([p_cdae_te, p_ddae_te, p_mf_te, p_dd_k_te, p_dd_h_te, p_cc_k_te, p_cc_h_te])
    p_ens_te = P_te @ w_meta

    # Save fold predictions & checkpoints (never touches artifacts/model.pt!)
    pred_df = data.meta.iloc[test_idx].reset_index(drop=True).copy()
    pred_df["pair_id"] = test_idx
    pred_df["fold"] = fold
    pred_df["actual"] = data.y[test_idx]
    pred_df["pred_cdae"] = p_cdae_te
    pred_df["pred_ddae"] = p_ddae_te
    pred_df["pred_pathgraphmf"] = p_mf_te
    pred_df["pred_ard_dd_krr"] = p_dd_k_te
    pred_df["pred_ard_dd_huber"] = p_dd_h_te
    pred_df["pred_ard_cc_krr"] = p_cc_k_te
    pred_df["pred_ard_cc_huber"] = p_cc_h_te
    pred_df["pred_v3_ensemble"] = p_ens_te
    pred_df.to_csv(fold_dir / "test_predictions.csv", index=False)

    # Save weights cleanly under fold_dir
    torch.save(mf_model.state_dict(), fold_dir / "model_v3_pathgraphmf.pt")
    torch.save(st_c, fold_dir / "model_v3_cdae.pt")
    torch.save(st_d, fold_dir / "model_v3_ddae.pt")
    np.save(fold_dir / "ard_pathway_relevance.npy", pathway_rel.astype(np.float32))

    # Compute exact 5-group SHAP on Fold 1 sample for explainability audit
    if fold == 1:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(test_idx), size=min(48, len(test_idx)), replace=False)
        shap_rows = [
            exact_group_shap_pathgraphmf(
                mf_model,
                int(data.d_idx[test_idx[s]]),
                int(data.c_idx[test_idx[s]]),
                df_s,
                cf_s,
                data.feature_groups,
            )
            for s in sel
        ]
        shap_df = pd.DataFrame(shap_rows)
        shap_df.to_csv(fold_dir / "group_shap_sample.csv", index=False)

    fold_metrics = {
        name: compute_metrics(data.y[test_idx], col)
        for name, col in [
            ("cdae", p_cdae_te),
            ("ddae", p_ddae_te),
            ("pathgraphmf", p_mf_te),
            ("ard_dd_krr", p_dd_k_te),
            ("ard_dd_huber", p_dd_h_te),
            ("ard_cc_krr", p_cc_k_te),
            ("ard_cc_huber", p_cc_h_te),
            ("v3_ensemble", p_ens_te),
        ]
    }
    meta_names = ["cdae", "ddae", "pathgraphmf", "ard_dd_krr", "ard_dd_huber", "ard_cc_krr", "ard_cc_huber"]
    fold_record = {
        "fold": fold,
        "seconds": round(time.perf_counter() - t0, 1),
        "meta_weights": {k: float(v) for k, v in zip(meta_names, w_meta)},
        "metrics": fold_metrics,
    }
    (fold_dir / "fold_done.json").write_text(json.dumps(fold_record, indent=2), encoding="utf-8")
    m_ens = fold_metrics["v3_ensemble"]
    print(
        f"  [Fold {fold} DONE in {fold_record['seconds']}s] v3_ensemble: "
        f"MAE={m_ens['mae']:.4f} | MSE={m_ens['mse']:.5f} | RMSE={m_ens['rmse']:.4f} | "
        f"R2={m_ens['r2']:.4f} | PCC={m_ens['pcc']:.4f}",
        flush=True,
    )
    return fold_record


# =============================================================================
# 9. AGGREGATION, COMPARISON TABLE, EXPLAINABILITY & ZIP EXPORT
# =============================================================================

def format_comparison_table(pooled_v3: dict[str, float], mean_fold_v3: dict[str, float]) -> str:
    sep = "-" * 102
    lines = [
        "",
        sep,
        f"{'Model / Benchmark':<32} {'MAE (↓)':>9} {'MSE (↓)':>10} {'RMSE (↓)':>10} {'R2 (↑)':>9} {'PCC (↑)':>9}",
        sep,
    ]
    for name, ref in BASELINE_REFS.items():
        lines.append(
            f"  {name:<30} {ref['mae']:>9.4f} {ref['mse']:>10.5f} {ref['rmse']:>10.4f} "
            f"{ref['r2']:>9.4f} {ref['pcc']:>9.4f}"
        )
    lines.append(sep)
    lines.append(
        f"  {'PathDSP v3 (Pooled OOF)':<30} {pooled_v3['mae']:>9.4f} {pooled_v3['mse']:>10.5f} "
        f"{pooled_v3['rmse']:>10.4f} {pooled_v3['r2']:>9.4f} {pooled_v3['pcc']:>9.4f}"
    )
    lines.append(
        f"  {'PathDSP v3 (Mean of Folds)':<30} {mean_fold_v3['mae']:>9.4f} {mean_fold_v3['mse']:>10.5f} "
        f"{mean_fold_v3['rmse']:>10.4f} {mean_fold_v3['r2']:>9.4f} {mean_fold_v3['pcc']:>9.4f}"
    )
    lines.append(sep)
    lines.append(
        f"  {'Paper Target Thresholds':<30} {'< 0.2400':>9} {'< 0.12250':>10} "
        f"{'< 0.3500':>10} {'> 0.9200':>9} {'> 0.9600':>9}"
    )
    status = [
        "PASS" if pooled_v3["mae"] < 0.24 else "MISS",
        "PASS" if pooled_v3["mse"] < 0.1225 else "MISS",
        "PASS" if pooled_v3["rmse"] < 0.35 else "MISS",
        "PASS" if pooled_v3["r2"] > 0.92 else "MISS",
        "PASS" if pooled_v3["pcc"] > 0.96 else "MISS",
    ]
    lines.append(
        f"  {'Target Status (Pooled)':<30} {status[0]:>9} {status[1]:>10} "
        f"{status[2]:>10} {status[3]:>9} {status[4]:>9}"
    )
    lines.append(sep)
    lines.append("")
    return "\n".join(lines)


def run_cv(
    *,
    output_dir: Path,
    core_zip: Path | None = None,
    author_npz: Path | None = None,
    folds: int = 10,
    only_folds: list[int] | None = None,
    seed: int = 42,
    device: str = "auto",
    epochs_dae: int = 450,
    epochs_mf: int = 140,
    dae_widths: tuple[int, ...] = (384, 512),
    resume: bool = True,
    make_zip: bool = True,
) -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available. Switch Colab runtime to GPU or pass --device cpu.")
    if device == "cpu":
        torch.set_num_threads(max(1, min(12, os.cpu_count() or 2)))

    # Protect serving artifacts
    if output_dir.resolve() == ROOT / "artifacts" or (ROOT / "artifacts") in output_dir.resolve().parents:
        raise ValueError("Serving artifacts/ directory is protected; use a separate output directory such as outputs_v3.")
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_gdsc_data(core_zip=core_zip, author_npz=author_npz)
    print(f"Loaded GDSC ({data.source_desc}): N={len(data.y):,}, drugs={len(data.drug_ids)}, cells={len(data.cell_ids)}, device={device}", flush=True)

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
            m = rec["metrics"]["v3_ensemble"]
            print(f"  [Fold {fold}] Resumed completed fold: MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f} PCC={m['pcc']:.4f}", flush=True)
            fold_records.append(rec)
            continue
        rec = run_outer_fold(
            fold, train_idx, test_idx, data,
            device=device, epochs_dae=epochs_dae, epochs_mf=epochs_mf,
            dae_widths=dae_widths, seed=seed, fold_dir=fold_dir,
        )
        fold_records.append(rec)

    # Aggregate predictions & metrics
    pred_frames = [pd.read_csv(output_dir / f"fold_{r['fold']:02d}" / "test_predictions.csv") for r in fold_records]
    oof_df = pd.concat(pred_frames, ignore_index=True)
    if oof_df["pair_id"].duplicated().any():
        raise ValueError("Duplicate held-out pair_id detected in OOF predictions!")
    oof_df.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)

    # Fold metrics table
    model_cols = [
        ("cdae", "pred_cdae"),
        ("ddae", "pred_ddae"),
        ("pathgraphmf", "pred_pathgraphmf"),
        ("ard_dd_krr", "pred_ard_dd_krr"),
        ("ard_dd_huber", "pred_ard_dd_huber"),
        ("ard_cc_krr", "pred_ard_cc_krr"),
        ("ard_cc_huber", "pred_ard_cc_huber"),
        ("v3_ensemble", "pred_v3_ensemble"),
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

    pooled_rows = []
    for mname, col in model_cols:
        pooled_rows.append({"model": mname, **compute_metrics(oof_df["actual"], oof_df[col])})
    pooled_table = pd.DataFrame(pooled_rows)
    pooled_table.to_csv(output_dir / "pooled_metrics.csv", index=False)

    pooled_v3 = pooled_table.set_index("model").loc["v3_ensemble"].to_dict()
    mean_v3 = mean_fold.loc["v3_ensemble"].to_dict()

    # Explainability summaries: ARD top cancer pathways per drug + exact 5-group SHAP
    rel_mats = [np.load(output_dir / f"fold_{r['fold']:02d}" / "ard_pathway_relevance.npy") for r in fold_records]
    mean_rel = np.mean(rel_mats, axis=0)
    d_off = data.drug_features.shape[1]
    cell_feat_names = data.feature_names[d_off:]
    top_pw_rows = []
    for di, dname in enumerate(data.drug_ids):
        top_idx = np.argsort(mean_rel[di])[::-1][:5]
        for rank, fi in enumerate(top_idx, start=1):
            top_pw_rows.append({
                "drug": dname,
                "rank": rank,
                "pathway_feature": cell_feat_names[int(fi)],
                "mean_abs_correlation": float(mean_rel[di, fi]),
            })
    pd.DataFrame(top_pw_rows).to_csv(output_dir / "top_drug_pathways_v3.csv", index=False)

    shap_path = output_dir / "fold_01" / "group_shap_sample.csv"
    group_shap_summary = {}
    if shap_path.is_file():
        sdf = pd.read_csv(shap_path)
        gs = pd.DataFrame({
            "feature_group": sdf.columns,
            "mean_abs_group_shap": [float(sdf[c].abs().mean()) for c in sdf.columns],
            "mean_signed_group_shap": [float(sdf[c].mean()) for c in sdf.columns],
        }).sort_values("mean_abs_group_shap", ascending=False)
        gs.to_csv(output_dir / "global_group_shap_v3.csv", index=False)
        group_shap_summary = gs.to_dict(orient="records")

    table_str = format_comparison_table(pooled_v3, mean_v3)
    print(table_str, flush=True)
    (output_dir / "comparison_table.txt").write_text(table_str, encoding="utf-8")

    gate_vs_codex = check_regression_gate(pooled_v3, BASELINE_REFS["codex_10fold_fnn_blend"])
    summary = {
        "version": "PathDSP-v3",
        "data_source": data.source_desc,
        "data_sha256": data.data_sha256,
        "device": device,
        "folds_completed": len(fold_records),
        "total_folds_configured": folds,
        "full_cv_complete": len(oof_df) == len(data.y),
        "pairs_evaluated": int(len(oof_df)),
        "seed": seed,
        "epochs_dae": epochs_dae,
        "epochs_mf": epochs_mf,
        "dae_widths": list(dae_widths),
        "pooled_v3_ensemble": pooled_v3,
        "mean_fold_v3_ensemble": mean_v3,
        "gate_vs_codex_10fold_blend": gate_vs_codex,
        "baselines_reference": BASELINE_REFS,
        "group_shap_summary": group_shap_summary,
        "safety": "Untouched existing workspace files & artifacts/model.pt. All v3 weights saved inside outputs_v3/.",
    }
    (output_dir / "v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # SHA-256 manifest for reproducible verification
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
    parser = argparse.ArgumentParser(description="PathDSP v3 Modular Multi-View Pathway-Guided Ensemble")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs_v3")
    parser.add_argument("--core-zip", type=Path, default=None)
    parser.add_argument("--author-npz", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs-dae", type=int, default=450)
    parser.add_argument("--epochs-mf", type=int, default=140)
    parser.add_argument("--dae-widths", type=int, nargs="+", default=[384, 512])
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
        epochs_dae=args.epochs_dae,
        epochs_mf=args.epochs_mf,
        dae_widths=tuple(args.dae_widths),
        resume=not args.no_resume,
        make_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
