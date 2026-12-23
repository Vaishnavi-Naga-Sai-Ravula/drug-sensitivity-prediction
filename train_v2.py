"""
train_v2.py — Enhanced PathDSP training pipeline (v2)
=====================================================

Builds **on top of** the existing pathdsp package without modifying any
existing files.  All improvements are modular and importable.

Key enhancements over train.py / model.py baseline:
  1. Composite loss: SmoothL1 + differentiable Pearson-correlation loss
  2. Multi-head feature gating (per-modality soft attention)
  3. Cosine-annealing LR schedule with warm restarts
  4. Extended training window (120 epochs, patience 15)
  5. Multi-seed ensemble (3 seeds, averaged predictions)
  6. Gradient-norm clipping (replaces value clipping)

New weights are saved to  outputs_v2/model_v2.pt  — existing
artifacts/model.pt is NEVER overwritten.

Usage:
    python train_v2.py
    python train_v2.py --seeds 3 --epochs 120 --patience 15
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Import from existing pathdsp package (UNTOUCHED) ──────────────────────
from pathdsp.data import build_dataset
from pathdsp.model import (
    PathDSPFNN,
    standardize_fit,
    standardize_transform,
    predict_scaled,
    regression_metrics,
    split_indices,
)
from pathdsp.explain import exact_group_shap

ROOT = Path(__file__).resolve().parent


# ═══════════════════════════════════════════════════════════════════════════
# 1.  COMPOSITE LOSS:  SmoothL1 + Pearson Correlation Loss
# ═══════════════════════════════════════════════════════════════════════════

def pearson_correlation_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Differentiable 1 − Pearson correlation coefficient.

    Returns a loss in [0, 2] where 0 means perfect positive correlation.
    Gradient-safe: adds a tiny epsilon to avoid division by zero on
    constant batches.
    """
    pred = predictions.squeeze()
    tgt = targets.squeeze()
    pred_centered = pred - pred.mean()
    tgt_centered = tgt - tgt.mean()
    numerator = (pred_centered * tgt_centered).sum()
    denominator = torch.sqrt(
        (pred_centered ** 2).sum() * (tgt_centered ** 2).sum() + 1e-8
    )
    return 1.0 - numerator / denominator


class CompositeLoss(nn.Module):
    """α · SmoothL1(ŷ, y) + β · (1 − PCC(ŷ, y)).

    - SmoothL1 targets MAE / RMSE directly (linear near 0, quadratic for
      large errors).
    - Pearson loss explicitly optimizes the PCC benchmark metric.
    """

    def __init__(self, alpha: float = 0.7, beta: float = 0.3,
                 smooth_l1_beta: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth_l1_beta = smooth_l1_beta

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        smooth_l1 = F.smooth_l1_loss(predictions, targets,
                                     beta=self.smooth_l1_beta)
        pcc_loss = pearson_correlation_loss(predictions, targets)
        return self.alpha * smooth_l1 + self.beta * pcc_loss


# ═══════════════════════════════════════════════════════════════════════════
# 2.  ENHANCED ARCHITECTURE:  Feature Gating + Deeper FNN
# ═══════════════════════════════════════════════════════════════════════════

class FeatureGate(nn.Module):
    """Soft attention gate for a single feature group.

    Given a group of k features, learns a k-dim sigmoid mask that scales
    each feature's contribution.  Preserves SHAP interpretability: the gate
    values multiply inputs before the main network.
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(n_features, max(n_features // 4, 16)),
            nn.ELU(),
            nn.Linear(max(n_features // 4, 16), n_features),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class GatedPathDSPFNN(nn.Module):
    """PathDSP FNN with per-modality feature gating and optional cross-
    modality interaction.

    Architecture:
        Input → [Per-group gates] → Concat → FC trunk → Output

    The trunk mirrors the original PathDSP architecture (1000→800→500→100→1)
    but uses slightly higher dropout (0.15) and adds a BatchNorm after the
    first hidden layer for training stability.

    Parameters
    ----------
    n_inputs : int
        Total feature count (1031 for standard PathDSP).
    feature_groups : dict[str, list[int]]
        Mapping from group name to column indices (e.g., {"CHEM": [0..255]}).
    dropout : float
        Dropout probability (default 0.15).
    """

    def __init__(self, n_inputs: int, feature_groups: dict[str, list[int]],
                 dropout: float = 0.15):
        super().__init__()
        self.n_inputs = n_inputs
        self.feature_groups = feature_groups

        # Per-modality gates
        self.gates = nn.ModuleDict()
        for name, indices in feature_groups.items():
            safe_name = name.replace("-", "_")
            self.gates[safe_name] = FeatureGate(len(indices))
        self._group_keys = list(feature_groups.keys())
        self._safe_keys = [k.replace("-", "_") for k in self._group_keys]
        self._group_indices = [feature_groups[k] for k in self._group_keys]

        # Cross-modality interaction: lightweight bilinear-style mixing
        # between drug features (CHEM + DGNet) and cell features (EXP + MUT + CNV)
        drug_groups = [k for k in self._group_keys if k in ("CHEM", "DGNet")]
        cell_groups = [k for k in self._group_keys
                       if k in ("EXP", "MUT-Net", "CNV-Net")]
        self._drug_indices = []
        self._cell_indices = []
        for k in drug_groups:
            self._drug_indices.extend(feature_groups[k])
        for k in cell_groups:
            self._cell_indices.extend(feature_groups[k])

        drug_dim = len(self._drug_indices)
        cell_dim = len(self._cell_indices)
        interaction_dim = 64
        self.drug_proj = nn.Linear(drug_dim, interaction_dim)
        self.cell_proj = nn.Linear(cell_dim, interaction_dim)

        # Main trunk: gated features + interaction features
        trunk_input = n_inputs + interaction_dim

        self.trunk = nn.Sequential(
            nn.Linear(trunk_input, 1024),
            nn.BatchNorm1d(1024),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Linear(1024, 800),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Linear(800, 512),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 128),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply per-group gating
        gated_parts = []
        full_gated = x.clone()
        for safe_key, indices in zip(self._safe_keys, self._group_indices):
            idx = torch.tensor(indices, device=x.device, dtype=torch.long)
            group_input = x[:, idx]
            group_output = self.gates[safe_key](group_input)
            full_gated[:, idx] = group_output
            gated_parts.append(group_output)

        # Cross-modality interaction
        drug_idx = torch.tensor(self._drug_indices, device=x.device,
                                dtype=torch.long)
        cell_idx = torch.tensor(self._cell_indices, device=x.device,
                                dtype=torch.long)
        drug_emb = self.drug_proj(full_gated[:, drug_idx])
        cell_emb = self.cell_proj(full_gated[:, cell_idx])
        interaction = drug_emb * cell_emb  # element-wise bilinear

        # Concatenate gated features + interaction
        combined = torch.cat([full_gated, interaction], dim=1)
        return self.trunk(combined)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  ENHANCED TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def _init_weights_v2(model: nn.Module) -> None:
    """Kaiming initialization with positive bias for ELU layers."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, nonlinearity="linear")
            nn.init.constant_(module.bias, 0.01)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0.0)


def _fit_network_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    feature_groups: dict[str, list[int]],
    *,
    max_epochs: int = 120,
    batch_size: int = 256,
    patience: int = 15,
    learning_rate: float = 0.0003,
    weight_decay: float = 1e-4,
    seed: int = 42,
    loss_alpha: float = 0.7,
    loss_beta: float = 0.3,
    progress=None,
) -> tuple[GatedPathDSPFNN, list[dict[str, float]]]:
    """Enhanced training loop with composite loss and LR scheduling."""

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    n_inputs = X_train.shape[1]
    model = GatedPathDSPFNN(n_inputs, feature_groups, dropout=0.15)
    _init_weights_v2(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    criterion = CompositeLoss(alpha=loss_alpha, beta=loss_beta)

    train_set = torch.utils.data.TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.reshape(-1, 1)),
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=0
    )
    Xv = torch.from_numpy(X_valid)
    yv = torch.from_numpy(y_valid.reshape(-1, 1))

    best_state = copy.deepcopy(model.state_dict())
    best_loss = math.inf
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0.0
        count = 0

        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = criterion(prediction, yb)
            loss.backward()
            # Gradient NORM clipping (smoother than value clipping)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
            count += len(xb)

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv)
            val_composite = criterion(val_pred, yv).item()
            # Also track RMSE for comparison with v1
            val_rmse = float(torch.sqrt(F.mse_loss(val_pred, yv)).item())

        train_loss = total_loss / max(count, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": float(epoch + 1),
            "train_loss": train_loss,
            "valid_composite_loss": val_composite,
            "valid_rmse": val_rmse,
            "learning_rate": current_lr,
        })

        if progress is not None:
            progress(epoch + 1, max_epochs, train_loss, val_rmse)

        if val_composite < best_loss - 1e-5:
            best_loss = val_composite
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_v2(model: GatedPathDSPFNN, X_scaled: np.ndarray,
               batch_size: int = 4096) -> np.ndarray:
    """Inference with the gated model (mirrors predict_scaled API)."""
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_scaled), batch_size):
            chunk = torch.from_numpy(
                np.asarray(X_scaled[start:start + batch_size],
                           dtype=np.float32)
            )
            predictions.append(model(chunk).squeeze(1).cpu().numpy())
    return (np.concatenate(predictions) if predictions
            else np.empty(0, dtype=np.float32))


# ═══════════════════════════════════════════════════════════════════════════
# 4.  MULTI-SEED ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════

def ensemble_train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    feature_groups: dict[str, list[int]],
    *,
    test_size: float = 0.2,
    split_mode: str = "pair",
    max_epochs: int = 120,
    patience: int = 15,
    seeds: list[int] | None = None,
    learning_rate: float = 0.0003,
    loss_alpha: float = 0.7,
    loss_beta: float = 0.3,
    progress=None,
) -> dict:
    """Train multiple models with different seeds and ensemble predictions."""

    if seeds is None:
        seeds = [42, 137, 2026]

    from sklearn.model_selection import train_test_split

    # Use first seed for the data split (consistent across ensemble members)
    train_idx, test_idx = split_indices(meta, test_size, seeds[0], split_mode)
    inner_train_idx, valid_idx = train_test_split(
        train_idx, test_size=0.1, random_state=seeds[0], shuffle=True
    )

    # Fit scaler on inner training set only (no leakage)
    medians, means, scales = standardize_fit(X[inner_train_idx])
    X_scaled = standardize_transform(X, medians, means, scales)

    models = []
    all_histories = []

    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"  Ensemble member {i+1}/{len(seeds)}  (seed={seed})")
        print(f"{'='*60}")

        def _progress(epoch, total, train_loss, val_rmse):
            if epoch % 5 == 0 or epoch == total:
                print(f"  [seed={seed}] Epoch {epoch:3d}/{total}  "
                      f"train_loss={train_loss:.4f}  val_rmse={val_rmse:.4f}")

        model, history = _fit_network_v2(
            X_scaled[inner_train_idx],
            y[inner_train_idx],
            X_scaled[valid_idx],
            y[valid_idx],
            feature_groups,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            seed=seed,
            loss_alpha=loss_alpha,
            loss_beta=loss_beta,
            progress=_progress,
        )
        models.append(model)
        all_histories.append(history)
        print(f"  [seed={seed}] Done — {len(history)} epochs")

    # Ensemble prediction: average across all models
    ensemble_preds = np.zeros(len(test_idx), dtype=np.float64)
    individual_preds = []
    for model in models:
        pred = predict_v2(model, X_scaled[test_idx])
        individual_preds.append(pred)
        ensemble_preds += pred
    ensemble_preds /= len(models)
    ensemble_preds = ensemble_preds.astype(np.float32)

    # Compute metrics for ensemble and individual models
    threshold = float(np.median(y[train_idx]))
    ensemble_metrics = regression_metrics(y[test_idx], ensemble_preds,
                                          threshold)

    individual_metrics = []
    for i, pred in enumerate(individual_preds):
        m = regression_metrics(y[test_idx], pred, threshold)
        m["seed"] = seeds[i]
        individual_metrics.append(m)

    # Build predictions DataFrame
    predictions = meta.iloc[test_idx].reset_index(drop=True).copy()
    predictions["actual_neglog10_ic50"] = y[test_idx]
    predictions["predicted_neglog10_ic50"] = ensemble_preds
    predictions["absolute_error"] = np.abs(y[test_idx] - ensemble_preds)
    predictions["actual_ic50_uM"] = np.power(
        10.0, -np.clip(y[test_idx], -20, 20)
    )
    predictions["predicted_ic50_uM"] = np.power(
        10.0, -np.clip(ensemble_preds, -20, 20)
    )

    return {
        "models": models,
        "histories": all_histories,
        "medians": medians,
        "means": means,
        "scales": scales,
        "X_scaled": X_scaled,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "threshold": threshold,
        "predictions": predictions,
        "metrics": ensemble_metrics,
        "individual_metrics": individual_metrics,
        "individual_predictions": individual_preds,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 5.  EXPLAINABILITY BRIDGE  (reuses existing pathdsp.explain)
# ═══════════════════════════════════════════════════════════════════════════

def compute_group_shap_v2(
    model: GatedPathDSPFNN,
    X_scaled: np.ndarray,
    groups: dict[str, list[int]],
    sample_count: int = 64,
) -> pd.DataFrame:
    """Group SHAP using the existing exact_group_shap implementation.

    The gated model is an nn.Module, so the existing exact_group_shap
    (which calls model(x) in forward-pass mode) works unchanged.
    """
    rng = np.random.default_rng(42)
    n = min(sample_count, len(X_scaled))
    selected = rng.choice(len(X_scaled), size=n, replace=False)
    rows = [exact_group_shap(model, X_scaled[i], groups) for i in selected]
    frame = pd.DataFrame(rows)
    summary = pd.DataFrame({
        "feature_group": frame.columns,
        "mean_absolute_group_shap": [
            float(frame[c].abs().mean()) for c in frame.columns
        ],
        "mean_signed_group_shap": [
            float(frame[c].mean()) for c in frame.columns
        ],
    }).sort_values("mean_absolute_group_shap", ascending=False)
    return summary


# ═══════════════════════════════════════════════════════════════════════════
# 6.  COMPARISON TABLE  &  MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def print_comparison_table(
    old_metrics: dict,
    new_metrics: dict,
    individual_metrics: list[dict],
) -> str:
    """Print a side-by-side comparison: Old vs New vs Paper Targets."""

    paper_targets = {
        "mae_neglog10_ic50": ("< 0.24", 0.24),
        "rmse_neglog10_ic50": ("< 0.35", 0.35),
        "r2": ("> 0.92", 0.92),
        "pearson_r": ("> 0.96", 0.96),
    }

    labels = {
        "mae_neglog10_ic50": "MAE",
        "rmse_neglog10_ic50": "RMSE",
        "r2": "R²",
        "pearson_r": "PCC (Pearson r)",
    }

    lower_is_better = {"mae_neglog10_ic50", "rmse_neglog10_ic50"}

    separator = "─" * 90
    lines = [
        "",
        separator,
        f"{'Metric':<18} {'Old (v1)':>12} {'New (v2 Ens.)':>15} "
        f"{'Paper Target':>14} {'Status':>10}",
        separator,
    ]

    # Individual seeds summary
    for key, label in labels.items():
        old_val = old_metrics.get(key, float("nan"))
        new_val = new_metrics.get(key, float("nan"))
        target_str, target_val = paper_targets[key]

        if key in lower_is_better:
            met = "✅" if new_val < target_val else "❌"
            improved = "⬆" if new_val < old_val else "⬇"
        else:
            met = "✅" if new_val > target_val else "❌"
            improved = "⬆" if new_val > old_val else "⬇"

        lines.append(
            f"  {label:<16} {old_val:>12.4f} {new_val:>15.4f} "
            f"{target_str:>14}   {met} {improved}"
        )

    lines.append(separator)

    # Individual model metrics
    lines.append("")
    lines.append("  Individual ensemble member metrics:")
    for m in individual_metrics:
        lines.append(
            f"    Seed {m['seed']:>5}: MAE={m['mae_neglog10_ic50']:.4f}  "
            f"RMSE={m['rmse_neglog10_ic50']:.4f}  "
            f"R²={m['r2']:.4f}  PCC={m['pearson_r']:.4f}"
        )
    lines.append(separator)
    lines.append("")

    table_str = "\n".join(lines)
    print(table_str)
    return table_str


def run(
    *,
    split_mode: str = "pair",
    max_epochs: int = 120,
    patience: int = 15,
    test_size: float = 0.2,
    seeds: list[int] | None = None,
    learning_rate: float = 0.0003,
    loss_alpha: float = 0.7,
    loss_beta: float = 0.3,
    output_dir: Path | None = None,
) -> dict:
    """Full v2 training pipeline."""

    if seeds is None:
        seeds = [42, 137, 2026]

    output_dir = output_dir or ROOT / "outputs_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  PathDSP v2 — Enhanced Training Pipeline")
    print("=" * 60)
    print(f"  Split mode:      {split_mode}")
    print(f"  Max epochs:      {max_epochs}")
    print(f"  Patience:        {patience}")
    print(f"  Seeds:           {seeds}")
    print(f"  Learning rate:   {learning_rate}")
    print(f"  Loss weights:    α={loss_alpha} (SmoothL1) β={loss_beta} (PCC)")
    print(f"  Output dir:      {output_dir}")
    print("=" * 60)

    # Build dataset using existing pipeline (untouched)
    start_time = time.perf_counter()
    bundle = build_dataset("GDSC")
    print(f"\n  Dataset: {bundle.name}")
    print(f"  Examples: {len(bundle.y):,}")
    print(f"  Features: {len(bundle.feature_names):,}")
    print(f"  Feature groups: {', '.join(f'{k}({len(v)})' for k, v in bundle.feature_groups.items())}")
    print(f"  Drugs: {len(bundle.drug_ids)},  Cell lines: {len(bundle.cell_ids)}")

    # Train ensemble
    evaluation = ensemble_train_and_evaluate(
        bundle.X,
        bundle.y,
        bundle.meta,
        bundle.feature_groups,
        test_size=test_size,
        split_mode=split_mode,
        max_epochs=max_epochs,
        patience=patience,
        seeds=seeds,
        learning_rate=learning_rate,
        loss_alpha=loss_alpha,
        loss_beta=loss_beta,
    )

    elapsed = time.perf_counter() - start_time
    print(f"\n  Total training time: {elapsed:.1f}s")

    # Save predictions
    evaluation["predictions"].to_csv(
        output_dir / "holdout_predictions_v2.csv", index=False
    )

    # Save training histories
    for i, history in enumerate(evaluation["histories"]):
        pd.DataFrame(history).to_csv(
            output_dir / f"training_history_seed_{seeds[i]}.csv", index=False
        )

    # Save model weights (NEVER overwrites artifacts/model.pt)
    for i, model in enumerate(evaluation["models"]):
        torch.save(model.state_dict(), output_dir / f"model_v2_seed_{seeds[i]}.pt")
    # Save first model as the "primary" for compatibility
    torch.save(evaluation["models"][0].state_dict(),
               output_dir / "model_v2.pt")

    # ── Load old metrics for comparison ───────────────────────────────
    old_metrics_path = ROOT / "outputs" / "metrics.json"
    old_metrics = {}
    if old_metrics_path.is_file():
        with open(old_metrics_path, encoding="utf-8") as f:
            old_data = json.load(f)
            old_metrics = old_data.get("holdout", {})

    # ── Print comparison table ────────────────────────────────────────
    comparison = print_comparison_table(
        old_metrics,
        evaluation["metrics"],
        evaluation["individual_metrics"],
    )

    # ── Compute group SHAP on ensemble (first model) ──────────────────
    print("\n  Computing group SHAP explainability (first ensemble member)...")
    group_shap = compute_group_shap_v2(
        evaluation["models"][0],
        evaluation["X_scaled"][evaluation["test_idx"]],
        bundle.feature_groups,
        sample_count=64,
    )
    group_shap.to_csv(output_dir / "global_group_shap_v2.csv", index=False)
    print("  Top feature groups by |SHAP|:")
    for _, row in group_shap.iterrows():
        print(f"    {row['feature_group']:<12}  "
              f"|SHAP|={row['mean_absolute_group_shap']:.4f}  "
              f"signed={row['mean_signed_group_shap']:+.4f}")

    # ── Save v2 metrics ───────────────────────────────────────────────
    v2_metrics = {
        "version": "v2",
        "dataset": "GDSC",
        "examples": int(len(bundle.y)),
        "feature_count": int(len(bundle.feature_names)),
        "split_mode": split_mode,
        "test_size": test_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "seeds": seeds,
        "learning_rate": learning_rate,
        "loss_alpha": loss_alpha,
        "loss_beta": loss_beta,
        "architecture": "GatedPathDSPFNN (feature gating + cross-modality interaction + 1024,800,512,128,1; BatchNorm; ELU; dropout=0.15)",
        "loss_function": f"CompositeLoss(α={loss_alpha} SmoothL1 + β={loss_beta} PearsonCorrelation)",
        "lr_schedule": "CosineAnnealingWarmRestarts(T_0=10, T_mult=2)",
        "gradient_clipping": "norm=1.0",
        "ensemble_size": len(seeds),
        "holdout": evaluation["metrics"],
        "individual_models": evaluation["individual_metrics"],
        "training_time_seconds": round(elapsed, 1),
        "comparison_with_v1": {
            "v1_holdout": old_metrics,
            "paper_targets": {
                "MAE": "< 0.24",
                "RMSE": "< 0.35",
                "R²": "> 0.92",
                "PCC": "> 0.96",
            },
        },
        "explainability": "Group SHAP preserved via exact_group_shap; feature gating adds interpretable per-modality attention weights",
        "safety": "No existing files modified. New weights saved as model_v2*.pt in outputs_v2/",
    }

    with (output_dir / "metrics_v2.json").open("w", encoding="utf-8") as f:
        json.dump(v2_metrics, f, indent=2, allow_nan=True)

    # Save comparison table as text
    with (output_dir / "comparison_table.txt").open("w", encoding="utf-8") as f:
        f.write(comparison)

    print(f"\n  All outputs saved to: {output_dir}")
    print("  ✅ No existing files were modified.")
    print("  ✅ Original model.pt and metrics.json are untouched.")

    return {
        "metrics": v2_metrics,
        "output_dir": output_dir,
        "feature_count": len(bundle.feature_names),
        "examples": len(bundle.y),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PathDSP v2 — Enhanced training with composite loss, "
                    "feature gating, LR scheduling, and ensembling."
    )
    parser.add_argument(
        "--split", choices=["pair", "drug", "cell"], default="pair",
        help="Hold out drug-cell pairs, whole drugs, or whole cell lines"
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 137, 2026],
        help="Random seeds for ensemble members (default: 3 seeds)"
    )
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument(
        "--loss-alpha", type=float, default=0.7,
        help="Weight for SmoothL1 component of composite loss"
    )
    parser.add_argument(
        "--loss-beta", type=float, default=0.3,
        help="Weight for Pearson correlation component of composite loss"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs_v2"
    )
    args = parser.parse_args()

    result = run(
        split_mode=args.split,
        max_epochs=args.epochs,
        patience=args.patience,
        test_size=args.test_size,
        seeds=args.seeds,
        learning_rate=args.lr,
        loss_alpha=args.loss_alpha,
        loss_beta=args.loss_beta,
        output_dir=args.output_dir,
    )
    print(json.dumps(
        {"metrics": result["metrics"], "output_dir": str(result["output_dir"])},
        indent=2,
    ))


if __name__ == "__main__":
    main()
