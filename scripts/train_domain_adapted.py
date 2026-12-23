"""Train a separate, research-only GDSC+CCLE harmonization candidate.

This leaves the serving artifacts untouched. It uses train-only robust scaling
for cell-line pathway features, per-source/per-drug target standardization,
and an inverse transform back to the supplied -log10(IC50) response scale.
KNN imputation is activated only when training entity features contain missing
values; the current processed matrices are complete, so this step is a no-op.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pathdsp.data import build_dataset, normalize_id
from pathdsp.ic50 import ic50_zscore, ic50_zscore_direction, training_log_ic50_references
from pathdsp.model import (
    PathDSPFNN,
    load_model_bundle,
    predict_scaled,
    regression_metrics,
    standardize_fit,
    standardize_transform,
)


def split_by_cell_line(bundle, seed: int) -> dict[str, np.ndarray]:
    """Make train/validation/test partitions with disjoint cell-line IDs."""
    rows = np.arange(len(bundle.y))
    groups = bundle.meta["cell"].astype(str).to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    development_pos, test_idx = next(outer.split(rows, groups=groups))
    development_idx = rows[development_pos]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed + 1)
    train_pos, valid_pos = next(
        inner.split(development_idx, groups=groups[development_idx])
    )
    return {
        "train": development_idx[train_pos].astype(np.int64),
        "valid": development_idx[valid_pos].astype(np.int64),
        "test": test_idx.astype(np.int64),
    }


def entity_rows(bundle, pair_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    meta = bundle.meta.iloc[pair_rows]
    drug_rows = np.asarray(
        [bundle.drug_index[normalize_id(value)] for value in meta["drug"]],
        dtype=np.int64,
    )
    cell_rows = np.asarray(
        [bundle.cell_index[normalize_id(value)] for value in meta["cell"]],
        dtype=np.int64,
    )
    return drug_rows, cell_rows


def unique_training_entities(bundle, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    drug_rows, cell_rows = entity_rows(bundle, train_rows)
    return np.unique(drug_rows), np.unique(cell_rows)


def fit_entity_imputer(
    values: np.ndarray, train_rows: np.ndarray, *, label: str
) -> tuple[np.ndarray, object | None, str]:
    """Fit imputation on training entities only; use KNN when train gaps exist."""
    values = np.asarray(values, dtype=np.float32)
    training = values[train_rows]
    if np.isfinite(training).all() and np.isfinite(values).all():
        return values.copy(), None, "none; no missing values"

    missing_in_training = not np.isfinite(training).all()
    if missing_in_training:
        imputer = KNNImputer(
            n_neighbors=max(1, min(5, len(training))),
            weights="distance",
            keep_empty_features=True,
        )
        method = "KNNImputer(n_neighbors<=5, distance weighted)"
    else:
        # KNN cannot learn neighbor imputations if only held-out rows are
        # missing. Fit this conservative fallback on the training entities.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        method = "training median fallback; gaps occur only outside training rows"
    imputer.fit(training)
    transformed = np.asarray(imputer.transform(values), dtype=np.float32)
    if transformed.shape != values.shape or not np.isfinite(transformed).all():
        raise ValueError(f"Imputation did not produce a finite {label} feature matrix.")
    return transformed, imputer, method


def build_feature_layout(gdsc, ccle) -> tuple[list[str], list[str], list[str], dict[str, list[int]], dict[str, str]]:
    """Select aligned features while preserving drug/cell roles and groups."""
    common = [name for name in gdsc.feature_names if name in set(ccle.feature_names)]
    if not common:
        raise ValueError("GDSC and CCLE have no intersecting PathDSP features.")

    gdsc_drug_names = gdsc.feature_names[: gdsc.drug_features.shape[1]]
    gdsc_cell_names = gdsc.feature_names[gdsc.drug_features.shape[1] :]
    ccle_drug_names = set(ccle.feature_names[: ccle.drug_features.shape[1]])
    ccle_cell_names = set(ccle.feature_names[ccle.drug_features.shape[1] :])
    drug_names = [name for name in common if name in set(gdsc_drug_names)]
    cell_names = [name for name in common if name in set(gdsc_cell_names)]
    if set(drug_names) - ccle_drug_names or set(cell_names) - ccle_cell_names:
        raise ValueError("A common feature has a different drug/cell role across sources.")

    group_by_name: dict[str, str] = {}
    for group, positions in gdsc.feature_groups.items():
        for position in positions:
            group_by_name[gdsc.feature_names[position]] = group
    if any(name not in group_by_name for name in common):
        raise ValueError("A common feature is missing its PathDSP feature-group mapping.")

    selected_names = drug_names + cell_names
    selected_groups = {
        group: [i for i, name in enumerate(selected_names) if group_by_name[name] == group]
        for group in gdsc.feature_groups
    }
    selected_groups = {group: indices for group, indices in selected_groups.items() if indices}
    return common, drug_names, cell_names, selected_groups, group_by_name


def fit_source_features(
    bundle,
    train_pair_rows: np.ndarray,
    drug_names: list[str],
    cell_names: list[str],
    group_by_name: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Fit entity imputers and train-only robust pathway scaling for a source."""
    source_drug_names = bundle.feature_names[: bundle.drug_features.shape[1]]
    source_cell_names = bundle.feature_names[bundle.drug_features.shape[1] :]
    if set(drug_names) - set(source_drug_names) or set(cell_names) - set(source_cell_names):
        raise ValueError(f"Aligned feature layout is incomplete for {bundle.name}.")

    drug_columns = [source_drug_names.index(name) for name in drug_names]
    cell_columns = [source_cell_names.index(name) for name in cell_names]
    train_drugs, train_cells = unique_training_entities(bundle, train_pair_rows)
    drug_matrix, drug_imputer, drug_imputation = fit_entity_imputer(
        bundle.drug_features[:, drug_columns], train_drugs, label=f"{bundle.name} drug"
    )
    cell_matrix, cell_imputer, cell_imputation = fit_entity_imputer(
        bundle.cell_features[:, cell_columns], train_cells, label=f"{bundle.name} cell-line"
    )

    pathway_groups = {"EXP", "MUT-Net", "CNV-Net"}
    pathway_names = [name for name in cell_names if group_by_name[name] in pathway_groups]
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    cell_col_by_name = {name: i for i, name in enumerate(cell_names)}
    for name in pathway_names:
        column = cell_col_by_name[name]
        fit_values = cell_matrix[train_cells, column]
        center = float(np.median(fit_values))
        q25, q75 = np.percentile(fit_values, [25, 75])
        iqr = float(q75 - q25)
        centers[name] = center
        scales[name] = iqr if iqr > 1e-8 else 1.0
        cell_matrix[:, column] = (cell_matrix[:, column] - center) / scales[name]

    if not np.isfinite(drug_matrix).all() or not np.isfinite(cell_matrix).all():
        raise ValueError(f"Feature preparation produced nonfinite values for {bundle.name}.")
    audit = {
        "source": bundle.name,
        "drug_imputation": drug_imputation,
        "cell_imputation": cell_imputation,
        "robust_scaled_groups": sorted(pathway_groups),
        "robust_feature_count": len(pathway_names),
        "robust_center": centers,
        "robust_iqr": scales,
        "training_drug_entities": int(len(train_drugs)),
        "training_cell_line_entities": int(len(train_cells)),
    }
    fitted_preprocessing = {
        "drug_imputer": drug_imputer,
        "cell_imputer": cell_imputer,
        "robust_center": centers,
        "robust_iqr": scales,
        "drug_feature_names": drug_names,
        "cell_feature_names": cell_names,
    }
    return drug_matrix, cell_matrix, audit, fitted_preprocessing


def materialize_pairs(bundle, pair_rows, drug_matrix, cell_matrix) -> np.ndarray:
    drug_rows, cell_rows = entity_rows(bundle, pair_rows)
    return np.concatenate((drug_matrix[drug_rows], cell_matrix[cell_rows]), axis=1).astype(
        np.float32, copy=False
    )


def fit_target_references(bundle, train_rows: np.ndarray) -> dict:
    """Fit source/drug means and SDs using training responses only."""
    selected = bundle.meta.iloc[train_rows][["drug"]].copy()
    selected["target"] = bundle.y[train_rows]
    global_mean = float(selected["target"].mean())
    global_scale = float(selected["target"].std(ddof=0))
    if global_scale < 1e-8:
        global_scale = 1.0
    references = {
        "__source_fallback__": {"mean": global_mean, "scale": global_scale, "n": len(selected)}
    }
    for drug, rows in selected.groupby("drug", sort=False).indices.items():
        values = selected.iloc[np.asarray(rows, dtype=np.int64)]["target"].to_numpy(dtype=float)
        scale = float(np.std(values, ddof=0))
        references[normalize_id(drug)] = {
            "mean": float(np.mean(values)),
            "scale": scale if scale >= 1e-8 else 1.0,
            "n": int(len(values)),
            "constant_target_fallback": bool(scale < 1e-8),
        }
    return references


def target_z(bundle, pair_rows: np.ndarray, references: dict) -> tuple[np.ndarray, int]:
    values = np.empty(len(pair_rows), dtype=np.float32)
    fallback_count = 0
    for output_row, pair_row in enumerate(pair_rows):
        drug = normalize_id(bundle.meta.iloc[pair_row]["drug"])
        reference = references.get(drug)
        if reference is None:
            reference = references["__source_fallback__"]
            fallback_count += 1
        values[output_row] = (
            float(bundle.y[pair_row]) - reference["mean"]
        ) / reference["scale"]
    return values, fallback_count


def inverse_target_z(bundle, pair_rows: np.ndarray, predictions: np.ndarray, references: dict) -> tuple[np.ndarray, int]:
    values = np.empty(len(pair_rows), dtype=np.float32)
    fallback_count = 0
    for output_row, pair_row in enumerate(pair_rows):
        drug = normalize_id(bundle.meta.iloc[pair_row]["drug"])
        reference = references.get(drug)
        if reference is None:
            reference = references["__source_fallback__"]
            fallback_count += 1
        values[output_row] = predictions[output_row] * reference["scale"] + reference["mean"]
    return values, fallback_count


def regression_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return unambiguous, scale-neutral regression metrics only."""
    values = regression_metrics(y_true, y_pred, None)
    return {
        "n": values["n_test"],
        "mae": values["mae_neglog10_ic50"],
        "rmse": values["rmse_neglog10_ic50"],
        "r2": values["r2"],
        "pearson_r": values["pearson_r"],
        "spearman_r": values["spearman_r"],
    }


def full_pair_features(bundle, pair_rows: np.ndarray) -> np.ndarray:
    drug_rows, cell_rows = entity_rows(bundle, pair_rows)
    return np.concatenate(
        (bundle.drug_features[drug_rows], bundle.cell_features[cell_rows]), axis=1
    ).astype(np.float32, copy=False)


def train_model(x_train, y_train, validation_by_source, train_weights, *, seed, max_epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = PathDSPFNN(x_train.shape[1])
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    # Explicit weights control each source's contribution during training.
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(train_weights, dtype=torch.double),
        num_samples=len(x_train),
        replacement=True,
    )
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(x_train), torch.from_numpy(y_train.reshape(-1, 1))
        ),
        batch_size=256,
        sampler=sampler,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    history: list[dict] = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    patience = 10
    started = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        squared_error = 0.0
        count = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            squared_error += float(loss.item()) * len(xb)
            count += len(xb)

        model.eval()
        source_rmse = {}
        with torch.no_grad():
            for source, (x_valid, y_valid) in validation_by_source.items():
                prediction = model(torch.from_numpy(x_valid)).squeeze(1).cpu().numpy()
                source_rmse[source] = float(np.sqrt(np.mean((prediction - y_valid) ** 2)))
        validation_rmse = float(np.mean(list(source_rmse.values())))
        row = {
            "epoch": epoch + 1,
            "training_rmse_z": float(np.sqrt(squared_error / max(count, 1))),
            "validation_rmse_z_balanced": validation_rmse,
            "validation_rmse_z_by_source": source_rmse,
        }
        history.append(row)
        print(row, flush=True)
        if validation_rmse < best_loss - 1e-5:
            best_loss = validation_rmse
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_loss, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a separate GDSC+CCLE domain-adaptation candidate; serving artifacts are not overwritten."
    )
    parser.add_argument("--output", type=Path, default=Path(".local_training/domain_adapted_candidate"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, default=2026)
    parser.add_argument("--gdsc-weight", type=float, default=0.75)
    parser.add_argument("--split-plan-only", action="store_true", help="Record globally linked cell roles without training or replacing a model.")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")
    if not 0.0 < args.gdsc_weight < 1.0:
        raise ValueError("--gdsc-weight must be between 0 and 1.")
    output_root = args.output.resolve()
    if output_root in (ROOT, ROOT / "artifacts") or (output_root / "candidate_artifacts").exists():
        raise ValueError("Choose a fresh candidate output directory; the serving artifacts are protected.")
    output_root.mkdir(parents=True, exist_ok=True)

    print("Loading the supplied GDSC and CCLE matrices…", flush=True)
    bundles = {name: build_dataset(name, include_examples=False) for name in ("GDSC", "CCLE")}
    gdsc, ccle = bundles["GDSC"], bundles["CCLE"]
    common, drug_names, cell_names, selected_groups, group_by_name = build_feature_layout(gdsc, ccle)
    if gdsc.feature_names == ccle.feature_names:
        alignment = "all features match in the same order"
    else:
        alignment = "features are restricted to the name intersection and explicitly reordered"

    from pathdsp.identity_audit import exact_model_links, globally_grouped_splits
    identity_path=ROOT/'Model.csv'
    links=exact_model_links(pd.read_csv(identity_path,usecols=['ModelID','SangerModelID'],dtype=str))
    splits=globally_grouped_splits(bundles,links,args.seed)
    identity_metadata={
        'split_unit':'global linked cell identity across GDSC and CCLE',
        'mapping_sha256':hashlib.sha256(identity_path.read_bytes()).hexdigest(),
        'limitation':'Exact supplied identity links only; unresolved identities do not establish independence. New partitions of previously used data are not external validation.',
    }
    (output_root/'identity_split_provenance.json').write_text(json.dumps(identity_metadata,indent=2),encoding='utf-8')
    if args.split_plan_only:
        plan=[]
        for source,bundle in bundles.items():
            for role,indices in splits[source].items():
                for cell in sorted(bundle.meta.iloc[indices]['cell'].unique()):
                    plan.append({'dataset':source,'cell':cell,'model_split':role})
        pd.DataFrame(plan).to_csv(output_root/'split_membership.csv',index=False)
        print('Global identity split plan recorded; no training performed.',flush=True)
        return
    references = {
        source: fit_target_references(bundle, splits[source]["train"])
        for source, bundle in bundles.items()
    }
    pathway_groups = {"EXP", "MUT-Net", "CNV-Net"}
    transformed_entities = {}
    preprocessing_audit = {}
    fitted_preprocessors = {}
    for source, bundle in bundles.items():
        drug_matrix, cell_matrix, audit, fitted = fit_source_features(
            bundle,
            splits[source]["train"],
            drug_names,
            cell_names,
            group_by_name,
        )
        transformed_entities[source] = (drug_matrix, cell_matrix)
        preprocessing_audit[source] = audit
        fitted_preprocessors[source] = fitted

    raw_pairs = {
        source: materialize_pairs(bundle, np.arange(len(bundle.y)), *transformed_entities[source])
        for source, bundle in bundles.items()
    }
    train_x = np.concatenate(
        [raw_pairs[source][splits[source]["train"]] for source in bundles], axis=0
    )
    medians, means, scales = standardize_fit(train_x)
    scaled_pairs = {
        source: standardize_transform(raw_pairs[source], medians, means, scales)
        for source in bundles
    }
    z_targets = {}
    target_fallback_counts = {}
    for source, bundle in bundles.items():
        z_targets[source] = {}
        target_fallback_counts[source] = {}
        for split in ("train", "valid", "test"):
            z_targets[source][split], count = target_z(
                bundle, splits[source][split], references[source]
            )
            target_fallback_counts[source][split] = int(count)

    x_train_parts = [scaled_pairs[source][splits[source]["train"]] for source in bundles]
    y_train_parts = [z_targets[source]["train"] for source in bundles]
    source_weights = {"GDSC": args.gdsc_weight, "CCLE": 1.0 - args.gdsc_weight}
    source_weight_parts = [
        np.full(
            len(x_train_parts[index]),
            source_weights[source] / len(x_train_parts[index]),
            dtype=np.float64,
        )
        for index, source in enumerate(bundles)
    ]
    x_train = np.concatenate(x_train_parts, axis=0).astype(np.float32, copy=False)
    y_train = np.concatenate(y_train_parts, axis=0).astype(np.float32, copy=False)
    train_weights = np.concatenate(source_weight_parts)
    validation_by_source = {
        source: (
            scaled_pairs[source][splits[source]["valid"]],
            z_targets[source]["valid"],
        )
        for source in bundles
    }
    model, history, best_valid_rmse, elapsed = train_model(
        x_train,
        y_train,
        validation_by_source,
        train_weights,
        seed=args.training_seed,
        max_epochs=args.epochs,
    )

    # Evaluate on the exact same held-out cell lines for both the current
    # deployed model and the joint, source-calibrated candidate.
    baseline_model, baseline_metadata = load_model_bundle(
        ROOT / "artifacts", expected_features=gdsc.feature_names
    )
    prediction_parts = []
    metric_report = {}
    for source, bundle in bundles.items():
        test_rows = splits[source]["test"]
        candidate_z = predict_scaled(model, scaled_pairs[source][test_rows], batch_size=512)
        candidate_raw, inverse_fallbacks = inverse_target_z(
            bundle, test_rows, candidate_z, references[source]
        )
        baseline_x = full_pair_features(bundle, test_rows)
        baseline_scaled = standardize_transform(
            baseline_x,
            np.asarray(baseline_metadata["imputation_medians"], dtype=np.float32),
            np.asarray(baseline_metadata["scaler_means"], dtype=np.float32),
            np.asarray(baseline_metadata["scaler_scales"], dtype=np.float32),
        )
        baseline_raw = predict_scaled(baseline_model, baseline_scaled, batch_size=512)
        test_z = z_targets[source]["test"]
        baseline_z, baseline_fallbacks = target_z_from_raw(
            bundle, test_rows, baseline_raw, references[source]
        )
        metric_report[source] = {
            "evaluation_design": "held-out cell lines; candidate was trained on training-cell responses from both GDSC and CCLE",
            "n_test_pairs": int(len(test_rows)),
            "heldout_cell_lines": int(bundle.meta.iloc[test_rows]["cell"].nunique()),
            "current_gdsc_trained_model_raw_scale": regression_summary(
                bundle.y[test_rows], baseline_raw
            ),
            "joint_candidate_raw_scale": regression_summary(
                bundle.y[test_rows], candidate_raw
            ),
            "current_model_per_drug_z_scale": regression_summary(test_z, baseline_z),
            "joint_candidate_per_drug_z_scale": regression_summary(test_z, candidate_z),
            "per_drug_reference_fallbacks": int(inverse_fallbacks),
            "baseline_z_reference_fallbacks": int(baseline_fallbacks),
        }
        meta = bundle.meta.iloc[test_rows].reset_index(drop=True)
        actual = bundle.y[test_rows]
        prediction_parts.append(
            pd.DataFrame(
                {
                    "dataset": source,
                    "drug": meta["drug"],
                    "cell": meta["cell"],
                    "actual_neglog10_ic50": actual,
                    "current_model_predicted_neglog10_ic50": baseline_raw,
                    "candidate_predicted_neglog10_ic50": candidate_raw,
                    "actual_per_drug_z": test_z,
                    "candidate_predicted_per_drug_z": candidate_z,
                    "actual_ic50_uM_assuming_source_unit": 10.0 ** -np.clip(actual, -20, 20),
                    "candidate_predicted_ic50_uM_assuming_source_unit": 10.0 ** -np.clip(candidate_raw, -20, 20),
                }
            )
        )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions.to_csv(output_root / "heldout_predictions.csv", index=False)
    pd.DataFrame(history).to_json(output_root / "training_history.json", orient="records", indent=2)
    pd.DataFrame(history).to_csv(output_root / "training_history.csv", index=False)

    artifact_dir = output_root / "candidate_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), artifact_dir / "model.pt")
    ccle_heldout = predictions.loc[predictions["dataset"].eq("CCLE")].copy()
    ccle_heldout = ccle_heldout.rename(
        columns={
            "actual_per_drug_z": "actual_candidate_target_z",
            "candidate_predicted_per_drug_z": "predicted_candidate_target_z",
        }
    )
    ccle_heldout["absolute_log_error"] = (
        ccle_heldout["candidate_predicted_neglog10_ic50"]
        - ccle_heldout["actual_neglog10_ic50"]
    ).abs()
    ccle_heldout["concentration_fold_error"] = np.power(
        10.0, ccle_heldout["absolute_log_error"].clip(upper=20)
    )
    display_z_references = training_log_ic50_references(gdsc)
    ccle_heldout["predicted_ic50_zscore_gdsc_fit_reference"] = [
        ic50_zscore(target, display_z_references.get(normalize_id(drug)))
        for target, drug in zip(
            ccle_heldout["candidate_predicted_neglog10_ic50"], ccle_heldout["drug"]
        )
    ]
    ccle_heldout["observed_ic50_zscore_gdsc_fit_reference"] = [
        ic50_zscore(target, display_z_references.get(normalize_id(drug)))
        for target, drug in zip(ccle_heldout["actual_neglog10_ic50"], ccle_heldout["drug"])
    ]
    ccle_heldout["predicted_sensitivity_position"] = [
        ic50_zscore_direction(value)
        for value in ccle_heldout["predicted_ic50_zscore_gdsc_fit_reference"]
    ]
    ccle_heldout["observed_sensitivity_position"] = [
        ic50_zscore_direction(value)
        for value in ccle_heldout["observed_ic50_zscore_gdsc_fit_reference"]
    ]
    ccle_heldout.to_csv(artifact_dir / "ccle_heldout_predictions.csv", index=False)
    candidate_metadata = {
        "candidate_only": True,
        "architecture": "PathDSP FNN (1000, 800, 500, 100; ELU; dropout=0.1)",
        "feature_names": drug_names + cell_names,
        "feature_groups": selected_groups,
        "feature_count": len(drug_names) + len(cell_names),
        "feature_alignment": alignment,
        "feature_intersection_count": len(common),
        "target_training_scale": "per-source, per-drug z-score of supplied -log10(IC50), using training responses only",
        "target_inverse_transform": "raw_target = z * training_source_drug_sd + training_source_drug_mean",
        "ic50_conversion_after_inverse": "IC50_uM = 10 ** (-raw_target)",
        "target_references": references,
        "input_imputation_and_domain_scaling": preprocessing_audit,
        "pathway_feature_groups_robust_scaled": sorted(pathway_groups),
        "input_scaler_medians": medians.astype(float).tolist(),
        "input_scaler_means": means.astype(float).tolist(),
        "input_scaler_scales": scales.astype(float).tolist(),
        "split_seed": args.seed,
        "training_seed": args.training_seed,
        "source_sampling_weights": source_weights,
        "split_unit": "global linked cell identity across GDSC and CCLE",
        "identity_split_provenance": identity_metadata,
        "validation_rmse_per_drug_z_balanced": best_valid_rmse,
        "serving_model_replaced": False,
        "candidate_scope": "separate source-calibrated artifact; GDSC release checkpoint is preserved",
    }
    metadata_path = artifact_dir / "candidate_metadata.json"
    metadata_path.write_text(json.dumps(candidate_metadata, indent=2), encoding="utf-8")
    preprocessing_path = artifact_dir / "preprocessing.joblib"
    joblib.dump(
        {
            "source_preprocessors": fitted_preprocessors,
            "input_scaler_medians": medians,
            "input_scaler_means": means,
            "input_scaler_scales": scales,
            "target_references": references,
            "feature_names": drug_names + cell_names,
        },
        preprocessing_path,
    )
    report = {
        "method": "joint GDSC+CCLE PathDSP FNN candidate; separate from the serving model",
        "response_scale_verification": {
            "GDSC": "GDSC.RESP.negLog10IC50.txt; model uses supplied values directly as -log10(IC50)",
            "CCLE": "CCLE.RESP.negLog10IC50.txt; model uses supplied values directly as -log10(IC50)",
            "ln_to_log10_conversion_applied": False,
        },
        "feature_alignment": {
            "common_feature_count": len(common),
            "GDSC_feature_count": len(gdsc.feature_names),
            "CCLE_feature_count": len(ccle.feature_names),
        },
        "missingness": {
            source: {
                "drug_feature_missing_fraction": float(np.isnan(bundle.drug_features).mean()),
                "cell_feature_missing_fraction": float(np.isnan(bundle.cell_features).mean()),
                "drug_imputation": preprocessing_audit[source]["drug_imputation"],
                "cell_imputation": preprocessing_audit[source]["cell_imputation"],
                "robust_scaled_pathway_feature_count": preprocessing_audit[source]["robust_feature_count"],
            }
            for source, bundle in bundles.items()
        },
        "split": {
            source: {
                part: {
                    "pairs": int(len(indices)),
                    "cell_lines": int(bundle.meta.iloc[indices]["cell"].nunique()),
                }
                for part, indices in splits[source].items()
            }
            for source, bundle in bundles.items()
        },
        "training": {
            "epochs": len(history),
            "best_balanced_validation_rmse_per_drug_z": best_valid_rmse,
            "seconds": elapsed,
            "batch_weighting": source_weights,
        },
        "per_source_test_metrics": metric_report,
        "interpretation": "Because CCLE training responses calibrate the candidate, its CCLE held-out score is a within-CCLE cell-line holdout, not an external GDSC-only transfer score. Original outputs/metrics.json and the original GDSC artifact bundle are unchanged.",
    }
    (output_root / "candidate_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Keep the candidate's split scope and evaluation report beside its weights
    # so serving and evaluation can verify exactly what the model learned from.
    membership_rows = []
    for source, bundle in bundles.items():
        for split, indices in splits[source].items():
            for cell in bundle.meta.iloc[indices]["cell"].drop_duplicates():
                membership_rows.append(
                    {"dataset": source, "cell": cell, "model_split": split}
                )
    pd.DataFrame(membership_rows).to_csv(
        artifact_dir / "split_membership.csv", index=False
    )
    (artifact_dir / "candidate_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    figure_dir = output_root / "figures"
    figure_dir.mkdir(exist_ok=True)
    for source in bundles:
        frame = predictions[predictions["dataset"] == source]
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        ax.scatter(
            frame["actual_neglog10_ic50"],
            frame["current_model_predicted_neglog10_ic50"],
            s=9,
            alpha=0.28,
            label="Current GDSC-trained model",
        )
        ax.scatter(
            frame["actual_neglog10_ic50"],
            frame["candidate_predicted_neglog10_ic50"],
            s=9,
            alpha=0.35,
            label="Joint candidate",
        )
        low = float(min(frame["actual_neglog10_ic50"].min(), frame["candidate_predicted_neglog10_ic50"].min()))
        high = float(max(frame["actual_neglog10_ic50"].max(), frame["candidate_predicted_neglog10_ic50"].max()))
        ax.plot([low, high], [low, high], "k--", linewidth=1, label="Agreement")
        ax.set_xlabel("Observed −log10(IC50)")
        ax.set_ylabel("Predicted −log10(IC50)")
        ax.set_title(f"{source} held-out cell lines")
        ax.legend(fontsize=8)
        fig.savefig(figure_dir / f"{source.lower()}_heldout_actual_vs_predicted.png", dpi=150)
        if source == "CCLE":
            fig.savefig(artifact_dir / "ccle_heldout_actual_vs_predicted.png", dpi=150)
        plt.close(fig)

    manifest = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            artifact_dir / "model.pt",
            metadata_path,
            preprocessing_path,
            artifact_dir / "split_membership.csv",
            artifact_dir / "candidate_results.json",
            artifact_dir / "ccle_heldout_predictions.csv",
            artifact_dir / "ccle_heldout_actual_vs_predicted.png",
        )
    }
    (artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "candidate_output": str(output_root),
        "epochs": len(history),
        "best_validation_rmse_per_drug_z_balanced": best_valid_rmse,
        "test_metrics_by_source": {
            source: {
                "current_model": values["current_gdsc_trained_model_raw_scale"],
                "joint_candidate": values["joint_candidate_raw_scale"],
            }
            for source, values in metric_report.items()
        },
        "interpretation": report["interpretation"],
    }
    print(json.dumps(summary, indent=2), flush=True)


def target_z_from_raw(bundle, pair_rows: np.ndarray, raw_values: np.ndarray, references: dict) -> tuple[np.ndarray, int]:
    z_values = np.empty(len(pair_rows), dtype=np.float32)
    fallback_count = 0
    for output_row, pair_row in enumerate(pair_rows):
        drug = normalize_id(bundle.meta.iloc[pair_row]["drug"])
        reference = references.get(drug)
        if reference is None:
            reference = references["__source_fallback__"]
            fallback_count += 1
        z_values[output_row] = (raw_values[output_row] - reference["mean"]) / reference["scale"]
    return z_values, fallback_count


if __name__ == "__main__":
    main()
