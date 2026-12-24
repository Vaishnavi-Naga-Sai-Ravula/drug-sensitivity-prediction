"""Read-only, bounded inference shared by the dashboard and optional HTTP API."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import threading
import joblib
import numpy as np
import pandas as pd
import torch
from .data import build_dataset, normalize_id, pair_features_from_sources, resolve_pair_sources
from .model import PathDSPFNN, load_model_bundle, standardize_transform, predict_scaled
from .validation import MAX_BATCH_ROWS, distribution_warning

ROOT = Path(__file__).resolve().parents[1]
_INFERENCE_SLOTS = threading.BoundedSemaphore(2)

@lru_cache(maxsize=1)
def model_resource():
    model, metadata = load_model_bundle(ROOT / 'artifacts')
    return model, metadata, hashlib.sha256((ROOT / 'artifacts/model.pt').read_bytes()).hexdigest()[:16]


_TEXT_ARTIFACT_SUFFIXES = {'.json', '.csv', '.tsv', '.txt'}


def verify_artifact_digest(file_path: Path, expected: str | None) -> bool:
    """Verify SHA-256 digest while tolerating Git Windows CRLF <-> Linux LF line endings on text artifacts only."""
    if not expected:
        return False
    raw = file_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    if file_path.suffix.lower() in _TEXT_ARTIFACT_SUFFIXES:
        lf_bytes = raw.replace(b'\r\n', b'\n')
        if hashlib.sha256(lf_bytes).hexdigest() == expected:
            return True
        crlf_bytes = lf_bytes.replace(b'\n', b'\r\n')
        if hashlib.sha256(crlf_bytes).hexdigest() == expected:
            return True
    return False


@lru_cache(maxsize=1)
def candidate_model_resource():
    """Load and integrity-check the separately trained GDSC+CCLE candidate."""
    path = ROOT / 'artifacts' / 'ccle_adapted'
    manifest_path = path / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('The CCLE-adapted candidate artifacts are not installed.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    required = (
        'model.pt', 'candidate_metadata.json', 'preprocessing.joblib',
        'split_membership.csv', 'candidate_results.json',
        'ccle_heldout_predictions.csv', 'ccle_heldout_actual_vs_predicted.png',
    )
    for filename in required:
        file_path = path / filename
        if not file_path.is_file():
            raise ValueError(f'The CCLE candidate package is missing {filename}.')
        if not verify_artifact_digest(file_path, manifest.get(filename)):
            raise ValueError(f'CCLE candidate integrity check failed for {filename}.')
    metadata = json.loads((path / 'candidate_metadata.json').read_text(encoding='utf-8'))
    feature_names = metadata.get('feature_names')
    if not metadata.get('candidate_only') or not isinstance(feature_names, list) or not feature_names:
        raise ValueError('CCLE candidate metadata is incomplete or is not marked as a candidate.')
    if len(feature_names) != int(metadata.get('feature_count', -1)):
        raise ValueError('CCLE candidate feature count does not match its metadata.')
    preprocessing = joblib.load(path / 'preprocessing.joblib')
    if preprocessing.get('feature_names') != feature_names:
        raise ValueError('CCLE candidate preprocessing feature order does not match its model.')
    state = torch.load(path / 'model.pt', map_location='cpu', weights_only=True)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('CCLE candidate weights contain nonfinite values.')
    model = PathDSPFNN(len(feature_names))
    model.load_state_dict(state)
    model.eval()
    return model, metadata, preprocessing, hashlib.sha256((path / 'model.pt').read_bytes()).hexdigest()[:16]


def candidate_target_reference(metadata, source, drug, preferred_sources=None):
    """Return the most specific available training-only inverse transform for a drug."""
    references = metadata.get('target_references', {})
    order = [str(value).upper() for value in (preferred_sources or [])]
    order.append(source.upper())
    order.extend(name for name in ('GDSC', 'CCLE') if name not in order)
    order = list(dict.fromkeys(order))
    drug_key = normalize_id(drug)
    for name in order:
        reference = references.get(name, {}).get(drug_key)
        if reference is not None:
            return reference
    for name in order:
        fallback = references.get(name, {}).get('__source_fallback__')
        if fallback is not None:
            return fallback
    return None


def infer_candidate_features(
    raw, input_feature_names, source, drugs, *, model=None, metadata=None, preprocessing=None,
    drug_feature_sources=None, cell_feature_sources=None, target_sources=None,
):
    """Predict on a source-adapted candidate and invert its per-drug target z-score."""
    if model is None or metadata is None or preprocessing is None:
        model, metadata, preprocessing, _ = candidate_model_resource()
    source = source.upper()
    if source not in ('GDSC', 'CCLE'):
        raise ValueError('The candidate supports GDSC and CCLE source transforms only.')
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(input_feature_names) or not 1 <= len(values) <= MAX_BATCH_ROWS:
        raise ValueError('Feature batch has invalid dimensions or exceeds the batch limit.')
    if len(drugs) != len(values):
        raise ValueError('Candidate inference requires one drug identifier per feature row.')
    if np.isinf(values).any() or np.any(np.isnan(values).mean(axis=1) > .2):
        raise ValueError('Feature batch contains infinite values or too many missing features.')

    candidate_names = metadata['feature_names']
    input_positions = {name: index for index, name in enumerate(input_feature_names)}
    if any(name not in input_positions for name in candidate_names):
        raise ValueError('Input rows do not contain every shared candidate feature.')
    aligned = values[:, [input_positions[name] for name in candidate_names]].copy()
    source_preprocessors = preprocessing.get('source_preprocessors', {})
    source_prep = source_preprocessors.get(source)
    if source_prep is None:
        raise ValueError(f'CCLE candidate preprocessing is missing the {source} source transform.')
    drug_names = source_prep['drug_feature_names']
    cell_names = source_prep['cell_feature_names']
    drug_count = len(drug_names)
    if drug_count + len(cell_names) != aligned.shape[1] or candidate_names != drug_names + cell_names:
        raise ValueError('Candidate feature roles do not match the saved preprocessing layout.')
    drug_values = aligned[:, :drug_count].copy()
    cell_values = aligned[:, drug_count:].copy()
    cell_positions = {name: index for index, name in enumerate(cell_names)}

    def expand_sources(values, default):
        if values is None:
            return [default] * len(aligned)
        if isinstance(values, str):
            return [values.upper()] * len(aligned)
        expanded = [str(value).upper() for value in values]
        if len(expanded) != len(aligned):
            raise ValueError('One feature source is required for each candidate input row.')
        return expanded

    drug_sources = expand_sources(drug_feature_sources, source)
    cell_sources = expand_sources(cell_feature_sources, source)
    target_source_rows = expand_sources(target_sources, source)
    for entity_source in sorted(set(drug_sources)):
        entity_prep = source_preprocessors.get(entity_source)
        if entity_prep is None:
            raise ValueError(f'CCLE candidate preprocessing is missing the {entity_source} drug transform.')
        rows = np.flatnonzero(np.asarray(drug_sources) == entity_source)
        imputer = entity_prep.get('drug_imputer')
        if imputer is not None:
            drug_values[rows] = np.asarray(imputer.transform(drug_values[rows]), dtype=np.float32)
    for entity_source in sorted(set(cell_sources)):
        entity_prep = source_preprocessors.get(entity_source)
        if entity_prep is None:
            raise ValueError(f'CCLE candidate preprocessing is missing the {entity_source} cell-line transform.')
        rows = np.flatnonzero(np.asarray(cell_sources) == entity_source)
        imputer = entity_prep.get('cell_imputer')
        if imputer is not None:
            cell_values[rows] = np.asarray(imputer.transform(cell_values[rows]), dtype=np.float32)
        for name, center in entity_prep.get('robust_center', {}).items():
            if name in cell_positions:
                scale = float(entity_prep['robust_iqr'].get(name, 1.0))
                position = cell_positions[name]
                cell_values[rows, position] = (cell_values[rows, position] - float(center)) / scale
    prepared = np.concatenate((drug_values, cell_values), axis=1)
    medians = np.asarray(metadata['input_scaler_medians'], dtype=np.float32)
    means = np.asarray(metadata['input_scaler_means'], dtype=np.float32)
    scales = np.asarray(metadata['input_scaler_scales'], dtype=np.float32)
    if any(len(vector) != prepared.shape[1] for vector in (medians, means, scales)):
        raise ValueError('Candidate input scaler dimensions do not match its features.')
    scaled = standardize_transform(prepared, medians, means, scales)
    if not np.isfinite(scaled).all():
        raise ValueError('Candidate preprocessing produced nonfinite values.')
    if not _INFERENCE_SLOTS.acquire(timeout=10):
        raise RuntimeError('Inference is busy. Retry shortly.')
    try:
        predictions_z = predict_scaled(model, scaled, batch_size=256)
    finally:
        _INFERENCE_SLOTS.release()
    output = np.empty(len(values), dtype=np.float32)
    for index, (drug, prediction_z) in enumerate(zip(drugs, predictions_z)):
        reference = candidate_target_reference(metadata, target_source_rows[index], drug, preferred_sources=(target_source_rows[index], cell_sources[index], drug_sources[index]))
        if reference is None:
            raise ValueError(f'No candidate response-scale reference is available for {source} drug {drug}.')
        output[index] = float(prediction_z) * float(reference['scale']) + float(reference['mean'])
    if not np.isfinite(output).all():
        raise RuntimeError('CCLE candidate returned nonfinite predictions.')
    return output, scaled, distribution_warning(scaled)


def candidate_evaluation_report():
    candidate_model_resource()  # verifies the complete package before showing its report
    return json.loads((ROOT / 'artifacts' / 'ccle_adapted' / 'candidate_results.json').read_text(encoding='utf-8'))


def candidate_heldout_predictions():
    candidate_model_resource()  # validates the predictions against the package manifest
    return pd.read_csv(ROOT / 'artifacts' / 'ccle_adapted' / 'ccle_heldout_predictions.csv')


def inference_model_version(dataset):
    if dataset.upper() == 'CCLE':
        return candidate_model_resource()[3]
    return model_resource()[2]


def inference_model_sha256(dataset):
    path = ROOT / 'artifacts' / 'ccle_adapted' / 'model.pt' if dataset.upper() == 'CCLE' else ROOT / 'artifacts' / 'model.pt'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_pair_context(bundle, drug, cell):
    """One serving transform shared by local explanations and evaluation."""
    raw = bundle.pair_features(drug, cell).reshape(1, -1)
    if bundle.name == 'GDSC':
        model, metadata, _ = model_resource()
        predictions, scaled, shifted = infer_features(raw, model, metadata)
        return model, metadata, predictions, scaled, shifted, 1.0, 0.0
    model, metadata, preprocessing, _ = candidate_model_resource()
    ds, cs = bundle.pair_feature_sources(drug, cell) if getattr(bundle, 'is_cross_source', False) else (bundle.name, bundle.name)
    predictions, scaled, shifted = infer_candidate_features(
        raw, bundle.feature_names, bundle.name, [drug], model=model,metadata=metadata,preprocessing=preprocessing,
        drug_feature_sources=[ds],cell_feature_sources=[cs],target_sources=[cs])
    ref = candidate_target_reference(metadata, cs, drug, preferred_sources=(cs, ds))
    return model, metadata, predictions, scaled, shifted, float(ref['scale']), float(ref['mean'])

@lru_cache(maxsize=2)
def dataset_resource(name):
    return build_dataset(name, include_examples=False)



@lru_cache(maxsize=1)
def _split_roles(modified_ns, size):
    frame=pd.read_csv(ROOT/'outputs/model_split_membership.csv')
    return {(normalize_id(row.drug),normalize_id(row.cell)):row.model_split for row in frame.itertuples()}


@lru_cache(maxsize=1)
def _candidate_cell_roles(modified_ns, size):
    frame = pd.read_csv(ROOT / 'artifacts' / 'ccle_adapted' / 'split_membership.csv')
    return {
        (str(row.dataset).upper(), normalize_id(row.cell)): str(row.model_split)
        for row in frame.itertuples()
    }


def pair_scope(dataset,drug,cell,*,candidate=False):
    dataset = dataset.upper()
    if dataset == 'CCLE' or candidate:
        path = ROOT / 'artifacts' / 'ccle_adapted' / 'split_membership.csv'
        if not path.is_file():
            return 'candidate split scope unavailable'
        stat = path.stat()
        split = _candidate_cell_roles(stat.st_mtime_ns, stat.st_size).get((dataset, normalize_id(cell)))
        labels = {
            'train': f'{dataset} fit cell line; its other responses were used to fit the candidate',
            'valid': f'{dataset} validation cell line; used for candidate checkpoint selection',
            'test': f'{dataset} held-out test cell line; not used for candidate fitting',
        }
        return labels.get(split, f'{dataset} cell line not present in the candidate evaluation split')
    if dataset != 'GDSC':
        return 'unsupported dataset'
    path=ROOT/'outputs/model_split_membership.csv'
    if not path.is_file():
        return 'development data; split not recorded'
    stat=path.stat()
    return _split_roles(stat.st_mtime_ns,stat.st_size).get((normalize_id(drug),normalize_id(cell)),'unmeasured pair; no fitting label')

def infer_features(raw, model, metadata):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != len(metadata['feature_names']) or not 1 <= len(raw) <= MAX_BATCH_ROWS:
        raise ValueError('Feature batch has invalid dimensions or exceeds the batch limit.')
    if np.isinf(raw).any() or np.any(np.isnan(raw).mean(axis=1) > .2):
        raise ValueError('Feature batch contains infinite values or too many missing features.')
    scaled = standardize_transform(raw, np.asarray(metadata['imputation_medians']), np.asarray(metadata['scaler_means']), np.asarray(metadata['scaler_scales']))
    if not np.isfinite(scaled).all():
        raise ValueError('Feature scaling produced nonfinite values.')
    if not _INFERENCE_SLOTS.acquire(timeout=10):
        raise RuntimeError('Inference is busy. Retry shortly.')
    try:
        predictions = predict_scaled(model, scaled, batch_size=256)
    finally:
        _INFERENCE_SLOTS.release()
    if not np.isfinite(predictions).all():
        raise RuntimeError('Model returned nonfinite predictions.')
    return predictions, scaled, distribution_warning(scaled)


def predict_pairs(dataset: str, pairs: list[tuple[str, str]]) -> dict:
    dataset = dataset.upper()
    if dataset not in ('GDSC', 'CCLE') or not 1 <= len(pairs) <= 256:
        raise ValueError('Select GDSC or CCLE and supply 1–256 drug/cell pairs.')
    bundles = {name: dataset_resource(name) for name in ('GDSC', 'CCLE')}
    rows = []
    try:
        for drug, cell in pairs:
            route, drug_source, cell_source, cross_source = resolve_pair_sources(
                bundles, drug, cell, dataset
            )
            drug_id = bundles[drug_source].drug_ids[bundles[drug_source].drug_index[normalize_id(drug)]]
            cell_id = bundles[cell_source].cell_ids[bundles[cell_source].cell_index[normalize_id(cell)]]
            raw = pair_features_from_sources(bundles, drug_id, cell_id, drug_source, cell_source)
            observed = None
            observed_source = None
            observation_sources = [route] + [name for name in ('GDSC', 'CCLE') if name != route]
            for observation_source in observation_sources:
                measured = bundles[observation_source].observed_response(drug_id, cell_id)
                if measured is not None:
                    observed = measured
                    observed_source = observation_source
                    break
            rows.append({
                'drug': drug_id,
                'cell': cell_id,
                'route': route,
                'drug_source': drug_source,
                'cell_source': cell_source,
                'cross_source': cross_source,
                'raw': raw,
                'observed': observed,
                'observed_source': observed_source,
            })
    except (KeyError, ValueError) as exc:
        raise ValueError('A drug or cell line is not present in the GDSC or CCLE feature catalogues.') from exc

    predictions = np.empty(len(rows), dtype=np.float32)
    shifted_by_row = np.zeros(len(rows), dtype=bool)
    versions = {}
    for route in sorted({row['route'] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row['route'] == route]
        raw = np.stack([rows[index]['raw'] for index in indices])
        if route == 'CCLE':
            model, metadata, preprocessing, version = candidate_model_resource()
            route_predictions, _, shifted = infer_candidate_features(
                raw,
                bundles['CCLE'].feature_names,
                route,
                [rows[index]['drug'] for index in indices],
                model=model,
                metadata=metadata,
                preprocessing=preprocessing,
                drug_feature_sources=[rows[index]['drug_source'] for index in indices],
                cell_feature_sources=[rows[index]['cell_source'] for index in indices],
                target_sources=[rows[index]['cell_source'] for index in indices],
            )
        else:
            model, metadata, version = model_resource()
            if bundles[route].feature_names != metadata['feature_names']:
                raise ValueError('Dataset feature order does not match the GDSC model.')
            route_predictions, _, shifted = infer_features(raw, model, metadata)
            preprocessing = None
        predictions[indices] = route_predictions
        shifted_by_row[indices] = shifted
        versions[route] = version

    from .ic50 import training_log_ic50_references, ic50_zscore_summary
    gdsc_references = training_log_ic50_references(bundles['GDSC'])
    results = []
    warnings = ['Research-use model; predictions are not clinical recommendations.']
    if 'CCLE' in versions:
        warnings.append('CCLE candidate results are within-source, held-out-cell-line research estimates; CCLE responses from other cell lines were used during training, so this is not independent GDSC-only transfer validation.')
    if any(row['cross_source'] for row in rows):
        warnings.append('At least one prediction combines drug features and cell-line features from different source datasets. The exact cross-source combination was not present in candidate training or held-out evaluation, and an observed response may be unavailable; treat these estimates as exploratory.')
    if shifted_by_row.any():
        warnings.append('Some features are far outside training scaling; this is a heuristic distribution warning.')
    from .evidence import prediction_evidence
    for index, (row, prediction) in enumerate(zip(rows, predictions)):
        actual = row['observed']
        actual = float(actual) if actual is not None and np.isfinite(actual) else None
        comparable = actual is not None and row['observed_source'] == row['route'] and not row['cross_source']
        error = abs(float(prediction) - actual) if comparable else None
        candidate_route = row['route'] == 'CCLE'
        scope = pair_scope(
            row['cell_source'], row['drug'], row['cell'], candidate=candidate_route
        )
        result = {
            'model_route': row['route'],
            'drug': row['drug'],
            'cell': row['cell'],
            'predicted_neglog10_ic50': float(prediction),
            'predicted_ic50_uM_assuming_source_unit': float(10 ** -np.clip(prediction, -20, 20)),
            'observed_neglog10_ic50': actual,
            'observed_response_source': row['observed_source'],
            'absolute_log_error': error,
            'model_split': scope if not row['cross_source'] else f"cross-source feature pair; {scope}",
            'drug_feature_source': row['drug_source'],
            'cell_feature_source': row['cell_source'],
            'cross_source_features': row['cross_source'],
            'observed_response_status': 'measured in a supplied response matrix' if actual is not None else 'no observed response available for this pair',
            'concentration_fold_error': None if error is None else float(10 ** min(error, 20)),
        }
        result.update(ic50_zscore_summary(bundles['GDSC'], row['drug'], float(prediction), actual, gdsc_references))
        from .cell_context import cell_annotation
        result.update(cell_annotation(row['cell']))
        from .readiness import research_applicability
        result.update(research_applicability(row['route'],row['cross_source'],bool(shifted_by_row[index])))
        from .biology import biological_evidence
        biology_summary,_=biological_evidence(row['drug'],row['cell'],actual)
        result.update(biology_summary)
        result['evidence'] = prediction_evidence(
            row['route'], row['drug'], row['cell'], bool(shifted_by_row[index]),
            scope_source=row['cell_source'], candidate=candidate_route,
            drug_feature_source=row['drug_source'], cell_feature_source=row['cell_source'],
            observed_response_source=row['observed_source'],
        )
        results.append(result)
    version = next(iter(versions.values())) if len(versions) == 1 else 'mixed:' + ','.join(sorted(versions))
    return {'dataset': dataset, 'model_version': version, 'model_versions': versions, 'results': results, 'warnings': warnings}
