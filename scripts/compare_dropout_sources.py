"""Compare identical checkpoints with dropout off/on, and train source-only FNNs."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.data import build_dataset, normalize_id
from pathdsp.identity_audit import globally_grouped_splits, exact_model_links
from pathdsp.inference import (
    candidate_model_resource, candidate_target_reference, infer_candidate_features,
    infer_features, model_resource,
)
from pathdsp.model import (
    _fit_network, predict_scaled, regression_metrics, standardize_fit, standardize_transform,
)
from pathdsp.uncertainty import mc_dropout
from pathdsp.validation import MAX_BATCH_ROWS

OUTPUT = ROOT / 'outputs' / 'milestone_comparison'
SEED = 42


def raw_features(bundle, frame):
    return np.stack([bundle.pair_features(row.drug, row.cell) for row in frame.itertuples()])


def draws(model, scaled, predictions, frame, mean=0.0, scale=1.0):
    parts = []
    for start in range(0, len(frame), 256):
        sample = mc_dropout(model, scaled[start:start + 256], passes=30, seed=SEED + start)
        parts.append(pd.DataFrame({key: sample[key] for key in (
            'mean', 'sd', 'low', 'high', 'normal_low', 'normal_high',
        )}))
    result = frame[['drug', 'cell', 'actual_neglog10_ic50']].reset_index(drop=True).copy()
    result['deterministic'] = predictions
    stats = pd.concat(parts, ignore_index=True)
    for key in ('mean', 'low', 'high', 'normal_low', 'normal_high'):
        result['mc_' + key] = stats[key] * scale + mean
    result['mc_sd'] = stats.sd * scale
    return result


def score(frame, cohort, model_name, alpha=None, radius=None):
    actual = frame.actual_neglog10_ic50
    frame['deterministic_abs_error'] = (frame.deterministic - actual).abs()
    frame['mc_abs_error'] = (frame.mc_mean - actual).abs()
    frame['mc_minus_deterministic_abs_error'] = frame.mc_abs_error - frame.deterministic_abs_error
    delta = frame.mc_minus_deterministic_abs_error
    frame['mc_pair_result'] = np.select([delta < -1e-6, delta > 1e-6], ['Improved', 'Worsened'], default='Tie')
    frame['inside_mc_draw_range'] = actual.between(frame.mc_low, frame.mc_high)
    frame['inside_mc_normal_range'] = actual.between(frame.mc_normal_low, frame.mc_normal_high)
    methods = {'Deterministic': 'deterministic', '30-pass MC mean': 'mc_mean'}
    if alpha is not None:
        frame['tuned_blend'] = frame.deterministic + alpha * (frame.mc_mean - frame.deterministic)
        frame['blend_abs_error'] = (frame.tuned_blend - actual).abs()
        frame['residual_interval_low'] = frame.tuned_blend - radius
        frame['residual_interval_high'] = frame.tuned_blend + radius
        frame['inside_residual_interval'] = actual.between(frame.residual_interval_low, frame.residual_interval_high)
        methods['Validation-selected blend'] = 'tuned_blend'
    frame.insert(0, 'model', model_name)
    frame.insert(0, 'cohort', cohort)
    metrics = []
    for method, column in methods.items():
        values = regression_metrics(actual, frame[column], None)
        row = {
            'cohort': cohort, 'model': model_name, 'method': method, 'pairs': len(frame),
            'mae': values['mae_neglog10_ic50'], 'mse': values['rmse_neglog10_ic50'] ** 2,
            'rmse': values['rmse_neglog10_ic50'], 'r2': values['r2'], 'pcc': values['pearson_r'],
            'spearman': values['spearman_r'], 'mc_weight': alpha if column == 'tuned_blend' else np.nan,
        }
        if column == 'mc_mean':
            row.update(improved=int((delta < -1e-6).sum()), worsened=int((delta > 1e-6).sum()),
                       ties=int((delta.abs() <= 1e-6).sum()), coverage=frame.inside_mc_draw_range.mean(),
                       normal_range_coverage=frame.inside_mc_normal_range.mean(),
                       mean_interval_width=(frame.mc_high - frame.mc_low).mean())
        if column == 'tuned_blend':
            row.update(coverage=frame.inside_residual_interval.mean(), mean_interval_width=2 * radius,
                       improved=int((frame.blend_abs_error - frame.deterministic_abs_error < -1e-6).sum()),
                       worsened=int((frame.blend_abs_error - frame.deterministic_abs_error > 1e-6).sum()))
            row['ties'] = len(frame) - row['improved'] - row['worsened']
        metrics.append(row)
    return frame, metrics


def released_cohorts(bundles):
    model, metadata, _ = model_resource()
    for source, filename in [('GDSC', 'holdout_predictions.csv'), ('CCLE', 'ccle_external_predictions.csv')]:
        frame = pd.read_csv(ROOT / 'outputs' / filename)
        raw = raw_features(bundles[source], frame)
        batches = [infer_features(raw[start:start + MAX_BATCH_ROWS], model, metadata)
                   for start in range(0, len(raw), MAX_BATCH_ROWS)]
        deterministic = np.concatenate([batch[0] for batch in batches])
        scaled = np.concatenate([batch[1] for batch in batches])
        np.testing.assert_allclose(deterministic, frame.predicted_neglog10_ic50, atol=2e-5, rtol=0)
        yield score(draws(model, scaled, deterministic, frame), f'Saved {source}', 'Released GDSC-only FNN')

    model, metadata, prep, _ = candidate_model_resource()
    bundle = bundles['CCLE']
    frame = pd.read_csv(ROOT / 'artifacts/ccle_adapted/ccle_heldout_predictions.csv')
    raw = raw_features(bundle, frame)
    batches = [infer_candidate_features(
        raw[start:start + MAX_BATCH_ROWS], bundle.feature_names, 'CCLE',
        frame.drug.iloc[start:start + MAX_BATCH_ROWS].tolist(),
        model=model, metadata=metadata, preprocessing=prep,
    ) for start in range(0, len(raw), MAX_BATCH_ROWS)]
    deterministic = np.concatenate([batch[0] for batch in batches])
    scaled = np.concatenate([batch[1] for batch in batches])
    np.testing.assert_allclose(deterministic, frame.candidate_predicted_neglog10_ic50, atol=2e-5, rtol=0)
    refs = [candidate_target_reference(metadata, 'CCLE', drug) for drug in frame.drug]
    yield score(draws(model, scaled, deterministic, frame, np.array([r['mean'] for r in refs]),
                      np.array([r['scale'] for r in refs])), 'Saved joint CCLE test', 'Released GDSC+CCLE FNN')


def response_frame(bundle, rows):
    return bundle.meta.iloc[rows].assign(actual_neglog10_ic50=bundle.y[rows])


def predict_cohort(bundle, matrix, rows, model, scaler):
    scaled = standardize_transform(matrix[rows], *scaler)
    return draws(model, scaled, predict_scaled(model, scaled), response_frame(bundle, rows))


def fresh_cohorts(bundles, splits, matrices, epochs):
    for source, bundle in bundles.items():
        fit = splits[source]['train']
        valid = splits[source]['valid']
        valid_cells = sorted(bundle.meta.iloc[valid].cell.unique())
        select_cells, calibration_cells = train_test_split(valid_cells, test_size=.5, random_state=SEED)
        select = valid[bundle.meta.iloc[valid].cell.isin(select_cells)]
        calibration = valid[bundle.meta.iloc[valid].cell.isin(calibration_cells)]
        scaler = standardize_fit(matrices[source][fit])
        model, history = _fit_network(
            standardize_transform(matrices[source][fit], *scaler), bundle.y[fit],
            standardize_transform(matrices[source][select], *scaler), bundle.y[select],
            max_epochs=epochs, seed=SEED,
            progress=lambda ep, total, train, val: print(f'{source} {ep}/{total} RMSE {val:.4f}', flush=True),
        )
        pd.DataFrame(history).to_csv(OUTPUT / f'{source.lower()}_training_history.csv', index=False)
        tune = predict_cohort(bundle, matrices[source], select, model, scaler)
        movement = tune.mc_mean - tune.deterministic
        denominator = float(movement @ movement)
        alpha = float(np.clip((tune.actual_neglog10_ic50 - tune.deterministic) @ movement / denominator, 0, 1)) if denominator else 0.0
        cal = predict_cohort(bundle, matrices[source], calibration, model, scaler)
        residual = (cal.actual_neglog10_ic50 - (cal.deterministic + alpha * (cal.mc_mean - cal.deterministic))).abs()
        k = min(len(residual), math.ceil((len(residual) + 1) * .9))
        radius = float(np.sort(residual)[k - 1])
        train_drugs = {normalize_id(drug) for drug in bundle.meta.iloc[fit].drug}
        for target in bundles:
            rows = splits[target]['test']
            test = predict_cohort(bundles[target], matrices[target], rows, model, scaler)
            test['drug_seen_in_training'] = test.drug.map(normalize_id).isin(train_drugs)
            same_source = target == source
            yield score(test, f'Grouped {target} test', f'Fresh {source}-only FNN',
                        alpha if same_source else None, radius if same_source else None)
        print(f'{source}: {len(fit)} fit / {len(select)} tune / {len(calibration)} calibration pairs. MC weight {alpha:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=35)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    bundles = {source: build_dataset(source) for source in ('GDSC', 'CCLE')}
    links = exact_model_links(pd.read_csv(ROOT / 'Model.csv', usecols=['ModelID', 'SangerModelID']))
    splits = globally_grouped_splits(bundles, links, seed=SEED)
    membership = []
    for source, bundle in bundles.items():
        for role, rows in splits[source].items():
            cells = pd.Series(bundle.meta.iloc[rows].cell.unique())
            identity = cells if source == 'GDSC' else cells.map(links).fillna('CCLE:' + cells)
            membership.append(pd.DataFrame({'dataset': source, 'cell': cells, 'identity': identity, 'role': role}))
    membership = pd.concat(membership, ignore_index=True)
    assert membership.groupby('identity').role.nunique().max() == 1
    membership.to_csv(OUTPUT / 'grouped_cell_membership.csv', index=False)
    shared = [name for name in bundles['GDSC'].feature_names if name in set(bundles['CCLE'].feature_names)]
    matrices = {source: bundle.X[:, [bundle.feature_names.index(name) for name in shared]]
                for source, bundle in bundles.items()}
    cohorts, summary = [], []
    for rows, metrics in released_cohorts(bundles):
        cohorts.append(rows)
        summary.extend(metrics)
        print(rows.cohort.iat[0], len(rows), flush=True)
    for rows, metrics in fresh_cohorts(bundles, splits, matrices, args.epochs):
        cohorts.append(rows)
        summary.extend(metrics)
    pairs = pd.concat(cohorts, ignore_index=True)
    pairs.to_csv(OUTPUT / 'pair_comparison.csv', index=False)
    pd.DataFrame(summary).to_csv(OUTPUT / 'metric_comparison.csv', index=False)
    agreement = []
    same_source = {}
    for target in bundles:
        tested = pairs[pairs.cohort.eq(f'Grouped {target} test')]
        gdsc, ccle = [tested[tested.model.eq(f'Fresh {train}-only FNN')].reset_index(drop=True)
                      for train in bundles]
        same_source[target] = gdsc if target == 'GDSC' else ccle
        pd.testing.assert_frame_equal(gdsc[['drug', 'cell']], ccle[['drug', 'cell']])
        shared_rows = gdsc.drug_seen_in_training.eq(True) & ccle.drug_seen_in_training.eq(True)
        for name, mask in [('All test pairs', np.ones(len(gdsc), dtype=bool)), ('Drug seen by both models', shared_rows)]:
            a, b = gdsc[mask], ccle[mask]
            actual = a.actual_neglog10_ic50
            agreement.append({'comparison': name, 'target': target, 'pairs': len(a),
                              'prediction_pcc': pearsonr(a.deterministic, b.deterministic).statistic,
                              'mean_absolute_prediction_gap': (a.deterministic - b.deterministic).abs().mean(),
                              'gdsc_model_rmse': float(np.sqrt(((a.deterministic - actual) ** 2).mean())),
                              'ccle_model_rmse': float(np.sqrt(((b.deterministic - actual) ** 2).mean()))})
    a, b = [same_source[source].assign(
        identity=lambda f: f.cell if source == 'GDSC' else f.cell.map(links),
        drug_key=lambda f: f.drug.map(normalize_id),
    ).dropna(subset=['identity']) for source in bundles]
    matched = a.merge(b, on=['identity', 'drug_key'], suffixes=('_gdsc', '_ccle'), validate='one_to_one')
    matched.to_csv(OUTPUT / 'matched_assays.csv', index=False)
    if len(matched) > 1:
        agreement.append({'comparison': 'Linked held-out pair, each model on its source assay', 'target': 'GDSC vs CCLE',
                          'pairs': len(matched), 'prediction_pcc': matched.deterministic_gdsc.corr(matched.deterministic_ccle),
                          'observed_pcc': matched.actual_neglog10_ic50_gdsc.corr(matched.actual_neglog10_ic50_ccle),
                          'mean_absolute_prediction_gap': (matched.deterministic_gdsc - matched.deterministic_ccle).abs().mean(),
                          'mean_absolute_observed_gap': (matched.actual_neglog10_ic50_gdsc - matched.actual_neglog10_ic50_ccle).abs().mean()})
    pd.DataFrame(agreement).to_csv(OUTPUT / 'source_agreement.csv', index=False)
    protocol = dict(seed=SEED, passes=30, max_epochs=args.epochs, shared_features=len(shared),
                    split='Globally grouped exact cell links; unmatched biological identities may still overlap.',
                    calibration='90% nominal absolute residual intervals calibrated on a separate group of cells. Pair-level quantile with correlated rows; empirical coverage only.',
                    sources='Cross-source scores use the supplied response scales; assay protocols and ranges may differ.',
                    tie_tolerance=1e-6)
    (OUTPUT / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
