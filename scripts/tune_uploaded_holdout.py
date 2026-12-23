"""CPU diagnostic candidates on uploaded Colab membership; no serving artifacts are changed."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN, standardize_transform
from scripts.compare_training_50 import metrics, predict


def fitting_drug_reference(meta, y, fit, shrinkage=10):
    """Shrink fitting-only drug means; unknown drugs use the fitting global mean."""
    global_mean = float(y[fit].mean())
    frame = meta.iloc[fit][['drug']].copy()
    frame['y'] = y[fit]
    grouped = frame.groupby('drug').y.agg(['sum', 'count'])
    reference = (grouped['sum'] + shrinkage * global_mean) / (grouped['count'] + shrinkage)
    return reference, global_mean


def reference_values(meta, reference, fallback):
    return meta.drug.map(reference).fillna(fallback).to_numpy(dtype=np.float32)


def blend_weight(actual, baseline, other):
    direction = np.asarray(other) - baseline
    denominator = float(direction @ direction)
    return float(np.clip((actual - baseline) @ direction / denominator, 0, 1)) if denominator > 1e-12 else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=1000)
    args = parser.parse_args()
    if args.rounds < 1:
        raise ValueError('Positive round count required.')
    if args.output.exists():
        raise ValueError('Use a fresh output directory to preserve research evidence.')
    torch.set_num_threads(2)
    bundle, external = build_dataset('GDSC'), build_dataset('CCLE')
    data_hash = hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest()
    baselines = []
    membership = None
    with zipfile.ZipFile(args.archive) as archive:
        for name in archive.namelist():
            if not name.endswith('.zip'):
                continue
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
                protocol = json.loads(inner.read('protocol.json'))
                if protocol['mode'] != 'holdout' or protocol['data_sha256'] != data_hash:
                    raise ValueError('Expected matching-data holdout evidence.')
                if protocol['feature_names'] != bundle.feature_names:
                    raise ValueError('Feature order differs.')
                for fn in inner.namelist():
                    if not fn.endswith('_completed.json'):
                        continue
                    manifest = json.loads(inner.read(fn))
                    for filename, expected in manifest['file_sha256'].items():
                        if hashlib.sha256(inner.read(filename)).hexdigest() != expected:
                            raise ValueError('Uploaded completion hash mismatch: '+filename)
                    prefix = fn.removesuffix('_completed.json')
                    seed, fold = prefix.split('_')[1], prefix.split('_')[3]
                    this_membership = pd.read_csv(io.BytesIO(inner.read(f'seed_{seed}_fold_{fold}_membership.csv')))
                    if membership is None:
                        membership = this_membership
                    else:
                        pd.testing.assert_frame_equal(membership, this_membership)
                    score = next(row['tuning_rmse'] for row in manifest['metrics'] if row['source']=='GDSC')
                    baselines.append((score, protocol, prefix,
                                      inner.read(prefix+'_model.pt'), inner.read(prefix+'_scaler.npz')))
    if not baselines:
        raise ValueError('No completed fits in upload.')
    score, protocol, prefix, weights, scaler_bytes = min(baselines, key=lambda row: row[0])
    pd.testing.assert_frame_equal(membership[['drug','cell']], bundle.meta[['drug','cell']], check_dtype=False)
    if membership.duplicated(['drug','cell']).any() or set(membership.role) != {'fit','tune','test'}:
        raise ValueError('Invalid membership.')
    fit, tune, test = [np.flatnonzero(membership.role.eq(role)) for role in ('fit','tune','test')]
    model = PathDSPFNN(bundle.X.shape[1])
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location='cpu', weights_only=True))
    with np.load(io.BytesIO(scaler_bytes)) as scaler:
        scaled = standardize_transform(bundle.X, scaler['medians'], scaler['means'], scaler['scales'])
        external_scaled = standardize_transform(external.X, scaler['medians'], scaler['means'], scaler['scales'])
    fnn = predict(model, scaled, 'cpu')
    fnn_external = predict(model, external_scaled, 'cpu')
    reference, fallback = fitting_drug_reference(bundle.meta, bundle.y, fit)
    offset = reference_values(bundle.meta, reference, fallback)
    external_offset = reference_values(external.meta, reference, fallback)
    args.output.mkdir(parents=True)
    candidates = {'uploaded_fnn': (fnn, fnn_external), 'fitting_drug_mean': (offset, external_offset)}
    tuning_rows = []
    weights_selected = {}
    for depth, child in [(4,10), (7,5)]:
        name = f'drug_centered_xgb_depth{depth}'
        tree = XGBRegressor(n_estimators=args.rounds, max_depth=depth, min_child_weight=child,
                            learning_rate=.04, subsample=.85, colsample_bytree=.5,
                            reg_lambda=5, n_jobs=4, random_state=42,
                            tree_method='hist', early_stopping_rounds=40)
        print('Training', name, flush=True)
        tree.fit(bundle.X[fit], bundle.y[fit]-offset[fit],
                 eval_set=[(bundle.X[tune], bundle.y[tune]-offset[tune])], verbose=200)
        pred = tree.predict(bundle.X) + offset
        pred_external = tree.predict(external.X) + external_offset
        candidates[name] = (pred, pred_external)
        weight = blend_weight(bundle.y[tune], fnn[tune], pred[tune])
        candidates[name+'_blend'] = (fnn+weight*(pred-fnn), fnn_external+weight*(pred_external-fnn_external))
        weights_selected[name] = dict(tree_weight=weight, rounds=tree.best_iteration+1)
        tree.save_model(args.output/(name+'.json'))
    for name, (pred, _) in candidates.items():
        tuning_rows.append(dict(candidate=name, **metrics(bundle.y[tune], pred[tune])))
    tuning = pd.DataFrame(tuning_rows).sort_values('rmse')
    selected = str(tuning.iloc[0].candidate)
    print('Selected using tuning only:', selected, flush=True)
    rows = []
    for name, (pred, pred_external) in candidates.items():
        for source, actual, values, meta in [('GDSC',bundle.y[test],pred[test],bundle.meta.iloc[test]),
                                              ('CCLE',external.y,pred_external,external.meta)]:
            rows.append(dict(candidate=name, selected=name==selected, source=source, **metrics(actual,values)))
            table = meta.copy()
            table['actual_neglog10_ic50'], table['prediction'] = actual, values
            table.to_csv(args.output/f'{name}_{source}_predictions.csv', index=False)
    results = pd.DataFrame(rows)
    results.to_csv(args.output/'evaluation_metrics.csv', index=False)
    tuning.to_csv(args.output/'tuning_metrics.csv', index=False)
    reference.to_csv(args.output/'fitting_drug_reference.csv')
    membership.to_csv(args.output/'membership.csv', index=False)
    (args.output/'protocol.json').write_text(json.dumps(dict(
        archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(), data_sha256=data_hash,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_optimizer=protocol['optimizer'], baseline_prefix=prefix, baseline_tuning_rmse=score,
        selected_candidate=selected, fitting_global_mean=fallback, drug_mean_shrinkage=10,
        weights=weights_selected, fit_pairs=len(fit), tuning_pairs=len(tune), test_pairs=len(test),
        scope='Retrospective known-pair holdout diagnostic. Tuning reused for early stopping/blend selection; '
              'historical test already inspected. No independent superiority or unseen-drug claim. '
              'Drug references and model fits use fitting responses only. No serving checkpoint changed.'), indent=2))
    print(tuning.to_string(index=False), flush=True)
    print(results.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
