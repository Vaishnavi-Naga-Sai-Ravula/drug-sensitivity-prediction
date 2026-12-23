"""Evaluate a validation-tuned FNN/XGBoost blend on the historical GDSC split."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.inference import infer_features, model_resource
from pathdsp.model import regression_metrics
from pathdsp.validation import MAX_BATCH_ROWS

OUTPUT = ROOT / 'outputs' / 'milestone_comparison'


def main():
    torch.set_num_threads(2)
    bundle = build_dataset('GDSC')
    membership = pd.read_csv(ROOT / 'outputs/model_split_membership.csv')
    keys = ['drug', 'cell']
    roles = bundle.meta[keys].merge(membership, on=keys, how='left', validate='one_to_one')
    assert set(roles.model_split) == {'fit', 'validation', 'holdout'}
    fit, valid, test = [np.flatnonzero(roles.model_split.eq(role)) for role in ('fit', 'validation', 'holdout')]
    model, metadata, _ = model_resource()
    tree = XGBRegressor(n_estimators=1400, max_depth=7, learning_rate=.04, subsample=.85, colsample_bytree=.35,
                        reg_lambda=4, n_jobs=4, random_state=42, tree_method='hist', early_stopping_rounds=35)
    tree.fit(bundle.X[fit], bundle.y[fit], eval_set=[(bundle.X[valid], bundle.y[valid])], verbose=100)

    def predict(rows):
        return np.concatenate([infer_features(bundle.X[rows[start:start + MAX_BATCH_ROWS]], model, metadata)[0]
                               for start in range(0, len(rows), MAX_BATCH_ROWS)])

    fnn_valid = predict(valid)
    tree_valid = tree.predict(bundle.X[valid])
    diff = tree_valid - fnn_valid
    weight = float(np.clip((bundle.y[valid] - fnn_valid) @ diff / (diff @ diff), 0, 1))
    fnn_test = predict(test)
    tree_test = tree.predict(bundle.X[test])
    actual = bundle.y[test]
    blend = fnn_test + weight * (tree_test - fnn_test)
    frame = bundle.meta.iloc[test].copy()
    frame['actual_neglog10_ic50'] = actual
    frame['released_fnn'] = fnn_test
    frame['xgboost'] = tree_test
    frame['validation_selected_blend'] = blend
    frame['blend_minus_fnn_absolute_error'] = np.abs(blend - actual) - np.abs(fnn_test - actual)
    frame.to_csv(OUTPUT / 'gdsc_error_reduction_pairs.csv', index=False)
    summary = []
    for name, values in [('Released FNN', fnn_test), ('XGBoost', tree_test), ('Validation-selected blend', blend)]:
        metrics = regression_metrics(actual, values, None)
        rmse = metrics['rmse_neglog10_ic50']
        summary.append({'method': name, 'pairs': len(test), 'mae': metrics['mae_neglog10_ic50'],
                        'mse': rmse ** 2, 'rmse': rmse, 'r2': metrics['r2'], 'pcc': metrics['pearson_r']})
    pd.DataFrame(summary).to_csv(OUTPUT / 'gdsc_error_reduction.csv', index=False)
    protocol = dict(fit_pairs=len(fit), validation_pairs=len(valid), test_pairs=len(test), xgboost_weight=weight,
                    selected_tree_rounds=tree.best_iteration + 1,
                    scope='Retrospective historical GDSC pair split, previously used for model comparisons.')
    (OUTPUT / 'gdsc_error_reduction_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(protocol, pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
