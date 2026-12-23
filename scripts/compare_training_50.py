"""Adam/AdamW and dropout comparison with a maximum of 50 epochs and resumable work chunks."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, KFold, LeaveOneGroupOut, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN, standardize_fit, standardize_transform
from pathdsp.uncertainty import mc_dropout


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf8')
    temporary.replace(path)


def completed_fit(path):
    """Accept a completed fit only while every recorded output still matches."""
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding='utf8'))
    for name, expected in record['file_sha256'].items():
        artifact = path.parent / name
        if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Completed experiment output changed or is missing: {artifact}')
    return record['metrics']


def metrics(actual, predicted):
    from scipy.stats import pearsonr
    from sklearn.metrics import r2_score
    error = np.asarray(predicted) - np.asarray(actual)
    return {'pairs': len(error), 'mae': float(np.abs(error).mean()),
            'mse': float((error ** 2).mean()), 'rmse': float(np.sqrt((error ** 2).mean())),
            'r2': float(r2_score(actual, predicted)),
            'pcc': float(pearsonr(actual, predicted).statistic) if np.std(predicted) and np.std(actual) else None}


def partitions(meta, mode, seed, folds):
    rows = np.arange(len(meta))
    if mode == 'holdout':
        fit, test = train_test_split(rows, test_size=.2, random_state=seed)
        yield 1, fit, test
    elif mode == 'cv':
        for index, (fit, test) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(rows), 1):
            yield index, fit, test
    else:
        column = 'drug' if mode in ('lodo', 'drug') else 'cell'
        groups = meta[column].astype(str)
        splitter = LeaveOneGroupOut() if mode in ('lodo', 'loco') else GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        for index, (fit, test) in enumerate(splitter.split(rows, groups=groups), 1):
            yield index, fit, test


def inner_partition(meta, development, mode, seed):
    if mode in ('holdout', 'cv'):
        return train_test_split(development, test_size=.1, random_state=seed)
    column = 'drug' if mode in ('lodo', 'drug') else 'cell'
    groups = meta.iloc[development][column].astype(str)
    fit, tune = next(GroupShuffleSplit(n_splits=1, test_size=.1, random_state=seed).split(development, groups=groups))
    return development[fit], development[tune]


def predict(model, features, device):
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), 512):
            outputs.append(model(torch.tensor(features[start:start + 512], device=device)).flatten().cpu().numpy())
    return np.concatenate(outputs)


def fit_model(features, response, fit, tune, rate, seed, epochs, device, batch_size, optimizer_name="adamw", learning_rate=.0004, weight_decay=.0001):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = PathDSPFNN(features.shape[1])
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = rate
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    model.to(device)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name]
    optimizer = optimizer_class(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(features[fit]), torch.tensor(response[fit, None])),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best = float('inf')
    stale = 0
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item() * len(x)
        score = metrics(response[tune], predict(model, features[tune], device))['rmse']
        history.append({'epoch': epoch + 1, 'training_rmse': float(np.sqrt(total / len(fit))), 'tuning_rmse': score})
        if score < best - 1e-5:
            best = score
            state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        print(f'dropout={rate} epoch={epoch+1} tune_RMSE={score:.5f}', flush=True)
        if stale >= 8:
            break
    model.load_state_dict(state)
    return model.cpu().eval(), history, best


def evaluate(model, features, actual, meta, seed):
    deterministic = predict(model, features, 'cpu')
    rows = meta.reset_index(drop=True).copy()
    rows['actual_neglog10_ic50'] = actual
    rows['deterministic'] = deterministic
    samples = []
    for start in range(0, len(features), 256):
        result = mc_dropout(model, features[start:start + 256], passes=30, seed=seed + start)
        samples.append(pd.DataFrame({key: result[key] for key in ['mean', 'sd', 'low', 'high', 'normal_low', 'normal_high']}))
    sample = pd.concat(samples, ignore_index=True)
    for key in sample:
        rows['mc_' + key] = sample[key]
    rows['deterministic_abs_error'] = np.abs(deterministic - actual)
    rows['mc_abs_error'] = np.abs(rows.mc_mean - actual)
    rows['deterministic_mc_gap'] = np.abs(rows.mc_mean - deterministic)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['holdout', 'cv', 'drug', 'cell', 'lodo', 'loco'], default='holdout')
    parser.add_argument('--rates', type=float, nargs='+', default=[.1, .2])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--resume', action='store_true', help='Continue completed folds from the same experiment configuration.')
    parser.add_argument('--plan-only', action='store_true', help='Record the experiment configuration without training.')
    parser.add_argument('--optimizer', choices=['adam', 'adamw'], default='adamw')
    parser.add_argument('--learning-rate', type=float, default=.0004)
    parser.add_argument('--weight-decay', type=float, default=.0001)
    parser.add_argument('--max-new-fits', type=int, default=0, help='Stop after this many new fits; zero runs all remaining fits.')
    args = parser.parse_args()
    if args.max_new_fits < 0:
        raise ValueError('max-new-fits must be nonnegative.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('Learning rate must be positive and weight decay nonnegative.')
    if any(not 0 < rate < 1 for rate in args.rates) or len(set(args.rates)) != len(args.rates):
        raise ValueError('Distinct dropout rates strictly between zero and one required.')
    if not 1 <= args.epochs <= 50 or args.batch_size < 1 or args.folds < 2 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Invalid experiment dimensions.')
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise ValueError('Choose a new result directory to preserve completed experiments.')
    if args.resume and not (output/'protocol.json').is_file():
        raise ValueError('Resume requires the original experiment protocol.json.')
    if output == ROOT/'artifacts' or ROOT/'artifacts' in output.parents:
        raise ValueError('Choose an experiment directory outside serving artifacts.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Select a GPU runtime or CPU.')
    torch.set_num_threads(2)
    bundle = build_dataset('GDSC')
    external = build_dataset('CCLE')
    if external.feature_names != bundle.feature_names:
        raise ValueError('External feature order differs.')
    output.mkdir(parents=True, exist_ok=args.resume)
    fold_count = {'cv': args.folds, 'lodo': bundle.meta.drug.nunique(),
                  'loco': bundle.meta.cell.nunique()}.get(args.mode, 1)
    protocol = dict(optimizer=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay, mode=args.mode, rates=args.rates, seeds=args.seeds, max_epochs=args.epochs, device=args.device,
                    folds=args.folds, batch_size=args.batch_size, completed_fits=0,
                    planned_fits=int(fold_count * len(args.rates) * len(args.seeds)),
                    data_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
                    recipe=f'Xavier/{args.optimizer}/MSE; fitting-only median/mean/SD; tuning early stop; 30-pass MC on CPU.',
                    scope='Prepared BIOVYRA features and historically reused datasets; research comparison.',
                    code_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in [Path(__file__),ROOT/'pathdsp/model.py',ROOT/'pathdsp/data.py',ROOT/'pathdsp/uncertainty.py']},
                    feature_names=bundle.feature_names,
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    if args.resume:
        previous = json.loads((output/'protocol.json').read_text(encoding='utf8'))
        for key in ('optimizer','learning_rate','weight_decay','mode','rates','seeds','max_epochs','folds','batch_size','data_sha256','feature_names','recipe','device','code_sha256'):
            if previous.get(key) != protocol[key]:
                raise ValueError(f'Resume configuration mismatch for {key}. Use the original setting or a new directory.')
    else:
        save_json(output/'protocol.json', protocol)
    if args.plan_only:
        print(f"Planned {protocol['planned_fits']} fits. No models trained.", flush=True)
        return
    summary = []
    new_fits = 0
    for seed in args.seeds:
        for fold, development, test in partitions(bundle.meta, args.mode, seed, args.folds):
            fit, tune = inner_partition(bundle.meta, development, args.mode, seed + fold)
            scaler = standardize_fit(bundle.X[fit])
            features = standardize_transform(bundle.X, *scaler)
            ccle_features = standardize_transform(external.X, *scaler)
            membership = bundle.meta.copy()
            membership['role'] = ''
            membership.loc[fit, 'role'] = 'fit'
            membership.loc[tune, 'role'] = 'tune'
            membership.loc[test, 'role'] = 'test'
            membership_path=output/f'seed_{seed}_fold_{fold}_membership.csv'
            if args.resume and membership_path.is_file():
                pd.testing.assert_frame_equal(pd.read_csv(membership_path),membership.reset_index(drop=True),check_dtype=False)
            else:
                membership.to_csv(membership_path, index=False)
            for rate in args.rates:
                prefix = f'seed_{seed}_fold_{fold}_p{rate:g}'
                completion_path = output/f'{prefix}_completed.json'
                existing = completed_fit(completion_path)
                if existing is not None:
                    summary.extend(existing)
                    protocol['completed_fits'] += 1
                    save_json(output/'protocol.json', protocol)
                    print(f'Resumed verified completed fit {prefix}', flush=True)
                    continue
                model, history, tune_rmse = fit_model(features, bundle.y, fit, tune, rate, seed, args.epochs, args.device, args.batch_size, args.optimizer, args.learning_rate, args.weight_decay)
                pd.DataFrame(history).to_csv(output/f'{prefix}_history.csv', index=False)
                torch.save(model.state_dict(), output/f'{prefix}_model.pt')
                np.savez(output/f'{prefix}_scaler.npz', medians=scaler[0], means=scaler[1], scales=scaler[2])
                fit_metrics = []
                for source, x, actual, meta in [
                    ('GDSC', features[test], bundle.y[test], bundle.meta.iloc[test]),
                    ('CCLE', ccle_features, external.y, external.meta)]:
                    rows = evaluate(model, x, actual, meta, seed)
                    rows.to_csv(output/f'{prefix}_{source}_predictions.csv', index=False)
                    for method, column in [('deterministic', 'deterministic'), ('mc_mean', 'mc_mean')]:
                        fit_metrics.append(dict(optimizer=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay, seed=seed, fold=fold, dropout=rate, source=source, method=method,
                            tuning_rmse=tune_rmse, epochs=len(history), **metrics(actual, rows[column]),
                            mean_deterministic_mc_gap=float(rows.deterministic_mc_gap.mean()),
                            mean_mc_sd=float(rows.mc_sd.mean()),
                            mean_draw_width=float((rows.mc_high-rows.mc_low).mean()),
                            mean_normal_width=float((rows.mc_normal_high-rows.mc_normal_low).mean()),
                            empirical_draw_coverage=float(((actual >= rows.mc_low) & (actual <= rows.mc_high)).mean()),
                            normal_range_coverage=float(((actual >= rows.mc_normal_low) & (actual <= rows.mc_normal_high)).mean())))
                files = [path for path in output.glob(prefix+'_*') if path.suffix in ('.csv','.pt','.npz')]
                files.append(output/f'seed_{seed}_fold_{fold}_membership.csv')
                save_json(completion_path, {
                    'metrics': fit_metrics,
                    'file_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                })
                summary.extend(fit_metrics)
                protocol['completed_fits'] += 1
                pd.DataFrame(summary).to_csv(output/'metric_comparison.csv', index=False)
                save_json(output/'protocol.json', protocol)
                new_fits += 1
                if args.max_new_fits and new_fits >= args.max_new_fits and protocol['completed_fits'] < protocol['planned_fits']:
                    print('Work chunk saved. Resume the same configuration to continue; final aggregates await completion.', flush=True)
                    return
    if args.mode == 'cv':
        pooled = []
        for seed in args.seeds:
            for rate in args.rates:
                files = sorted(output.glob(f'seed_{seed}_fold_*_p{rate:g}_GDSC_predictions.csv'))
                rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
                if len(rows) != len(bundle.y) or rows.duplicated(['drug','cell']).any():
                    raise ValueError('Cross-validation predictions must cover each pair exactly once.')
                for method, column in [('deterministic','deterministic'),('mc_mean','mc_mean')]:
                    pooled.append(dict(seed=seed,dropout=rate,method=method,**metrics(rows.actual_neglog10_ic50,rows[column])))
        pd.DataFrame(pooled).to_csv(output/'pooled_oof_metrics.csv',index=False)
    pair_counts = []
    reference_rate = args.rates[0]
    for source in ('GDSC', 'CCLE'):
        for path in sorted(output.glob(f'*_p{reference_rate:g}_{source}_predictions.csv')):
            reference = pd.read_csv(path)
            for rate in args.rates[1:]:
                candidate_path = path.with_name(path.name.replace(f'_p{reference_rate:g}_', f'_p{rate:g}_'))
                candidate = pd.read_csv(candidate_path)
                pd.testing.assert_frame_equal(reference[['drug','cell','actual_neglog10_ic50']],
                                              candidate[['drug','cell','actual_neglog10_ic50']])
                for method in ('deterministic', 'mc_mean'):
                    delta = (candidate[method]-candidate.actual_neglog10_ic50).abs() - (reference[method]-reference.actual_neglog10_ic50).abs()
                    pair_counts.append(dict(comparison_file=candidate_path.name, source=source, method=method,
                        reference_dropout=reference_rate, candidate_dropout=rate, pairs=len(delta),
                        improved=int((delta < -1e-6).sum()), worsened=int((delta > 1e-6).sum()),
                        tied=int((delta.abs() <= 1e-6).sum())))
    pd.DataFrame(pair_counts).to_csv(output/'paired_improvement_counts.csv',index=False)
    pd.DataFrame(summary).to_csv(output/'metric_comparison.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
