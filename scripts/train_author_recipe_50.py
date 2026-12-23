"""Budget-limited author-recipe GDSC experiment with epoch-level resume, not a serving-model installer."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.model import PathDSPFNN
from scripts.compare_training_50 import metrics, predict, save_json


def rmse_loss(prediction, actual):
    if prediction.shape != actual.shape:
        raise ValueError('Prediction/target shape mismatch; broadcasting is forbidden.')
    return torch.sqrt(torch.nn.functional.mse_loss(prediction, actual) + 1e-6)


def make_model(inputs, dropout):
    model = PathDSPFNN(inputs)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.kaiming_uniform_(layer.weight)
            torch.nn.init.constant_(layer.bias, .01)
        if isinstance(layer, torch.nn.Dropout):
            layer.p = dropout
    return model


def atomic_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'app_data/author_recipe_inputs.npz')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--max-new-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 50 or args.max_new_epochs < 0 or args.batch_size < 1 or not 0 < args.dropout < 1:
        raise ValueError('Invalid epoch ceiling, work chunk, batch size or dropout.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use a fresh CPU run or wait for GPU access.')
    if args.output.resolve() == ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:
        raise ValueError('Serving artifacts are protected; choose a research output directory.')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        features = (data['X'].copy() if 'X' in data else np.concatenate(
            [data['drug_features'][data['drug_row']], data['cell_features'][data['cell_row']]], axis=1))
        y = data['y'].copy()
        meta = pd.DataFrame({'drug':data['drug'], 'cell':data['cell']})
        names = data['feature_names'].tolist()
    if not np.isfinite(features).all() or not np.isfinite(y).all() or meta.duplicated().any():
        raise ValueError('Expected finite author-prepared inputs and unique drug/cell pairs.')
    development, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=args.seed)
    # Matches the prior holdout's seed+fold inner split, so response rows remain comparable.
    fit, tune = train_test_split(development, test_size=.1, random_state=args.seed+1)
    config = dict(seed=args.seed, max_epochs=args.epochs, batch_size=args.batch_size, dropout=args.dropout,
                  device=args.device, learning_rate=.0004, weight_decay=.00001, optimizer='Adam',
                  loss='sqrt(batch MSE + 1e-6)', initialization='Kaiming uniform; bias 0.01',
                  gradient_clip='value +/-5', patience=30, input_handling='Author-prepared values; no additional scaling',
                  checkpoint_selection='Whole inner-tuning RMSE; never test RMSE', feature_names=names,
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [Path(__file__),ROOT/'pathdsp/model.py',ROOT/'scripts/compare_training_50.py']},
                  torch_version=str(torch.__version__),
                  scope='Budget-limited author-inspired recipe, 50-epoch maximum; random pair holdout, '
                        'not original repeated CV or clinical validation. Prepared-input transformation provenance is limited.')
    protocol_path = args.output/'protocol.json'
    if protocol_path.exists():
        if not args.resume:
            raise ValueError('Existing experiment: use resume with matching settings or a new folder.')
        previous = json.loads(protocol_path.read_text())
        if previous != config:
            raise ValueError('Resume settings/data/code differ; keep the original setup or use a new folder.')
    else:
        if args.output.exists():
            raise ValueError('Use a fresh experiment directory.')
        args.output.mkdir(parents=True)
        save_json(protocol_path, config)
        membership = meta.copy()
        membership['role'] = ''
        for role, indices in [('fit',fit),('tune',tune),('test',test)]:
            membership.loc[indices,'role'] = role
        membership.to_csv(args.output/'membership.csv', index=False)
    if args.plan_only:
        print(f'One model; at most {args.epochs} epochs; {len(fit)} fitting rows; '
              f'{int(np.ceil(len(fit)/args.batch_size))} optimizer steps/epoch. No training started.', flush=True)
        return
    checkpoint = args.output/'last_epoch.pt'
    generator = torch.Generator().manual_seed(args.seed)
    model = make_model(features.shape[1], args.dropout).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0004, weight_decay=.00001)
    epoch, best, stale, best_state, history = 0, float('inf'), 0, None, []
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        epoch, best, stale = saved['epoch'], saved['best'], saved['stale']
        best_state, history = saved['best_state'], saved['history']
        generator.set_state(saved['generator'].cpu())
        torch.set_rng_state(saved['cpu_rng'].cpu())
        if args.device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        print('Resumed at completed epoch', epoch, flush=True)
    # Keep the fitting tensor on the training device to avoid thousands of small CPU/GPU copies.
    train_x = torch.tensor(features[fit], device=args.device)
    train_y = torch.tensor(y[fit,None], device=args.device)
    new_epochs = 0
    while epoch < args.epochs and stale < 30:
        started = time.monotonic()
        model.train()
        order = torch.randperm(len(fit), generator=generator).to(args.device)
        total, batches = 0., 0
        for start in range(0,len(fit),args.batch_size):
            indices = order[start:start+args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = rmse_loss(model(train_x[indices]),train_y[indices])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; retain previous epoch checkpoint for diagnosis.')
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(),5)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        score = metrics(y[tune],predict(model,features[tune],args.device))['rmse']
        epoch += 1
        if not np.isfinite(score):
            raise ValueError('Nonfinite tuning score.')
        if score < best:
            best, stale, best_state = score, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        history.append(dict(epoch=epoch,mean_training_batch_rmse=total/batches,
                            tuning_rmse=float(score),seconds=time.monotonic()-started))
        atomic_checkpoint(checkpoint,dict(epoch=epoch,best=float(best),stale=stale,model=model.state_dict(),
                          optimizer=optimizer.state_dict(),best_state=best_state,history=history,
                          generator=generator.get_state(),cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state() if args.device=='cuda' else torch.empty(0,dtype=torch.uint8)))
        pd.DataFrame(history).to_csv(args.output/'history.csv',index=False)
        save_json(args.output/'status.json',dict(completed_epochs=epoch,best_tuning_rmse=float(best),
                  training_complete=epoch>=args.epochs or stale>=30))
        print(f'Epoch {epoch}/{args.epochs}: tuning RMSE={score:.6f}, best={best:.6f}, '
              f'seconds={history[-1]["seconds"]:.1f}; checkpoint saved.',flush=True)
        new_epochs += 1
        if args.max_new_epochs and new_epochs >= args.max_new_epochs and epoch<args.epochs and stale<30:
            print('Epoch chunk saved. Run again with resume. Test metrics withheld until completion.',flush=True)
            return
    model.load_state_dict(best_state)
    rows = []
    for role, indices in [('tune',tune),('test',test)]:
        values = predict(model,features[indices],args.device)
        table = meta.iloc[indices].copy()
        table['actual_neglog10_ic50'],table['prediction'] = y[indices],values
        table.to_csv(args.output/f'{role}_predictions.csv',index=False)
        rows.append(dict(split=role,**metrics(y[indices],values)))
    torch.save({k:v.detach().cpu() for k,v in best_state.items()},args.output/'best_model.pt')
    pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False)
    save_json(args.output/'completion.json',dict(completed_epochs=epoch,
        best_epoch=int(min(history,key=lambda row:row['tuning_rmse'])['epoch']),
        file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in args.output.iterdir() if p.name!='completion.json' and p.is_file()}))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
