"""Portable BIOVYRA dropout experiment; never writes serving artifacts.

Input NPZ: X, y, drug, cell, feature_names (no pickled objects).
This is a controlled BIOVYRA recipe comparison, not exact paper replication.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def partition(n, groups, seed):
    rows = np.arange(n)
    if groups is None:
        development, test = train_test_split(rows, test_size=.2, random_state=seed)
        fit, valid = train_test_split(development, test_size=.125, random_state=seed + 1)
    else:
        development, test = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(rows, groups=groups))
        a, b = next(GroupShuffleSplit(1, test_size=.125, random_state=seed + 1).split(development, groups=groups[development]))
        fit, valid = development[a], development[b]
    return fit, valid, test


def network(n, dropout):
    layers = []
    for width in (1000, 800, 500, 100):
        layers.extend([torch.nn.Linear(n, width), torch.nn.ELU(), torch.nn.Dropout(dropout)])
        n = width
    layers.append(torch.nn.Linear(n, 1))
    model = torch.nn.Sequential(*layers)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.kaiming_uniform_(layer.weight)
            torch.nn.init.constant_(layer.bias, .01)
    return model


def predict(model, x, device, stochastic=False):
    model.eval()
    if stochastic:
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.train()
    result = []
    with torch.no_grad():
        for chunk in np.array_split(x, max(1, int(np.ceil(len(x)/512)))):
            result.append(model(torch.from_numpy(chunk).to(device)).flatten().cpu().numpy())
    model.eval()
    return np.concatenate(result)


def metrics(y, p):
    return dict(mae=float(mean_absolute_error(y, p)), mse=float(mean_squared_error(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))), r2=float(r2_score(y, p)),
                pcc=float(np.corrcoef(y, p)[0, 1]) if np.std(y) and np.std(p) else None,
                median_concentration_fold_error=float(np.median(10.**np.minimum(np.abs(y-p), 20))))


def run(data, output, rates=(.1, .2), seeds=(42, 43, 44), epochs=100,
        patience=15, passes=30, split='pair'):
    if output.exists():
        raise ValueError('Choose a new output folder to preserve previous experiments.')
    if epochs < 1 or patience < 1 or passes < 2 or not rates or not seeds or any(not 0 <= p < 1 for p in rates):
        raise ValueError('Invalid experiment settings.')
    z = np.load(data, allow_pickle=False)
    x = z['X'].astype('float32'); y = z['y'].astype('float32').reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError('Invalid feature/response dimensions or response values.')
    groups = None if split == 'pair' else z[split].astype(str)
    output.mkdir(parents=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    protocol = dict(input_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        rates=list(rates), seeds=list(seeds), epochs=epochs, patience=patience, mc_passes=passes,
        split=split, target='negative base-10 log IC50; source concentration units retained',
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, device=str(device),
        recipe='BIOVYRA Kaiming/Adam/RMSE, batch256, lr0.0004, weight_decay1e-5; fit-only preprocessing',
        scope='Historical prepared data, not independent or clinical validation. Grouped holdouts are not exhaustive LODO/LOCO.',
        selection='Mean validation RMSE across seeds only; test opened after rate selection. No serving replacement.',
        completed=False)
    (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    validations=[]; prepared={}
    for seed in seeds:
        fit, valid, test = partition(len(y), groups, seed)
        clean = np.where(np.isfinite(x), x, np.nan)
        med = np.nanmedian(clean[fit], axis=0); med=np.where(np.isfinite(med),med,0)
        clean=np.where(np.isfinite(x),x,med)
        mean=clean[fit].mean(0); sd=clean[fit].std(0); sd=np.where(sd<1e-8,1,sd)
        scaled=((clean-mean)/sd).astype('float32')
        prepared[seed]=(scaled,test)
        membership=pd.DataFrame({'row':np.arange(len(y)), 'drug':z['drug'], 'cell':z['cell'], 'role':'fit'})
        membership.loc[valid,'role']='validation'; membership.loc[test,'role']='test'
        membership.to_csv(output/f'membership_seed{seed}.csv',index=False)
        for rate in rates:
            torch.manual_seed(seed); np.random.seed(seed)
            if device.type=='cuda': torch.cuda.manual_seed_all(seed)
            model=network(x.shape[1],rate).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=.0004,weight_decay=1e-5)
            generator=torch.Generator().manual_seed(seed)
            loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(scaled[fit]),torch.from_numpy(y[fit,None])),batch_size=256,shuffle=True,generator=generator)
            best=float('inf'); stale=0; state=None; history=[]
            for epoch in range(epochs):
                model.train()
                for xb,yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss=torch.sqrt(torch.nn.functional.mse_loss(model(xb.to(device)),yb.to(device))+1e-6)
                    loss.backward(); torch.nn.utils.clip_grad_value_(model.parameters(),5); optimizer.step()
                score=metrics(y[valid],predict(model,scaled[valid],device))['rmse']
                history.append(dict(epoch=epoch+1,validation_rmse=score))
                if score < best-1e-5: best=score; state=copy.deepcopy(model.state_dict()); stale=0
                else: stale+=1
                if stale>=patience: break
            tag=f'p{rate:g}_seed{seed}'
            torch.save(state,output/f'{tag}.pt')
            np.savez_compressed(output/f'preprocessing_seed{seed}.npz',medians=med,means=mean,scales=sd,feature_names=z['feature_names'])
            pd.DataFrame(history).to_csv(output/f'{tag}_history.csv',index=False)
            validations.append(dict(dropout=rate,seed=seed,validation_rmse=best,epochs=len(history)))
            pd.DataFrame(validations).to_csv(output/'validation_metrics.csv',index=False)
            print(tag, 'validation RMSE',best,flush=True)
    validation=pd.DataFrame(validations)
    selected=float(validation.groupby('dropout').validation_rmse.mean().idxmin())
    protocol['selected_dropout']=selected
    # Persist selection before examining test predictions.
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    results=[]
    for seed in seeds:
        scaled,test=prepared[seed]
        for rate in rates:
            tag=f'p{rate:g}_seed{seed}'
            model=network(x.shape[1],rate).to(device)
            model.load_state_dict(torch.load(output/f'{tag}.pt',map_location=device,weights_only=True))
            det=predict(model,scaled[test],device)
            torch.manual_seed(seed+10000)
            draws=np.stack([predict(model,scaled[test],device,True) for _ in range(passes)])
            mu=draws.mean(0); sd=draws.std(0,ddof=1); low=mu-1.96*sd; high=mu+1.96*sd
            result=pd.DataFrame(dict(row=test,drug=z['drug'][test],cell=z['cell'][test],actual=y[test],deterministic=det,mc_mean=mu,mc_sd=sd,mc_lower=low,mc_upper=high,det_abs_error=np.abs(y[test]-det),mc_abs_error=np.abs(y[test]-mu)))
            result['mc_improved']=result.mc_abs_error < result.det_abs_error
            result.to_csv(output/f'{tag}_pairs.csv',index=False)
            for method,pred in [('deterministic',det),('mc_mean',mu)]:
                results.append(dict(dropout=rate,seed=seed,method=method,selected_rate=rate==selected,
                    **metrics(y[test],pred),mc_normal_band_coverage=float(np.mean((y[test]>=low)&(y[test]<=high))),
                    mc_mean_band_width=float(np.mean(high-low))))
    frame=pd.DataFrame(results); frame.to_csv(output/'test_metrics.csv',index=False)
    frame.groupby(['dropout','method'])[['mae','mse','rmse','r2','mc_normal_band_coverage','mc_mean_band_width']].agg(['mean','std']).to_csv(output/'test_summary.csv')
    if .1 in rates and .2 in rates:
        for seed in seeds:
            a=pd.read_csv(output/f'p0.1_seed{seed}_pairs.csv'); b=pd.read_csv(output/f'p0.2_seed{seed}_pairs.csv')
            paired=a[['row','drug','cell','actual','det_abs_error']].merge(b[['row','det_abs_error']],on='row',validate='one_to_one',suffixes=('_p01','_p02'))
            paired['error_reduction_p02']=paired.det_abs_error_p01-paired.det_abs_error_p02
            paired.to_csv(output/f'dropout_paired_seed{seed}.csv',index=False)
    protocol['completed']=True
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return frame


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rates',type=float,nargs='+',default=[.1,.2]); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=15)
    p.add_argument('--passes',type=int,default=30); p.add_argument('--split',choices=['pair','drug','cell'],default='pair')
    a=p.parse_args(); print(run(a.data,a.output,a.rates,a.seeds,a.epochs,a.patience,a.passes,a.split).to_string(index=False))
