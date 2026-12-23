"""Training-only response baselines and relative-response diagnostics."""
import numpy as np
import pandas as pd

def fit_baselines(meta,targets):
    values=np.asarray(targets,dtype=float)
    if len(meta)!=len(values) or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('At least two finite aligned fitting responses are required.')
    frame=meta[['drug','cell']].copy();frame['target']=values
    return {'mean':float(values.mean()),'sd':float(values.std(ddof=0)),
            'drug_mean':frame.groupby('drug').target.mean().to_dict(),
            'drug_sd':frame.groupby('drug').target.std(ddof=0).to_dict(),
            'cell_mean':frame.groupby('cell').target.mean().to_dict()}

def baseline_predictions(meta,stats):
    drug=meta.drug.map(stats['drug_mean']).fillna(stats['mean']).to_numpy(float)
    cell=meta.cell.map(stats['cell_mean']).fillna(stats['mean']).to_numpy(float)
    return {'global_mean':np.full(len(meta),stats['mean']),
            'drug_mean':drug,'cell_mean':cell,'additive_means':drug+cell-stats['mean']}

def relative_response(targets,meta,stats):
    """Project convention: lower log concentration is negative; never fit test labels."""
    mean=meta.drug.map(stats['drug_mean']).fillna(stats['mean']).to_numpy(float)
    sd=meta.drug.map(stats['drug_sd']).to_numpy(dtype=float,copy=True)
    fallback=~np.isfinite(sd)|(sd<=1e-12)
    if fallback.any() and (not np.isfinite(stats['sd']) or stats['sd']<=1e-12):
        raise ValueError('No positive fitting spread for relative-response evaluation.')
    sd[fallback]=stats['sd']
    return (mean-np.asarray(targets,dtype=float))/sd,int(fallback.sum())

def metrics(actual,predicted):
    a,p=np.asarray(actual,float),np.asarray(predicted,float)
    if a.shape!=p.shape or not len(a) or not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError('Metrics require finite aligned nonempty predictions.')
    error=a-p;denominator=float(np.sum((a-a.mean())**2))
    return {'n':len(a),'mae':float(np.mean(np.abs(error))),
            'rmse':float(np.sqrt(np.mean(error**2))),
            'r2':None if denominator<=1e-20 else float(1-np.sum(error**2)/denominator)}
