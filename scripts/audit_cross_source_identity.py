"""Audit existing candidate partitions using supplied DepMap exact model links."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.identity_audit import exact_model_links,audit_membership

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def errors(frame):
    if frame.empty:
        return {'pairs':0,'status':'no qualifying evaluation rows'}
    a=frame.actual_neglog10_ic50.to_numpy(float)
    p=frame.candidate_predicted_neglog10_ic50.to_numpy(float)
    if not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError('Nonfinite saved predictions')
    delta=np.abs(a-p)
    total=float(np.sum((a-a.mean())**2))
    return dict(pairs=len(frame),cells=int(frame.cell.nunique()),
                mae=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta**2))),
                r2=None if total==0 else float(1-np.sum(delta**2)/total),
                median_fold_error=float(10**np.median(delta)))

def main():
    model_path=ROOT/'Model.csv'
    split_path=ROOT/'artifacts/ccle_adapted/split_membership.csv'
    prediction_path=ROOT/'artifacts/ccle_adapted/ccle_heldout_predictions.csv'
    models=pd.read_csv(model_path,usecols=['ModelID','SangerModelID'],dtype=str)
    links=exact_model_links(models)
    splits=pd.read_csv(split_path)
    records=audit_membership(splits,links)
    folder=ROOT/'outputs/readiness_identity';folder.mkdir(exist_ok=True)
    records.to_csv(folder/'test_cell_identity_audit.csv',index=False)
    predictions=pd.read_csv(prediction_path)
    joined=predictions.merge(records.loc[records.dataset.eq('CCLE'),['cell','identity_audit_status']],on='cell',how='left',validate='many_to_one')
    if joined.identity_audit_status.isna().any():
        raise ValueError('Test prediction has no recorded test-cell role')
    grouped={str(status):errors(group) for status,group in joined.groupby('identity_audit_status')}
    result={
        'scope':'Retrospective identity audit of existing candidate evaluation; not new independent validation.',
        'mapping':'Exact unique Model.csv ModelID to SangerModelID; no fuzzy names. Source metadata is supplied, not independently authenticated.',
        'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (model_path,split_path,prediction_path)},
        'unique_exact_links':len(links),
        'test_cell_status_counts':records.groupby(['dataset','identity_audit_status']).size().rename('cells').reset_index().to_dict('records'),
        'CCLE_saved_test_metrics_by_identity_status':grouped,
        'limitations':[
            'Unresolved identities cannot be counted as independent.',
            'An absent counterpart does not rule out unrecorded aliases, donor relationships or provenance errors.',
            'These subsets were selected retrospectively and must not be used to tune a model then claim independent final performance.',
            'Any exposed test cells weaken claims of globally unseen biological cell lines; source-specific assay holdout remains a different question.',
        ],
    }
    (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
