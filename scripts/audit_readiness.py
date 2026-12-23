"""Descriptive saved evidence, not clinical certification."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.readiness import intended_use_status

def summarize(path,prediction):
    frame=pd.read_csv(path)
    a=frame.actual_neglog10_ic50.to_numpy(dtype=float)
    p=frame[prediction].to_numpy(dtype=float)
    if not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError('Nonfinite evaluation values')
    e=np.abs(a-p); total=float(np.sum((a-a.mean())**2))
    return dict(source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=len(a),mae_neglog10=float(e.mean()),rmse_neglog10=float(np.sqrt(np.mean(e**2))),r2=None if total==0 else float(1-np.sum(e**2)/total),median_fold_error=float(10**np.median(e)),fraction_over_2fold_error=float(np.mean(e>np.log10(2))),fraction_over_10fold_error=float(np.mean(e>1)),absolute_log_error_95th_percentile=float(np.quantile(e,.95)))

if __name__=='__main__':
    result=intended_use_status()
    result['saved_evaluation']={
        'GDSC_reused_pair_holdout':summarize(ROOT/'outputs/holdout_predictions.csv','predicted_neglog10_ic50'),
        'GDSC_only_external_CCLE':summarize(ROOT/'outputs/ccle_external_predictions.csv','predicted_neglog10_ic50'),
        'joint_candidate_CCLE_cell_holdout':summarize(ROOT/'artifacts/ccle_adapted/ccle_heldout_predictions.csv','candidate_predicted_neglog10_ic50')}
    (ROOT/'outputs/readiness_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
