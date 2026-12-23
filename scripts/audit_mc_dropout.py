"""Retrospective dropout draw-range check; never calibrates clinical trust badges."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.inference import dataset_resource,model_resource,infer_features
from pathdsp.uncertainty import mc_dropout

def main():
    torch.set_num_threads(2)
    frame=pd.read_csv(ROOT/'outputs/holdout_predictions.csv').sample(n=256,random_state=42).reset_index(drop=True)
    bundle=dataset_resource('GDSC');model,metadata,_=model_resource()
    raw=np.stack([bundle.pair_features(r.drug,r.cell) for r in frame.itertuples(index=False)])
    before,scaled,_=infer_features(raw,model,metadata)
    result=mc_dropout(model,scaled,passes=30,seed=42)
    after,_,_=infer_features(raw,model,metadata)
    np.testing.assert_array_equal(before,after)
    frame['deterministic_prediction']=before;frame['mc_mean']=result['mean'];frame['mc_sd']=result['sd']
    frame['mc_draw_q025']=result['low'];frame['mc_draw_q975']=result['high']
    frame['observed_inside_draw_range']=(frame.actual_neglog10_ic50>=result['low'])&(frame.actual_neglog10_ic50<=result['high'])
    from scipy.stats import spearmanr
    error=np.abs(before-frame.actual_neglog10_ic50.to_numpy())
    summary={'n':len(frame),'passes':30,'seed':42,'draw_range_observed_fraction':float(frame.observed_inside_draw_range.mean()),
        'median_draw_range_width':float(np.median(result['high']-result['low'])),
        'spearman_mc_sd_absolute_error':float(spearmanr(result['sd'],error).statistic),
        'status':'Retrospective diagnostic on a historically reused holdout subset, not independent calibration. No clinical trust badges assigned.',
        'deterministic_predictions_unchanged':True,'model_sha256':hashlib.sha256((ROOT/'artifacts/model.pt').read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256((ROOT/'outputs/holdout_predictions.csv').read_bytes()).hexdigest()}
    folder=ROOT/'outputs/mc_dropout_audit';folder.mkdir(exist_ok=True)
    frame.to_csv(folder/'sampled_results.csv',index=False)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
