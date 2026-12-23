"""Evaluate forced GDSC drug features on genuine held-out CCLE measurements.

This covers shared drug names only and cannot validate GDSC-only drugs on CCLE.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathdsp.inference import dataset_resource,candidate_model_resource,infer_candidate_features,candidate_target_reference
from pathdsp.data import normalize_id,pair_features_from_sources

ROOT=Path(__file__).resolve().parents[1]
bundles={name:dataset_resource(name) for name in ('GDSC','CCLE')}
gd,cc=bundles['GDSC'],bundles['CCLE']
model,metadata,prep,version=candidate_model_resource()
split=pd.read_csv(ROOT/'artifacts/ccle_adapted/split_membership.csv')
test_cells=set(split.loc[(split.dataset=='CCLE')&(split.model_split=='test'),'cell'].map(normalize_id))
shared=set(gd.drug_index)&set(cc.drug_index)
rows=[row for row in cc.meta.itertuples() if normalize_id(row.drug) in shared and normalize_id(row.cell) in test_cells]
predicted=[]
for start in range(0,len(rows),256):
    batch=rows[start:start+256]
    raw=np.stack([pair_features_from_sources(bundles,row.drug,row.cell,'GDSC','CCLE') for row in batch])
    values,_,_=infer_candidate_features(raw,cc.feature_names,'CCLE',[row.drug for row in batch],
        drug_feature_sources=['GDSC']*len(batch),cell_feature_sources=['CCLE']*len(batch),target_sources=['CCLE']*len(batch))
    predicted.extend(values.tolist())
frame=pd.DataFrame({'drug':[row.drug for row in rows],'cell':[row.cell for row in rows],
    'observed':[cc.observed_response(row.drug,row.cell) for row in rows],'predicted':predicted})
def metrics(frame):
    return {'n':len(frame),'mae':float(mean_absolute_error(frame.observed,frame.predicted)),
        'rmse':float(np.sqrt(mean_squared_error(frame.observed,frame.predicted))),
        'r2':float(r2_score(frame.observed,frame.predicted))}
report={'scope':'Post-development diagnostic on candidate-held-out CCLE cell lines, using GDSC drug features. Not an untouched final certification.',
    'model_version':version,'shared_name_drugs':sorted(shared),'metrics':metrics(frame),
    'per_drug':{drug:metrics(group) for drug,group in frame.groupby('drug')},
    'limitations':['Name matching is not independent structure identity verification.',
        'Only overlapping drugs are evaluated. Afatinib and other GDSC-only drugs remain unvalidated for CCLE.',
        'This evaluation does not establish clinical validity or source assay equivalence.']}
baseline=frame.copy()
baseline['predicted']=[candidate_target_reference(metadata,'CCLE',drug)['mean'] for drug in frame.drug]
report['training_only_per_drug_mean_baseline']=metrics(baseline)
model_path=ROOT/'Model.csv'
if model_path.is_file():
    identities=pd.read_csv(model_path,usecols=['ModelID','OncotreeLineage']).drop_duplicates('ModelID')
    frame=frame.merge(identities,left_on='cell',right_on='ModelID',how='left',validate='many_to_one')
    lineage=[]
    for name,group in frame.groupby('OncotreeLineage'):
        if len(group)>=2:lineage.append({'lineage':name,**metrics(group)})
    pd.DataFrame(lineage).to_csv(ROOT/'outputs/transformation/cross_source_lineage_metrics.csv',index=False)
out=ROOT/'outputs/transformation';out.mkdir(exist_ok=True)
frame.to_csv(out/'cross_source_heldout_predictions.csv',index=False)
(out/'cross_source_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
