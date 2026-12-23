"""Reproduce scientific edge cases without changing checkpoints or observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import numpy as np
import pandas as pd
from pathdsp.inference import dataset_resource,predict_pairs
from pathdsp.ic50 import concentration_from_target

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs'/'transformation';out.mkdir(exist_ok=True)
bundles={source:dataset_resource(source) for source in ('GDSC','CCLE')}
coverage=[]
for source,b in bundles.items():
    for drug in b.drug_ids:
        for cell in b.cell_ids:
            measured=b.observed_response(drug,cell)
            if measured is None:
                # Both identifiers have aligned feature rows; this is a missing
                # response in the supplied matrix, not a missing feature pair.
                row_present=drug in b.response.index
                col_present=cell in b.response.columns
                reason='empty response entry' if row_present and col_present else 'identifier absent from response matrix'
                coverage.append({'dataset':source,'drug':drug,'cell':cell,'status':reason})
pd.DataFrame(coverage).to_csv(out/'missing_response_inventory.csv',index=False)
start=time.perf_counter()
pairs=[('Afatinib','ACH-000681'),('Nutlin-3a (-)','ACH-000838'),('Trametinib','ACH-000311'),('Dabrafenib','ACH-000681')]
response=predict_pairs('GDSC',pairs)
duration=time.perf_counter()-start
metadata_path=ROOT/'Model.csv'
cell_identity=[]
if metadata_path.is_file():
    model=pd.read_csv(metadata_path,low_memory=False)
    cols=[x for x in ['ModelID','CellLineName','CCLEName','SangerModelID','COSMICID'] if x in model]
    cell_identity=model.loc[model.ModelID.eq('ACH-000681'),cols].fillna('').to_dict('records')
timings=[]
for _ in range(5):
    start=time.perf_counter();predict_pairs('GDSC',pairs);timings.append(time.perf_counter()-start)
report={'checkpoint_sha256':{name:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for name,path in
    [('GDSC','artifacts/model.pt'),('candidate','artifacts/ccle_adapted/model.pt')]},
    'cell_identity':cell_identity,'examples':response,'missing_response_counts':pd.DataFrame(coverage).groupby(['dataset','status']).size().to_dict() if coverage else {},
    'round_trip_max_error':max(abs(concentration_from_target(-np.log10(x))-x) for x in [.001,.1,1,8,13.77,1000]),
    'batch_four_pairs_cold_seconds':duration,'batch_four_pairs_warm_seconds':timings,
    'limitations':['Cross-source feature pairs have no matching held-out evaluation.',
        'Cell metadata are user-supplied; no new external alias assertion is made.',
        'Original assay units/protocols are unverified; concentrations assume source μM.',
        'Measurements at CCLE boundary may be censored; displayed observed values are retained.']}
report['missing_response_counts']={str(k):int(v) for k,v in report['missing_response_counts'].items()}
(out/'scientific_audit.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
print(json.dumps({k:report[k] for k in ('cell_identity','missing_response_counts','round_trip_max_error','batch_four_pairs_warm_seconds')},indent=2))
