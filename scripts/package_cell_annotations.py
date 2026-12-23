"""Package only catalogue-level cell annotations, excluding patient/donor metadata."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.cell_context import build_annotations

if __name__=='__main__':
    source=ROOT/'Model.csv'
    columns=['ModelID','SangerModelID','CellLineName','OncotreeLineage','OncotreePrimaryDisease','OncotreeSubtype','OncotreeCode']
    models=pd.read_csv(source,usecols=columns,dtype=str)
    cells=set()
    for name in ('GDSC','CCLE'):cells.update(build_dataset(name,include_examples=False).cell_ids)
    table=build_annotations(models,cells)
    target=ROOT/'app_data/cell_annotations.csv';table.to_csv(target,index=False)
    provenance={'source':'Supplied Model.csv; DepMap model annotations, version not independently verified',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'packaged_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'matching':'Exact ACH ModelID or SIDM SangerModelID only; conflicting annotations withheld',
        'rows':len(table),'status_counts':table.annotation_status.value_counts().to_dict(),
        'interpretation':'Cell-line origin/disease annotations, not drug indications or patient diagnoses. No patient/donor fields packaged.'}
    (ROOT/'app_data/cell_annotations_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(provenance,indent=2))
