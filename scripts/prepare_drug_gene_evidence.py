"""Package exact-name DGIdb records already supplied by the user for offline display."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from pathdsp.inference import dataset_resource
ROOT=Path(__file__).resolve().parents[1]
names={drug.casefold():drug for source in ('GDSC','CCLE') for drug in dataset_resource(source).drug_ids}
columns=['gene_name','drug_claim_name','drug_name','interaction_source_db_name','interaction_source_db_version','interaction_types','evidence_score']
parts=[]
for frame in pd.read_csv(ROOT/'interactions.tsv',sep='\t',comment='#',usecols=columns,chunksize=100000,low_memory=False):
    claim=frame.drug_claim_name.fillna('').str.casefold();primary=frame.drug_name.fillna('').str.casefold()
    frame['catalogue_drug']=primary.map(names).fillna(claim.map(names))
    parts.append(frame.dropna(subset=['catalogue_drug','gene_name']))
data=pd.concat(parts,ignore_index=True).drop_duplicates()
path=ROOT/'app_data/drug_gene_evidence.csv';data.to_csv(path,index=False)
(ROOT/'app_data/drug_gene_evidence_provenance.json').write_text(json.dumps({
    'source':'User-supplied DGIdb interactions.tsv','data_version':'2026-09','dgidb_version':'5.0.13',
    'matching':'Exact case-insensitive catalogue drug_name or drug_claim_name; no inferred aliases',
    'source_sha256':hashlib.sha256((ROOT/'interactions.tsv').read_bytes()).hexdigest(),
    'packaged_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'records':len(data),'drugs':int(data.catalogue_drug.nunique()),
    'scope':'Reported database associations, independent of SHAP; not verified assay binding or clinical effectiveness.'},indent=2),encoding='utf-8')
print(len(data),'records for',data.catalogue_drug.nunique(),'drugs')
