"""Package exact-ID CRISPR cross-checks; no patient fields or inferred drug efficacy."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.identity_audit import exact_model_links

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    models=pd.read_csv(ROOT/'Model.csv',usecols=['ModelID','SangerModelID'],dtype=str)
    links=exact_model_links(models);reverse={sidm:ach for ach,sidm in links.items()}
    catalogue=pd.read_csv(ROOT/'app_data/cell_annotations.csv',dtype=str)
    mapping=pd.DataFrame([{'cell_id':cell,'crispr_model_id':cell if cell.startswith('ACH-') else reverse.get(cell,'')}
                          for cell in catalogue.cell_id])
    target_genes=set(pd.read_csv(ROOT/'app_data/drug_gene_evidence.csv',usecols=['gene_name']).gene_name.dropna())
    wanted=set(mapping.crispr_model_id)-{''}
    folder=ROOT/'app_data/biology';folder.mkdir(exist_ok=True)
    mapping.to_csv(folder/'cell_model_mapping.csv',index=False)
    sources={};packages={};coverage={}
    for filename,kind in [('CRISPRGeneEffect.csv','gene_effect'),('CRISPRGeneDependency.csv','dependency_probability')]:
        source=ROOT/filename
        headers=pd.read_csv(source,nrows=0).columns.tolist()
        symbols={}
        for column in headers[1:]:symbols.setdefault(column.split(' (')[0],[]).append(column)
        selected={columns[0]:gene for gene,columns in symbols.items() if gene in target_genes and len(columns)==1}
        chunks=[]
        for frame in pd.read_csv(source,usecols=[headers[0]]+list(selected),chunksize=64):
            frame=frame.loc[frame[headers[0]].isin(wanted)].set_index(headers[0]).rename(columns=selected)
            if not frame.empty:chunks.append(frame)
        table=pd.concat(chunks).sort_index()
        if table.index.duplicated().any():raise ValueError('Duplicate CRISPR model IDs')
        values=table.to_numpy(float)
        if np.isinf(values).any():raise ValueError('Infinite CRISPR score')
        finite=values[np.isfinite(values)]
        if kind=='dependency_probability' and ((finite<0).any() or (finite>1).any()):raise ValueError('Invalid dependency probability')
        target=folder/(kind+'.csv.gz');table.to_csv(target,compression='gzip',index_label='ModelID')
        sources[filename]={'sha256':sha(source),'gene_headers':selected}
        packages[target.name]=sha(target)
        coverage[kind]={'models':len(table),'genes':len(table.columns),'finite_scores':int(np.isfinite(values).sum())}
    packages['cell_model_mapping.csv']=sha(folder/'cell_model_mapping.csv')
    provenance={'source':'Supplied DepMap CRISPR files and Model.csv; release identity not independently verified',
        'source_sha256':{'Model.csv':sha(ROOT/'Model.csv'),'drug_gene_evidence.csv':sha(ROOT/'app_data/drug_gene_evidence.csv')},
        'sources':sources,'packaged_sha256':packages,'coverage':coverage,
        'matching':'Exact ACH model ID; GDSC SIDM IDs use unique exact Model.csv links. Exact unique gene-symbol/header matches only.',
        'limits':'Gene knockout evidence is not drug inhibition, drug IC50 validation, treatment efficacy or patient response. Dependency probability is not probability that the drug works. No score thresholds or clinical classifications applied.'}
    (folder/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(coverage,indent=2))

if __name__=='__main__':main()
