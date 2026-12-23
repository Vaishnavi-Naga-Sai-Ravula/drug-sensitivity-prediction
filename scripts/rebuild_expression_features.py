"""CPU recovery of measured RNA-seq pathway features; not a model trainer or exact paper reproduction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import requests
import gseapy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import read_matrix,DATA_FILES


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def parse_measurement(value):
    """Atlas static grouped TPM entries contain five ordered summary numbers; use the median."""
    parts=str(value).split(',')
    if len(parts) not in [1,5]:raise ValueError('Unexpected expression entry; no fabricated value substituted.')
    values=np.array([float(v) for v in parts])
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid measured TPM entry.')
    if len(values)==5 and (np.diff(values)<0).any():raise ValueError('Unordered expression summary.')
    return float(values[len(values)//2])


def load_sets(path):
    sets={}
    for line in path.read_text().splitlines():
        fields=line.split('\t')
        if len(fields)>=3:sets[fields[0]]=list(dict.fromkeys(g.upper() for g in fields[2:] if g))
    return sets


def read_expression(path,mapping,targets):
    selected=mapping[mapping.cell.isin(targets)].copy()
    header=pd.read_csv(path,sep='\t',nrows=0).columns
    selected=selected[selected.group_id.isin(header)]
    if selected.empty:raise ValueError('No target expression columns matched.')
    columns=['Gene Name']+selected.group_id.tolist()
    frames=[];genes_read=0
    for frame in pd.read_csv(path,sep='\t',usecols=columns,chunksize=1500,dtype=str,keep_default_na=False):
        frame=frame[frame['Gene Name'].str.strip().ne('')]
        symbols=frame['Gene Name'].str.strip().str.upper()
        values=np.column_stack([frame[c].map(parse_measurement).to_numpy(dtype=np.float32) for c in selected.group_id])
        values=np.log2(values+1)
        frames.append(pd.DataFrame(values,index=symbols,columns=selected.cell.to_list()))
        genes_read+=len(frame)
        if len(frames)%10==0:print('Parsed genes:',genes_read,flush=True)
    expression=pd.concat(frames)
    # Different gene IDs may share a symbol; group duplicates after the stated log transform.
    expression=expression.groupby(level=0,sort=False).mean()
    expression=expression.T.groupby(level=0,sort=False).mean().T
    if not np.isfinite(expression.to_numpy()).all():raise ValueError('Nonfinite expression values remain.')
    return expression


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['download','rebuild','export'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    args=parser.parse_args()
    assets=ROOT/'app_data/expression_rebuild'
    notes=json.loads((assets/'source_notes.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file():archive.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if args.action=='download':
        if args.raw.is_file():
            print('Raw expression file already present:',args.raw,flush=True)
            return
        args.raw.parent.mkdir(parents=True,exist_ok=True)
        temporary=args.raw.with_suffix('.part')
        print('Downloading measured public expression data (about380MB). No GPU required.',flush=True)
        with requests.get(notes['expression_source'],stream=True,timeout=(20,120)) as response:
            response.raise_for_status();written=0;next_report=20*1024*1024
            with temporary.open('wb') as stream:
                for block in response.iter_content(4*1024*1024):
                    if block:
                        stream.write(block);written+=len(block)
                        if written>=next_report:
                            print('Downloaded MB:',round(written/1024**2,1),flush=True);next_report+=20*1024*1024
        if written<1024:raise ValueError('Download is too small to be an expression matrix.')
        temporary.replace(args.raw)
        if 'Gene Name' not in pd.read_csv(args.raw,sep='\t',nrows=0).columns:
            raise ValueError('Downloaded resource is not the expected expression table.')
        print('Download complete.',flush=True);return
    if not args.raw.is_file():raise ValueError('Run download first.')
    targets=pd.read_csv(assets/'target_cells.csv').cell.tolist()
    mapping=pd.read_csv(assets/'atlas_group_mapping.csv')
    sets=load_sets(assets/'PID_196_2026_1.gmt')
    expression=read_expression(args.raw,mapping,targets)
    overlap=pd.DataFrame([dict(pathway=name,gene_set_size=len(genes),measured_gene_overlap=len(set(genes)&set(expression.index))) for name,genes in sets.items()])
    overlap['would_be_excluded_at_min_size15']=overlap.measured_gene_overlap<15
    overlap.to_csv(args.output/'gene_set_coverage.csv',index=False)
    usable={name:genes for name,genes in sets.items() if len(set(genes)&set(expression.index))>0}
    print('Measured cells:',expression.shape[1],'genes:',expression.shape[0], 'usable pathways:',len(usable),flush=True)
    scores=gseapy.ssgsea(data=expression,gene_sets=usable,min_size=1,max_size=2000,permutation_num=0,
                         sample_norm_method='rank',weight=.25,threads=2,seed=42,outdir=None,verbose=False)
    recovered=scores.res2d.pivot(index='Name',columns='Term',values='NES').astype(float)
    recovered=recovered.reindex(index=targets,columns=list(sets))
    recovered.index.name='cell'
    recovered.to_csv(args.output/'rebuilt_expression_pathways.tsv',sep='\t')
    missing=[cell for cell in targets if cell not in expression.columns]
    pd.DataFrame({'cell':missing}).to_csv(args.output/'missing_expression_cells.csv',index=False)
    np.savez_compressed(args.output/'measured_gene_expression_log2_tpm.npz',
                       values=expression.to_numpy(dtype=np.float32),genes=np.array(expression.index,dtype=str),
                       cells=np.array(expression.columns,dtype=str))
    original=read_matrix(DATA_FILES['GDSC']['cell_exp'])
    checks=[]
    for name in original.columns.intersection(recovered.columns):
        old=original[name];new=recovered[name];common=old.index.intersection(new.index)
        mask=np.isfinite(old.loc[common])&np.isfinite(new.loc[common])
        a=old.loc[common][mask].to_numpy();b=new.loc[common][mask].to_numpy()
        corr=float(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.std(a)>0 and np.std(b)>0 else None
        checks.append(dict(pathway=name,cells=len(a),correlation_with_supplied_feature=corr))
    pd.DataFrame(checks).to_csv(args.output/'existing_feature_consistency.csv',index=False)
    report=dict(source_notes=notes,raw_expression_sha256=digest(args.raw),gseapy_version=gseapy.__version__,
        code_sha256=digest(Path(__file__)),asset_sha256={p.name:digest(p) for p in assets.iterdir() if p.is_file()},
        target_cells=len(targets),measured_cells=expression.shape[1],missing_cells=missing,
        requested_pathways=len(sets),reconstructed_pathways=int(recovered.notna().any().sum()),
        preprocessing='Median of Atlas grouped TPM summary; log2(TPM+1); duplicate gene-symbol/cell averages; '
                      'GSEApy ssGSEA min_size1, weight0.25, rank normalization, no permutations; modern PID gene sets.',
        missing_policy='Missing target cells/pathways stay NaN; no invented values, cohort filtering or automatic replacement.',
        exact_paper_reproduction=False,accuracy_improvement_established=False,serving_model_replaced=False,
        scope='CPU data-reconstruction evidence only. Current processed RNA-seq snapshot and2026 gene sets '
              'are not proof of original2021 features. No targets, training, prediction scores or automatic app installation.')
    (args.output/'reconstruction_report.json').write_text(json.dumps(report,indent=2))
    manifest={str(p.relative_to(args.output)):digest(p) for p in args.output.iterdir() if p.is_file() and p.name!='manifest.json'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
