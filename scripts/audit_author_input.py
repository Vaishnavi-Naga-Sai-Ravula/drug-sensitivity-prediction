"""Compare local author-ready input tables with the versioned GDSC serving bundle."""
from pathlib import Path
import sys,json,hashlib,collections
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.inference import dataset_resource

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def main():
    source=ROOT/'input/input.txt';copy=ROOT/'PathDSP-main/PathDSP/input.txt'
    headers=pd.read_csv(source,sep='\t',nrows=0).columns.tolist()
    prefixes={'CHEM':'CHEM','TARGETnNEIGHBOR':'DGNet','EXP':'EXP','MUT':'MUTNet','CNV':'CNVNet'}
    converted=[prefixes[column.split('_',1)[0]]+'__'+column.split('_',1)[1] for column in headers[2:-1]]
    bundle=dataset_resource('GDSC')
    if set(converted)!=set(bundle.feature_names):raise ValueError('Input table feature definitions differ from the serving bundle')
    positions=[converted.index(name) for name in bundle.feature_names]
    expected={(row.drug,row.cell):float(y) for row,y in zip(bundle.meta.itertuples(index=False),bundle.y)}
    seen=set();duplicates=0;rows=0;feature_mismatches=0;response_mismatches=0;missing_pairs=0;max_feature_error=0.;max_response_error=0.
    group_audit={group:{'mismatch_rows':0,'max_absolute_difference':0.} for group in bundle.feature_groups}
    entity_values={'DGNet':{},'EXP':{}}
    drugs=set();cells=set()
    for frame in pd.read_csv(source,sep='\t',chunksize=1024):
        values=frame[headers[2:-1]].to_numpy(dtype=np.float32)[:,positions]
        if not np.isfinite(values).all():raise ValueError('Author input contains nonfinite features')
        for offset,(drug,cell,target) in enumerate(zip(frame[headers[0]],frame[headers[1]],frame[headers[-1]])):
            key=(str(drug).strip(),str(cell).strip());rows+=1;drugs.add(key[0]);cells.add(key[1])
            duplicates+=int(key in seen);seen.add(key)
            if key not in expected:missing_pairs+=1;continue
            reference=bundle.pair_features(*key)
            for group,indices in bundle.feature_groups.items():
                delta=float(np.max(np.abs(values[offset,indices]-reference[indices])))
                group_audit[group]['max_absolute_difference']=max(group_audit[group]['max_absolute_difference'],delta)
                group_audit[group]['mismatch_rows']+=int(not np.allclose(values[offset,indices],reference[indices],rtol=1e-6,atol=1e-6))
                if group in entity_values:
                    entity=key[0] if group=='DGNet' else key[1]
                    entity_values[group].setdefault(entity,(reference[indices].astype(float),values[offset,indices].astype(float)))
            max_feature_error=max(max_feature_error,float(np.max(np.abs(values[offset]-reference))))
            feature_mismatches+=int(not np.allclose(values[offset],reference,rtol=1e-6,atol=1e-6))
            error=abs(float(target)-expected[key]);max_response_error=max(max_response_error,error)
            response_mismatches+=int(not np.isfinite(target) or not np.isclose(target,expected[key],rtol=1e-6,atol=1e-6))
    for group,entities in entity_values.items():
        x=np.stack([pair[0] for pair in entities.values()]);y=np.stack([pair[1] for pair in entities.values()])
        xc=x-x.mean(axis=0);yc=y-y.mean(axis=0)
        denominator=np.sum(xc*xc,axis=0)
        slopes=np.divide(np.sum(xc*yc,axis=0),denominator,out=np.zeros_like(denominator),where=denominator>1e-12)
        intercepts=y.mean(axis=0)-slopes*x.mean(axis=0)
        residual=np.max(np.abs(y-(x*slopes+intercepts)),axis=0)
        group_audit[group]['per_feature_affine_check']={'entities':len(entities),
            'columns_not_explained_by_single_affine_transform':int((residual>1e-5).sum()),
            'max_absolute_residual':float(residual.max()),
            'interpretation':'Descriptive affine relationship only; transformation provenance is not established.'}
    result={'source':str(source.relative_to(ROOT)),'columns':len(headers),'input_features':len(converted),
        'feature_groups':dict(collections.Counter(c.split('_',1)[0] for c in headers[2:-1])),
        'column_prefix_mapping':prefixes,
        'per_group_comparison':group_audit,
        'response_column':headers[-1],'rows':rows,'drugs':len(drugs),'cells':len(cells),
        'duplicate_pairs':duplicates,'pairs_not_in_feature_ready_GDSC':missing_pairs,
        'GDSC_pairs_absent_from_input':len(set(expected)-seen),
        'feature_mismatch_rows':feature_mismatches,'response_mismatch_rows':response_mismatches,
        'max_absolute_feature_difference_float32':max_feature_error,'max_absolute_response_difference':max_response_error,
        'comparison_tolerance':{'rtol':1e-6,'atol':1e-6},
        'sha256':sha(source),'author_folder_copy_sha256':sha(copy) if copy.is_file() else None,
        'interpretation':'Prepared supervised GDSC feature/response table, not trained neural-network weights. Does not supply missing expression pathways, raw omics, independent CCLE data or proof of repeated CV.'}
    (ROOT/'outputs/author_input_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
