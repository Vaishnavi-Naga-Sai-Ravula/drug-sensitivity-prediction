"""Record actual feature/data/training counts separately from paper claims."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.inference import dataset_resource

def main():
    datasets={};bundles={name:dataset_resource(name) for name in ('GDSC','CCLE')}
    for name,bundle in bundles.items():
        pathway_sets={group:{bundle.feature_names[i].split('__',1)[1] for i in indices}
                      for group,indices in bundle.feature_groups.items() if group!='CHEM'}
        pathways=set.union(*pathway_sets.values())
        datasets[name]={
            'response_table_drugs':len(bundle.response.index),'response_table_cells':len(bundle.response.columns),
            'finite_response_pairs_before_feature_join':int(np.isfinite(bundle.response.to_numpy(float)).sum()),
            'feature_ready_drugs':len(bundle.drug_ids),'feature_ready_cells':len(bundle.cell_ids),
            'feature_ready_measured_pairs':len(bundle.y),'input_feature_count':len(bundle.feature_names),
            'feature_groups':{group:len(indices) for group,indices in bundle.feature_groups.items()},
            'unique_pathway_labels':len(pathways),
            'pathways_absent_from_expression':sorted(pathways-pathway_sets['EXP']),
            'drugs_without_complete_features':sorted(set(bundle.response.index)-set(bundle.drug_ids))}
    released=pd.read_csv(ROOT/'outputs/model_split_membership.csv')
    candidate=pd.read_csv(ROOT/'artifacts/ccle_adapted/split_membership.csv')
    result={'datasets':datasets,
        'combined_catalogue':{'unique_drug_names':len(set(bundles['GDSC'].drug_ids)|set(bundles['CCLE'].drug_ids)),
                              'cell_identifiers':len(set(bundles['GDSC'].cell_ids)|set(bundles['CCLE'].cell_ids)),
                              'limitation':'Different source identifiers can represent the same biological cell. See identity audit.'},
        'served_GDSC_pair_roles':released.loc[released.dataset.eq('GDSC'),'model_split'].value_counts().to_dict(),
        'joint_candidate_cell_roles':candidate.groupby(['dataset','model_split']).size().rename('cells').reset_index().to_dict('records'),
        'serving_architecture':'Two PathDSP-family FNN checkpoints; widths 1000/800/500/100, ELU, dropout 0.1. No serving DeepDSC or ensemble.',
        'current_GDSC_validation':'One fixed random pair holdout with separate fitting/early-stopping rows; not repeated tenfold CV. Historical holdout reused during model selection.',
        'current_CCLE_validation':'One source-specific cell-line holdout in joint GDSC+CCLE training; known cross-source identity exposure in original candidate.',
        'paper_protocol':'Tenfold CV repeated five times, plus exhaustive LODO/LOCO and GDSC-only external CCLE evaluation.',
        'full_paper_reproduction_complete':False,
        'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            [ROOT/'app_data/pathdsp_core.zip',ROOT/'outputs/model_split_membership.csv',ROOT/'artifacts/ccle_adapted/split_membership.csv']}}
    (ROOT/'outputs/project_inventory.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame([{'Dataset':name,**{key:value for key,value in record.items() if isinstance(value,int)}} for name,record in datasets.items()]).to_csv(ROOT/'outputs/project_inventory.csv',index=False)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
