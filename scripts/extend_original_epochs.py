"""Continue only original-input screen checkpoints; inner-validation convergence test, not paper superiority."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import standardize_transform
from scripts.compare_training_50 import save_json
from scripts.run_matched_cv_50 import fold_roles
from scripts.run_validated_search_50 import RECIPES,train_chunk,drug_offsets


def verified_source_checkpoint(source,expected_epoch):
    """No weights-only restart masquerades as exact optimizer/RNG continuation."""
    done=json.loads((source/'done.json').read_text())
    for name,expected in done['sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:raise ValueError('Source output changed: '+str(source/name))
    path=source/'last_epoch.pt'
    if not path.is_file():raise ValueError('Full epoch checkpoint missing in Drive. Downloaded export ZIP omits it; locate the original Drive run.')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['epoch']!=expected_epoch or len(state['history'])!=expected_epoch:raise ValueError('Unexpected source checkpoint epoch.')
    for key in ['optimizer','scheduler','generator','rng','cuda_rng','best_state']:
        if key not in state:raise ValueError('Source checkpoint lacks required resume state: '+key)
    best=torch.load(source/'best_model.pt',map_location='cpu',weights_only=True)
    for name in best:
        if not torch.equal(best[name],state['best_state'][name]):raise ValueError('Source best checkpoint does not match exported best model.')
    return path


def continuation_gate(old,new):
    baseline=old[['mae','mse','rmse','r2','pcc']].mean()
    extended=new[['mae','mse','rmse','r2','pcc']].mean()
    improved=int((new.set_index('fold').rmse<old.set_index('fold').rmse).sum())
    nonregression=all(extended[k]<=baseline[k] for k in ['mae','mse','rmse']) and all(extended[k]>=baseline[k] for k in ['r2','pcc'])
    return dict(material_validation_improvement=bool(baseline.rmse-extended.rmse>=.005 and nonregression and improved>=2),
        validation_rmse_reduction=float(baseline.rmse-extended.rmse),splits_rmse_improved=improved,
        all_five_validation_metrics_nonregressing=bool(nonregression),
        outer_test_evaluated=False,published_targets_assessed=False,accuracy_goal_reached=False,
        serving_promotion_approved=False,requires_separate_confirmation=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','summarize','export'],default='plan')
    parser.add_argument('--max-epochs',type=int,default=200)
    parser.add_argument('--max-new-epochs',type=int,default=25)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if not 50<args.max_epochs<=300 or args.max_new_epochs<1:raise ValueError('New ceiling must be51..300; positive work chunk required.')
    if args.output.resolve()==args.source_run.resolve() or args.source_run.resolve() in args.output.resolve().parents:raise ValueError('Use a separate new output folder outside the original run.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts protected.')
    source_protocol_path=args.source_run/'protocol.json'
    if not source_protocol_path.is_file():raise ValueError('Original Drive run not found. Use the folder containing fold1_original, not the downloaded ZIP.')
    source_protocol=json.loads(source_protocol_path.read_text())
    if source_protocol['epochs']!=50 or source_protocol['folds_screened']!=[1,2,3]:raise ValueError('Expected original completed50-epoch three-split screen.')
    if source_protocol['device']!=args.device or source_protocol['torch_version']!=str(torch.__version__):raise ValueError('Keep the source device and PyTorch version for exact checkpoint continuation.')
    if not json.loads((args.source_run/'status.json').read_text()).get('training_complete'):raise ValueError('Source run must be completed.')
    source_manifest_path=args.source_run/'evidence_manifest.json'
    source_manifest={name.replace('\\','/'):value for name,value in json.loads(source_manifest_path.read_text())['sha256'].items()}
    for fold in [1,2,3]:
        for filename in ['preprocessing.npz','fitting_drug_reference.csv','feature_metadata.json','membership.csv','done.json']:
            relative=f'fold{fold}_original/{filename}'
            if hashlib.sha256((args.source_run/relative).read_bytes()).hexdigest()!=source_manifest[relative]:
                raise ValueError('Source preprocessing/membership changed: '+relative)
    for name,expected in source_protocol['code_sha256'].items():
        if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError('Source helper/data/model code differs: '+name)
    data_hash=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest()
    if data_hash!=source_protocol['data_sha256']:raise ValueError('Source dataset differs.')
    torch.set_num_threads(2)
    bundle=build_dataset('GDSC')
    plans=list(fold_roles(len(bundle.y),42,10))[:3]
    config=dict(max_epochs=args.max_epochs,device=args.device,source_run_name=args.source_run.name,
        source_protocol_sha256=hashlib.sha256(source_protocol_path.read_bytes()).hexdigest(),data_sha256=data_hash,
        source_manifest_sha256=hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch_version=str(torch.__version__),
        variants=['original'],seed=42,splits=[1,2,3],recipe='Exact original-input checkpoint continuation, including optimizer/scheduler/RNG; early-stop12 retained',
        scope='Three-split inner-validation convergence study. No recovered inputs, no outer-test scores, no paper-comparable final evaluation, no serving update.')
    pp=args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=config:raise ValueError('Extension configuration/source changed; use original settings or a new folder.')
    else:
        if args.output.exists():raise ValueError('Choose a fresh output directory.')
        args.output.mkdir(parents=True);save_json(pp,config)
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if (args.output/'extension_results.json').exists():print('Extension study frozen. Export results.',flush=True);return
    if args.action=='plan':
        for fold,_ in plans:verified_source_checkpoint(args.source_run/f'fold{fold}_original',50)
        print(f'Three original-input fits continue from epoch50 to at most{args.max_epochs}, with early-stop12. '
              f'At most{3*(args.max_epochs-50)} additional epochs total; no new random initialization or recovered features.',flush=True);return
    if args.action=='train' and args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable. Preserve state and resume later.')
    old_rows=[];new_rows=[]
    for fold,roles in plans:
        source=args.source_run/f'fold{fold}_original';folder=args.output/f'fold{fold}_original'
        if not folder.exists():
            checkpoint=verified_source_checkpoint(source,50)
            folder.mkdir()
            shutil.copy2(checkpoint,folder/'last_epoch.pt')
            for name in ['preprocessing.npz','fitting_drug_reference.csv','feature_metadata.json','membership.csv']:
                shutil.copy2(source/name,folder/name)
            save_json(folder/'source_checkpoint.json',dict(sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),source_epoch=50))
        was_done=(folder/'done.json').exists()
        if args.action=='summarize' and not was_done:raise ValueError('Continue extension training first.')
        expected_roles=bundle.meta.copy();expected_roles['role']=''
        for role,indices in roles.items():expected_roles.loc[indices,'role']=role
        pd.testing.assert_frame_equal(pd.read_csv(source/'membership.csv'),expected_roles,check_dtype=False)
        with np.load(source/'preprocessing.npz') as scaler:
            X=standardize_transform(bundle.X,scaler['medians'],scaler['means'],scaler['scales'])
        if source_protocol['feature_names']['original']!=bundle.feature_names:raise ValueError('Original feature order differs.')
        reference=pd.read_csv(source/'fitting_drug_reference.csv',index_col=0).iloc[:,0]
        fallback=json.loads((source/'feature_metadata.json').read_text())['fitting_global_response_mean']
        offset=bundle.meta.drug.map(reference).fillna(fallback).to_numpy(dtype=np.float32)
        old=json.loads((source/'done.json').read_text())['tuning_metrics'];old_rows.append(dict(fold=fold,**old))
        result=train_chunk(folder,X,bundle.y,offset,roles,RECIPES['drug_centered'],42+fold,args.max_epochs,args.device,args.max_new_epochs)
        if result is not None:new_rows.append(dict(fold=fold,**result))
        if args.action=='train' and not was_done:
            pd.DataFrame(new_rows).to_csv(args.output/'extended_validation_metrics.csv',index=False)
            save_json(args.output/'status.json',dict(training_complete=False,current_fold=fold))
            print('Saved continuation. Continue pending work.',flush=True);return
    old_table=pd.DataFrame(old_rows);new_table=pd.DataFrame(new_rows)
    old_table.to_csv(args.output/'source50_validation_metrics.csv',index=False)
    new_table.to_csv(args.output/'extended_validation_metrics.csv',index=False)
    save_json(args.output/'status.json',dict(training_complete=True,summarized=False))
    if args.action=='train':print('TRAINING COMPLETE. Summarize the validation study.',flush=True);return
    results=continuation_gate(old_table,new_table)
    results.update(old_mean_validation=old_table[['mae','mse','rmse','r2','pcc']].mean().to_dict(),
                   new_mean_validation=new_table[['mae','mse','rmse','r2','pcc']].mean().to_dict(),scope=config['scope'])
    save_json(args.output/'extension_results.json',results)
    save_json(args.output/'status.json',dict(training_complete=True,summarized=True))
    save_json(args.output/'evidence_manifest.json',dict(sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in args.output.rglob('*') if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
