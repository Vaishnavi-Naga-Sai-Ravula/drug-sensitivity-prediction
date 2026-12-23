"""Staged parameter-update budget check on original inputs, maximum four new fits and50 epochs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import standardize_fit,standardize_transform
from scripts.compare_training_50 import save_json
from scripts.run_validated_search_50 import RECIPES,drug_offsets
from scripts.run_matched_cv_50 import fold_roles
from scripts.update_budget_trainer import train_chunk


def nonregression(base,candidate):
    return bool(all(candidate[k]<=base[k] for k in ['mae','mse','rmse']) and all(candidate[k]>=base[k] for k in ['r2','pcc']))


def select_batch(control,screen_rows):
    eligible=[row for row in screen_rows if control['rmse']-row['rmse']>=.003 and nonregression(control,row)]
    return int(min(eligible,key=lambda row:row['rmse'])['batch_size']) if eligible else None


def confirmation_gate(control,rows):
    base=control.set_index('fold')
    candidates=rows.set_index('fold')
    base_mean=base[['mae','mse','rmse','r2','pcc']].mean()
    candidate_mean=candidates[['mae','mse','rmse','r2','pcc']].mean()
    improved=int((candidates.rmse<base.loc[candidates.index].rmse).sum())
    passed=bool(base_mean.rmse-candidate_mean.rmse>=.005 and nonregression(base_mean,candidate_mean) and improved>=2)
    return dict(screen_passed=passed,validation_rmse_reduction=float(base_mean.rmse-candidate_mean.rmse),
                all_five_validation_metrics_nonregressing=nonregression(base_mean,candidate_mean),folds_rmse_improved=improved,
                control_mean=base_mean.to_dict(),candidate_mean=candidate_mean.to_dict())


def load_controls(bundle,epochs):
    assets=ROOT/'app_data/update_budget_screen'
    source=json.loads((assets/'source_protocol.json').read_text())
    if source['epochs']!=epochs:raise ValueError('Matched controls used50 epochs; keep50 for this experiment.')
    if source['feature_names']['original']!=bundle.feature_names:raise ValueError('Control feature order differs.')
    if source['data_sha256']!=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest():raise ValueError('Control data differs.')
    control=pd.read_csv(assets/'control_validation_metrics.csv').sort_values('fold')
    return control,json.loads((assets/'control_provenance.json').read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','summarize','export'],default='plan')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--max-new-epochs',type=int,default=50)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if not 1<=args.epochs<=50 or args.max_new_epochs<1:raise ValueError('Invalid epoch budget.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts protected.')
    torch.set_num_threads(2)
    data=build_dataset('GDSC');control,provenance=load_controls(data,args.epochs)
    roles_by_fold=dict(list(fold_roles(len(data.y),42,10))[:3])
    config=dict(epochs=args.epochs,device=args.device,batches_screened=[64,32],confirmation_folds=[2,3],seed=42,
      data_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),feature_names=data.feature_names,
      control_provenance=provenance,control_metrics=control.to_dict('records'),
      code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/update_budget_trainer.py',ROOT/'scripts/run_validated_search_50.py',ROOT/'scripts/run_matched_cv_50.py',ROOT/'pathdsp/model.py',ROOT/'pathdsp/data.py']},
      torch_version=str(torch.__version__),
      recipe='Original1031 inputs, drug-centered target, Xavier, AdamW lr.0004 wd.0001, MSE, dropout.1; '
             'shared plateau schedule/early-stop12. Only batch size changes versus verified controls.',
      scope='Staged inner-validation optimization diagnostic, not independent test or complete CV. '
            'More optimizer updates per epoch cost more time. No recovered features or serving replacement.')
    pp=args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=config:raise ValueError('Configuration/code/control/version changed; preserve original run or use new output folder.')
    else:
        if args.output.exists():raise ValueError('Choose a fresh output folder.')
        args.output.mkdir(parents=True);save_json(pp,config);control.to_csv(args.output/'batch256_control.csv',index=False)
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if args.action=='plan':
        fit=len(roles_by_fold[1]['fit'])
        print('At most four new fits: batch64 and32 on split1; only a qualifying winner proceeds to splits2,3. '
              'If neither passes split1, STOP.50 epochs maximum per fit.',flush=True)
        print('Optimizer steps per epoch:',{batch:int(np.ceil(fit/batch)) for batch in [256,64,32]},flush=True);return
    if (args.output/'screen_results.json').exists():print('Screen frozen; export evidence.',flush=True);return
    if args.action=='train' and args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable. Preserve progress and resume later.')
    def fit_one(fold,batch):
        roles=roles_by_fold[fold];folder=args.output/f'fold{fold}_batch{batch}'
        done=(folder/'done.json').is_file()
        if args.action=='summarize' and not done:raise ValueError('Training incomplete. Continue train action.')
        folder.mkdir(exist_ok=True)
        scaler=standardize_fit(data.X[roles['fit']]);X=standardize_transform(data.X,*scaler)
        offset,reference,fallback=drug_offsets(data.meta,data.y,roles['fit'])
        np.savez(folder/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
        reference.to_csv(folder/'fitting_drug_reference.csv')
        save_json(folder/'feature_metadata.json',dict(feature_names=data.feature_names,fitting_global_mean=fallback))
        membership=data.meta.copy();membership['role']=''
        for role,indices in roles.items():membership.loc[indices,'role']=role
        membership.to_csv(folder/'membership.csv',index=False)
        result=train_chunk(folder,X,data.y,offset,roles,RECIPES['drug_centered'],42+fold,args.epochs,args.device,args.max_new_epochs,batch_size=batch)
        return (dict(fold=fold,batch_size=batch,**result) if result is not None else None),done
    rows=[]
    for batch in [64,32]:
        row,was_done=fit_one(1,batch)
        if row is not None:rows.append(row)
        if args.action=='train' and not was_done:
            pd.DataFrame(rows).to_csv(args.output/'validation_metrics.csv',index=False)
            save_json(args.output/'status.json',dict(training_complete=False,stage='split1',batch_size=batch))
            print('Progress saved. Continue pending work.',flush=True);return
    selected=select_batch(control.query('fold==1').iloc[0],rows)
    save_json(args.output/'selection.json',dict(selected_batch=selected,criterion='Split1 RMSE reduction>=.003 and nonregression in all5 validation metrics; no outer test.'))
    if selected is not None:
        for fold in [2,3]:
            row,was_done=fit_one(fold,selected)
            if row is not None:rows.append(row)
            if args.action=='train' and not was_done:
                pd.DataFrame(rows).to_csv(args.output/'validation_metrics.csv',index=False)
                save_json(args.output/'status.json',dict(training_complete=False,stage='confirmation',fold=fold,batch_size=selected))
                print('Confirmation progress saved. Continue pending work.',flush=True);return
    frame=pd.DataFrame(rows);frame.to_csv(args.output/'validation_metrics.csv',index=False)
    save_json(args.output/'status.json',dict(training_complete=True,stage='ready_for_summary',selected_batch=selected))
    if args.action=='train':print('TRAINING COMPLETE. Summarize the staged screen.',flush=True);return
    result=confirmation_gate(control,frame.query('batch_size==@selected')) if selected is not None else dict(screen_passed=False,reason='Neither smaller batch qualified on split1; confirmation skipped.')
    result.update(selected_batch=selected,completed_new_fits=len(frame),outer_test_evaluated=False,published_targets_assessed=False,
       accuracy_goal_reached=False,serving_promotion_approved=False,scope=config['scope'],
       decision='Confirm separately if passed. If failed, stop this optimization branch; retain stronger validated inputs/model family. No automatic further search.')
    save_json(args.output/'screen_results.json',result)
    save_json(args.output/'status.json',dict(training_complete=True,summarized=True,stage='screen_closed'))
    save_json(args.output/'evidence_manifest.json',dict(sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.rglob('*') if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(frame.to_string(index=False),flush=True);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
