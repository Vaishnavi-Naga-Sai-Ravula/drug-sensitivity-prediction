"""Predeclared matched pair CV of baseline and drug-centered enhancement; no test-based selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold,train_test_split

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import standardize_fit,standardize_transform
from scripts.compare_training_50 import metrics,predict,save_json
from scripts.run_validated_search_50 import RECIPES,train_chunk,make_network,drug_offsets,candidate_gate


def fold_roles(count,seed,folds):
    for fold,(development,test) in enumerate(KFold(folds,shuffle=True,random_state=seed).split(np.arange(count)),1):
        fit,tune=train_test_split(development,test_size=.1,random_state=seed+fold)
        yield fold,dict(fit=fit,tune=tune,test=test)


def convex_weight(actual,baseline,other):
    delta=other-baseline;denominator=float(delta@delta)
    return float(np.clip((actual-baseline)@delta/denominator,0,1)) if denominator>1e-12 else 0.


def finalize(data,output,plans):
    all_rows=[];fold_metrics=[];selections=[]
    for seed,fold,roles in plans:
        folder=output/f'seed{seed}_fold{fold}'
        scaler=standardize_fit(data.X[roles['fit']]);X=standardize_transform(data.X,*scaler)
        offset,_,_=drug_offsets(data.meta,data.y,roles['fit'])
        values={}
        for name in ['baseline','drug_centered']:
            # Completed output hashes are checked before any evaluation.
            train_chunk(folder/name,X,data.y,offset if RECIPES[name]['centered'] else np.zeros_like(offset),
                        roles,RECIPES[name],seed+fold,1,'cpu',1)
            model=make_network(X.shape[1],RECIPES[name])
            model.load_state_dict(torch.load(folder/name/'best_model.pt',map_location='cpu',weights_only=True))
            indices=np.concatenate([roles['tune'],roles['test']])
            pred=predict(model,X[indices],'cpu')
            if RECIPES[name]['centered']:pred+=offset[indices]
            values[name]=(pred[:len(roles['tune'])],pred[len(roles['tune']):])
        weight=convex_weight(data.y[roles['tune']],values['baseline'][0],values['drug_centered'][0])
        hybrid=values['baseline'][1]+weight*(values['drug_centered'][1]-values['baseline'][1])
        table=data.meta.iloc[roles['test']].copy()
        table['pair_id']=roles['test'];table['seed']=seed;table['fold']=fold
        table['actual']=data.y[roles['test']]
        table['baseline']=values['baseline'][1];table['drug_centered']=values['drug_centered'][1];table['inner_validation_blend']=hybrid
        all_rows.append(table)
        for name in ['baseline','drug_centered','inner_validation_blend']:
            fold_metrics.append(dict(seed=seed,fold=fold,model=name,**metrics(table.actual,table[name])))
        selections.append(dict(seed=seed,fold=fold,drug_centered_weight=weight,selection_rows='inner tune only'))
    predictions=pd.concat(all_rows,ignore_index=True)
    pooled=[]
    for seed in predictions.seed.unique():
        frame=predictions.query('seed==@seed')
        if len(frame)!=len(data.y) or frame.pair_id.duplicated().any():raise ValueError('OOF coverage must be exactly once per pair/repetition.')
        for name in ['baseline','drug_centered','inner_validation_blend']:
            pooled.append(dict(seed=int(seed),model=name,**metrics(frame.actual,frame[name])))
    fold_table=pd.DataFrame(fold_metrics)
    pooled_table=pd.DataFrame(pooled)
    predictions.to_csv(output/'out_of_fold_predictions.csv',index=False)
    fold_table.to_csv(output/'fold_metrics.csv',index=False)
    pooled_table.to_csv(output/'pooled_metrics_by_repetition.csv',index=False)
    pd.DataFrame(selections).to_csv(output/'inner_blend_weights.csv',index=False)
    means=fold_table.groupby('model')[['mae','mse','rmse','r2','pcc']].mean()
    means.to_csv(output/'mean_fold_metrics.csv')
    fold_table.groupby('model')[['mae','mse','rmse','r2','pcc']].agg(['mean','std']).to_csv(output/'mean_std_fold_metrics.csv')
    gate=candidate_gate(means.loc['baseline'].to_dict(),means.loc['inner_validation_blend'].to_dict())
    save_json(output/'final_results.json',dict(primary_model='inner_validation_blend',mean_fold_metrics=means.to_dict('index'),
             mean_fold_acceptance=gate,repetitions=len(predictions.seed.unique()),folds=int(fold_table.fold.max()),
             scope='Matched BIOVYRA random-pair CV, historically reused dataset, fixed chosen recipes. '
                   'Not exact original-paper feature representation, five-repeat protocol unless five seeds supplied, '
                   'independent external validation, or unseen-drug/cell evaluation. No serving update.'))
    save_json(output/'status.json',dict(training_complete=True,finalized=True))
    save_json(output/'evidence_manifest.json',dict(sha256={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in output.rglob('*') if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(means.to_string(),flush=True);print(json.dumps(gate,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','finalize','export'],default='plan')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--folds',type=int,default=10)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--max-new-epochs',type=int,default=50)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if not 1<=args.epochs<=50 or args.folds<2 or args.max_new_epochs<1 or len(set(args.seeds))!=len(args.seeds):raise ValueError('Invalid experiment dimensions.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts protected.')
    torch.set_num_threads(2)
    data=build_dataset('GDSC')
    plans=[(seed,fold,roles) for seed in args.seeds for fold,roles in fold_roles(len(data.y),seed,args.folds)]
    config=dict(epochs=args.epochs,folds=args.folds,seeds=args.seeds,device=args.device,
        recipes={name:RECIPES[name] for name in ['baseline','drug_centered']},
        feature_names=data.feature_names,data_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/run_validated_search_50.py',ROOT/'pathdsp/data.py',ROOT/'pathdsp/model.py']},
        torch_version=str(torch.__version__),primary_model='inner_validation_blend',
        selection='Inner-tuning checkpoint, schedule and convex blend weight; outer-test labels not used for selection',
        scope='Budget-limited matched pair CV on historical BIOVYRA data; first-stage one repetition, not exact PathDSP reproduction.')
    pp=args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=config:raise ValueError('Protocol mismatch: preserve original configuration or use a new experiment folder.')
    else:
        if args.output.exists():raise ValueError('Choose a fresh output directory.')
        args.output.mkdir(parents=True);save_json(pp,config)
        exp={n.split('__',1)[1] for n in data.feature_names if n.startswith('EXP__')}
        dg={n.split('__',1)[1] for n in data.feature_names if n.startswith('DGNet__')}
        save_json(args.output/'feature_audit.json',dict(expression_pathways=len(exp),paper_described_expression_pathways=196,
                  absent_from_exp_relative_to_dgnet=sorted(dg-exp),raw_data_required=True,cause_of_gap_established=False))
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if args.action=='plan':
        print(f'Planned {len(plans)*2} fits, at most {args.epochs} epochs each. '
              'Tenfold uses about81% fitting,9% tuning,10% outer test. No CatBoost and no prior-weight warm start.',flush=True);return
    if (args.output/'final_results.json').exists():print('Evaluation frozen; export evidence.',flush=True);return
    if args.action=='finalize':
        for seed,fold,_ in plans:
            for name in ['baseline','drug_centered']:
                if not (args.output/f'seed{seed}_fold{fold}'/name/'done.json').exists():raise ValueError('Training incomplete; continue train action.')
        finalize(data,args.output,plans);return
    if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable. Preserve progress and resume later.')
    count=0
    for seed,fold,roles in plans:
        folder=args.output/f'seed{seed}_fold{fold}';folder.mkdir(exist_ok=True)
        scaler=standardize_fit(data.X[roles['fit']]);X=standardize_transform(data.X,*scaler)
        np.savez(folder/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
        offset,reference,fallback=drug_offsets(data.meta,data.y,roles['fit'])
        reference.to_csv(folder/'drug_reference.csv');save_json(folder/'drug_reference_metadata.json',dict(fitting_global_mean=fallback,shrinkage=10))
        for name in ['baseline','drug_centered']:
            target_folder=folder/name;was_done=(target_folder/'done.json').exists()
            if not was_done:
                membership=data.meta.copy();membership['role']=''
                for role,indices in roles.items():membership.loc[indices,'role']=role
                membership.to_csv(folder/'membership.csv',index=False)
            result=train_chunk(target_folder,X,data.y,offset if RECIPES[name]['centered'] else np.zeros_like(offset),
                               roles,RECIPES[name],seed+fold,args.epochs,args.device,args.max_new_epochs)
            if result is not None:count+=1
            save_json(args.output/'status.json',dict(training_complete=False,finalized=False,
                      checked_complete_fits=count,planned_fits=len(plans)*2,current_fold=fold,current_seed=seed,current_model=name))
            if not was_done:
                print('Progress saved. Continue train action for pending fits.',flush=True);return
    save_json(args.output/'status.json',dict(training_complete=True,finalized=False,completed_fits=count,planned_fits=len(plans)*2))
    print('TRAINING COMPLETE. Finalize once to calculate all out-of-fold metrics.',flush=True)


if __name__=='__main__':main()
