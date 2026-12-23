"""Small neural feature ablation: inner validation only, no outer-test metrics or automatic promotion."""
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
from scripts.run_validated_search_50 import RECIPES,train_chunk,drug_offsets
from scripts.run_matched_cv_50 import fold_roles


def feature_variants(bundle,recovered):
    if recovered.index.duplicated().any() or recovered.columns.duplicated().any():raise ValueError('Duplicate expression identifiers.')
    if set(bundle.meta.cell)-set(recovered.index):raise ValueError('All target cells must remain present, even when measurements are missing.')
    exp=[name.split('__',1)[1] for name in bundle.feature_names if name.startswith('EXP__')]
    extra=sorted(set(recovered.columns)-set(exp))
    if len(extra)!=9 or len(recovered.columns)!=196:raise ValueError('Expected audited196-pathway reconstruction and9 additions.')
    values=recovered.reindex(bundle.meta.cell).to_numpy(dtype=np.float32)
    if np.isinf(values).any():raise ValueError('Infinite recovered measurements.')
    nine=recovered.reindex(index=bundle.meta.cell,columns=extra).to_numpy(dtype=np.float32)
    missing=np.isnan(values).all(axis=1).astype(np.float32)[:,None]
    keep=[i for i,name in enumerate(bundle.feature_names) if not name.startswith('EXP__')]
    return {
      'original':(bundle.X,bundle.feature_names),
      'append_nine':(np.column_stack([bundle.X,nine,missing]),bundle.feature_names+['RECOVERED_EXP__'+n for n in extra]+['RECOVERED_EXP__MISSING_CELL']),
      'replace_expression':(np.column_stack([bundle.X[:,keep],values,missing]),[bundle.feature_names[i] for i in keep]+['RECOVERED_EXP__'+n for n in recovered.columns]+['RECOVERED_EXP__MISSING_CELL'])}


def screen_gate(summary,rows):
    baseline=summary.loc['original']
    eligible=[];checks=[]
    for name in ['append_nine','replace_expression']:
        candidate=summary.loc[name]
        a=rows.query('variant==@name').set_index('fold').rmse
        b=rows.query("variant=='original'").set_index('fold').rmse
        improved=int((a<b).sum())
        nonregression=all(candidate[k]<=baseline[k] for k in ['mae','mse','rmse']) and all(candidate[k]>=baseline[k] for k in ['r2','pcc'])
        passed=bool(baseline.rmse-candidate.rmse>=.005 and nonregression and improved>=2)
        checks.append(dict(variant=name,mean_validation_rmse_reduction=float(baseline.rmse-candidate.rmse),
                           mean_validation_mae_change=float(candidate.mae-baseline.mae),folds_rmse_improved=improved,
                           all_five_validation_metrics_nonregressing=bool(nonregression),screen_passed=passed))
        if passed:eligible.append(name)
    selected=min(eligible,key=lambda name:summary.loc[name].rmse) if eligible else None
    return dict(selected_for_further_evaluation=selected,checks=checks,screen_passed=selected is not None,
                outer_test_evaluated=False,published_targets_assessed=False,accuracy_goal_reached=False,
                serving_promotion_approved=False,requires_independent_confirmation=True,
                decision='No further broad search from this screen. If passed, confirm separately; if failed, retain current features.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','summarize','export'],default='plan')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--max-new-epochs',type=int,default=50)
    args=parser.parse_args()
    if not 1<=args.epochs<=50 or args.max_new_epochs<1:raise ValueError('Epoch ceiling1..50 and positive chunk required.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts protected.')
    torch.set_num_threads(2)
    bundle=build_dataset('GDSC')
    source=ROOT/'app_data/neural_expression_screen/rebuilt_expression_pathways.tsv'
    recovered=pd.read_csv(source,sep='\t',index_col=0)
    variants=feature_variants(bundle,recovered)
    plans=list(fold_roles(len(bundle.y),42,10))[:3]
    protocol=dict(epochs=args.epochs,device=args.device,seed=42,folds_screened=[1,2,3],parent_folds=10,
       feature_names={name:names for name,(_,names) in variants.items()},recipe=RECIPES['drug_centered'],
       shared_training='AdamW lr.0004 wd.0001 batch256 dropout.1 MSE; plateau scheduler and early-stop12; fit-only imputation/scaling/target offsets',
       data_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
       reconstruction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
       code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__),ROOT/'pathdsp/data.py',ROOT/'pathdsp/model.py',ROOT/'scripts/run_validated_search_50.py',ROOT/'scripts/run_matched_cv_50.py']},
       torch_version=str(torch.__version__),
       scope='Three-fold inner-validation diagnostic, NOT completed CV or paper-comparable test scores. '
             'Modern reconstruction, two missing cells imputed only from fitting rows with a missing indicator; all response rows retained. '
             'Historically reused data; no guarantee or serving changes.')
    pp=args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=protocol:raise ValueError('Configuration/source/version mismatch; preserve original settings or use new output folder.')
    else:
        if args.output.exists():raise ValueError('Choose a fresh experiment directory.')
        args.output.mkdir(parents=True);save_json(pp,protocol)
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if args.action=='plan':
        print('Nine fits maximum: three feature variants x three inner-validation splits; at most50 epochs each. '
              'Only screen metrics; no outer-test evaluation or automatic full-CV expansion.',flush=True);return
    if (args.output/'screen_results.json').exists():print('Screen frozen. Export the results.',flush=True);return
    if args.action=='train' and args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable. Save progress and resume later.')
    rows=[]
    for fold,roles in plans:
        offset,reference,fallback=drug_offsets(bundle.meta,bundle.y,roles['fit'])
        for name,(raw,names) in variants.items():
            folder=args.output/f'fold{fold}_{name}'
            was_done=(folder/'done.json').is_file()
            if args.action=='summarize' and not was_done:raise ValueError('Training incomplete; continue train cell.')
            folder.mkdir(exist_ok=True)
            scaler=standardize_fit(raw[roles['fit']]);X=standardize_transform(raw,*scaler)
            np.savez(folder/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
            reference.to_csv(folder/'fitting_drug_reference.csv')
            save_json(folder/'feature_metadata.json',dict(feature_names=names,fitting_global_response_mean=fallback))
            membership=bundle.meta.copy();membership['role']=''
            for role,indices in roles.items():membership.loc[indices,'role']=role
            membership.to_csv(folder/'membership.csv',index=False)
            result=train_chunk(folder,X,bundle.y,offset,roles,RECIPES['drug_centered'],42+fold,args.epochs,args.device,args.max_new_epochs)
            if result is not None:rows.append(dict(fold=fold,variant=name,**result))
            if args.action=='train' and not was_done:
                pd.DataFrame(rows).to_csv(args.output/'validation_metrics.csv',index=False)
                save_json(args.output/'status.json',dict(training_complete=False,current_fold=fold,current_variant=name))
                print('Progress saved. Continue pending work.',flush=True);return
    frame=pd.DataFrame(rows);frame.to_csv(args.output/'validation_metrics.csv',index=False)
    save_json(args.output/'status.json',dict(training_complete=True,summarized=False))
    if args.action=='train':print('TRAINING COMPLETE. Run summary; no outer-test scores will be calculated.',flush=True);return
    summary=frame.groupby('variant')[['mae','mse','rmse','r2','pcc']].mean()
    summary.to_csv(args.output/'mean_validation_metrics.csv')
    results=screen_gate(summary,frame);results['scope']=protocol['scope']
    save_json(args.output/'screen_results.json',results)
    save_json(args.output/'status.json',dict(training_complete=True,summarized=True))
    save_json(args.output/'evidence_manifest.json',dict(sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in args.output.rglob('*') if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(summary.to_string(),flush=True);print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
