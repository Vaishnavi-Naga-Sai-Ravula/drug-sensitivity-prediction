"""Bounded GDSC model search: tune, confirm, blend on separate rows, then freeze final evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN, standardize_fit, standardize_transform
from scripts.compare_training_50 import metrics, predict, save_json
from scripts.train_author_recipe_50 import atomic_checkpoint

RECIPES = {
    'baseline': dict(init='xavier', loss='mse', centered=False),
    'kaiming_only': dict(init='kaiming', loss='mse', centered=False),
    'rmse_only': dict(init='xavier', loss='rmse', centered=False),
    'mae_only': dict(init='xavier', loss='mae', centered=False),
    'drug_centered': dict(init='xavier', loss='mse', centered=True),
}


def split_roles(count):
    rows = np.arange(count)
    development, test = train_test_split(rows, test_size=.15, random_state=20261121)
    fit_tune, calibration = train_test_split(development, test_size=5/85, random_state=20261122)
    fit, tune = train_test_split(fit_tune, test_size=10/80, random_state=20261123)
    return dict(fit=fit, tune=tune, blend=calibration, test=test)


def drug_offsets(meta, y, fit):
    global_mean = float(y[fit].mean())
    frame = meta.iloc[fit][['drug']].copy()
    frame['y'] = y[fit]
    table = frame.groupby('drug').y.agg(['sum','count'])
    reference = (table['sum'] + 10*global_mean)/(table['count']+10)
    return meta.drug.map(reference).fillna(global_mean).to_numpy(dtype=np.float32), reference, global_mean


def make_network(inputs, recipe):
    model = PathDSPFNN(inputs)
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):
            if recipe['init']=='kaiming':
                torch.nn.init.kaiming_uniform_(layer.weight)
                torch.nn.init.constant_(layer.bias,.01)
            else:
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.zeros_(layer.bias)
    return model


def train_chunk(folder, X, y, offset, roles, recipe, seed, epochs, device, chunk):
    """Return only completed tuning metrics; never reads test responses during fitting."""
    done = folder/'done.json'
    if done.is_file():
        record=json.loads(done.read_text())
        for name,expected in record['sha256'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Completed fit changed: '+str(folder/name))
        return record['tuning_metrics']
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    if device=='cuda':torch.cuda.manual_seed_all(seed)
    model=make_network(X.shape[1],recipe).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-5)
    generator=torch.Generator().manual_seed(seed)
    epoch,stale,best,history,best_state=0,0,float('inf'),[],None
    checkpoint=folder/'last_epoch.pt'
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        epoch,stale,best,history,best_state=state['epoch'],state['stale'],state['best'],state['history'],state['best_state']
        generator.set_state(state['generator'].cpu());torch.set_rng_state(state['rng'].cpu())
        if device=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    target=y-offset
    fit=roles['fit'];tune=roles['tune']
    tx=torch.tensor(X[fit],device=device);ty=torch.tensor(target[fit,None],device=device)
    new=0
    while epoch<epochs and stale<12:
        started=time.monotonic();model.train()
        order=torch.randperm(len(fit),generator=generator).to(device)
        for start in range(0,len(fit),256):
            indices=order[start:start+256]
            optimizer.zero_grad(set_to_none=True)
            pred=model(tx[indices]);actual=ty[indices]
            if recipe['loss']=='mae':loss=torch.nn.functional.l1_loss(pred,actual)
            else:
                loss=torch.nn.functional.mse_loss(pred,actual)
                if recipe['loss']=='rmse':loss=torch.sqrt(loss+1e-6)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        tuning=metrics(y[tune],predict(model,X[tune],device)+offset[tune])
        score=tuning['rmse'];epoch+=1
        if not np.isfinite(score):raise ValueError('Nonfinite validation score.')
        if score<best-1e-6:best=float(score);stale=0;best_state=copy.deepcopy(model.state_dict())
        else:stale+=1
        scheduler.step(score)
        history.append(dict(epoch=epoch,tuning_rmse=float(score),learning_rate=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-started))
        atomic_checkpoint(checkpoint,dict(epoch=epoch,stale=stale,best=best,history=history,best_state=best_state,
                          model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                          generator=generator.get_state(),rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else torch.empty(0,dtype=torch.uint8)))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print(f'{folder.name} epoch {epoch}/{epochs} tuning RMSE={score:.6f}, best={best:.6f}',flush=True)
        new+=1
        if chunk and new>=chunk and epoch<epochs and stale<12:return None
    model.load_state_dict(best_state)
    tuning=metrics(y[tune],predict(model,X[tune],device)+offset[tune])
    torch.save({k:v.detach().cpu() for k,v in best_state.items()},folder/'best_model.pt')
    save_json(done,dict(tuning_metrics=tuning,completed_epochs=epoch,
                       best_epoch=int(min(history,key=lambda row:row['tuning_rmse'])['epoch']),
                       sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['best_model.pt','history.csv']}))
    return tuning


def candidate_gate(baseline,candidate):
    nonregression=all(candidate[k]<=baseline[k] for k in ['mae','mse','rmse']) and all(candidate[k]>=baseline[k] for k in ['r2','pcc'])
    target=candidate['mae']<.24 and candidate['rmse']<.35 and candidate['r2']>.92 and candidate['pcc']>.96
    return dict(matched_baseline_nonregression=bool(nonregression),published_numeric_targets_met=bool(target),
                matched_baseline_improvement=bool(nonregression and any(candidate[k]!=baseline[k] for k in ['mae','mse','rmse','r2','pcc'])),
                paper_mse_reference_available=False,independent_validation_verified=False,
                serving_promotion_approved=False,
                reason='Numerical checks alone cannot establish matched-paper superiority or clinical/production readiness.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','finalize','export'],default='plan')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--max-new-epochs',type=int,default=5)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    if not 1<=args.epochs<=50 or args.max_new_epochs<1:raise ValueError('Epochs 1..50; positive work chunk required.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts are protected.')
    torch.set_num_threads(2)
    data=build_dataset('GDSC');roles=split_roles(len(data.y))
    config=dict(epochs=args.epochs,device=args.device,recipes=RECIPES,search_seed=42,confirmation_seeds=[43,44],
                splits='70% fit / 10% inner tune / 5% blend / 15% reserved test, fixed seeds 20261121..23',
                preprocessing='Fitting-only median/mean/SD; centered candidate uses fitting-only shrunken drug mean',
                shared_recipe='Dropout 0.1; AdamW lr .0004 wd .0001; batch256; gradient norm5; '
                              'plateau LR reduction .5 patience3; early stop12; max50',
                feature_names=data.feature_names,
                data_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
                code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [Path(__file__),ROOT/'pathdsp/model.py',ROOT/'pathdsp/data.py',
                                       ROOT/'scripts/compare_training_50.py',ROOT/'scripts/train_author_recipe_50.py']},
                torch_version=str(torch.__version__),
                scope='Predeclared reserved split for this search, but dataset historically reused; NOT independent external validation. '
                      'Known-pair GDSC research only. No LODO/LOCO, CCLE or clinical claim.')
    protocol=args.output/'protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text())!=config:raise ValueError('Configuration/code/data changed; preserve this run and use a new folder.')
    else:
        if args.output.exists():raise ValueError('Choose a fresh output directory.')
        args.output.mkdir(parents=True);save_json(protocol,config)
        membership=data.meta.copy();membership['role']=''
        for role,indices in roles.items():membership.loc[indices,'role']=role
        membership.to_csv(args.output/'membership.csv',index=False)
    if args.action=='export':
        destination=args.output.with_suffix('.zip')
        with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(args.output))
        print('Exported',destination,'(optimizer checkpoints remain in Drive)',flush=True);return
    if args.action=='plan':
        print('Five screening fits; then baseline/selected candidate at seeds43,44: at most nine fits. '
              'One model advances by at most the requested epoch chunk per train invocation. '
              'No final test metrics until explicit finalization.',flush=True);return
    if (args.output/'final_results.json').exists():
        print('Final evaluation is frozen. No more fitting in this run. Export the evidence.',flush=True);return
    if args.action=='train' and args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable: retain the same run and wait.')
    scaler=standardize_fit(data.X[roles['fit']]);X=standardize_transform(data.X,*scaler)
    np.savez(args.output/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
    offset,reference,fallback=drug_offsets(data.meta,data.y,roles['fit'])
    reference.to_csv(args.output/'drug_reference.csv');save_json(args.output/'drug_reference_metadata.json',dict(fitting_global_mean=fallback,shrinkage=10))
    screening=[]
    for name,recipe in RECIPES.items():
        folder=args.output/f'{name}_seed42'
        was_complete=(folder/'done.json').exists()
        if args.action=='finalize' and not (folder/'done.json').exists():raise ValueError('Screening incomplete; continue training first.')
        result=train_chunk(folder,X,data.y,offset if recipe['centered'] else np.zeros_like(offset),roles,recipe,42,args.epochs,args.device,args.max_new_epochs)
        if result is None:print('Chunk saved. Continue the train cell.',flush=True);return
        screening.append(dict(candidate=name,**result))
        if args.action=='train' and not was_complete:
            # Completed fits are reused on the next invocation; at most one unfinished fit advances.
            print('Fit complete; next train invocation advances the next candidate.',flush=True);return
    screen=pd.DataFrame(screening).sort_values(['rmse','mae'])
    screen.to_csv(args.output/'screening_metrics.csv',index=False)
    selected=str(screen.iloc[0].candidate)
    save_json(args.output/'selection.json',dict(selected=selected,criterion='seed42 whole inner-tuning RMSE, MAE tiebreak',test_used=False))
    confirmation=[]
    for seed in [43,44]:
        for name in dict.fromkeys(['baseline',selected]):
            recipe=RECIPES[name];folder=args.output/f'{name}_seed{seed}'
            was_complete=(folder/'done.json').exists()
            if args.action=='finalize' and not was_complete:raise ValueError('Confirmation incomplete; continue training first.')
            result=train_chunk(folder,X,data.y,offset if recipe['centered'] else np.zeros_like(offset),roles,recipe,seed,args.epochs,args.device,args.max_new_epochs)
            if result is None:print('Confirmation chunk saved. Continue training.',flush=True);return
            confirmation.append(dict(candidate=name,seed=seed,**result))
            if args.action=='train' and not was_complete:
                print('Confirmation fit complete. Continue training to check remaining fits.',flush=True);return
    pd.DataFrame(confirmation).to_csv(args.output/'confirmation_metrics.csv',index=False)
    save_json(args.output/'status.json',dict(training_complete=True,selected=selected,finalized=False))
    if args.action=='train':
        print('TRAINING COMPLETE. Inspect validation evidence, then run explicit finalization once.',flush=True);return
    def ensemble(name,indices):
        values=[]
        for seed in [42,43,44]:
            model=make_network(X.shape[1],RECIPES[name])
            model.load_state_dict(torch.load(args.output/f'{name}_seed{seed}/best_model.pt',map_location='cpu',weights_only=True))
            pred=predict(model,X[indices],'cpu')
            if RECIPES[name]['centered']:pred+=offset[indices]
            values.append(pred)
        return np.mean(values,axis=0)
    calibration=roles['blend'];test=roles['test']
    base_blend,other_blend=ensemble('baseline',calibration),ensemble(selected,calibration)
    direction=other_blend-base_blend
    denominator=float(direction@direction)
    weight=float(np.clip((data.y[calibration]-base_blend)@direction/denominator,0,1)) if denominator>1e-12 else 0.
    base_test,other_test=ensemble('baseline',test),ensemble(selected,test)
    final_test=base_test+weight*(other_test-base_test)
    base_metrics=metrics(data.y[test],base_test);final_metrics=metrics(data.y[test],final_test)
    results=dict(baseline=base_metrics,candidate=final_metrics,selected_recipe=selected,blend_weight=weight,
                 gates=candidate_gate(base_metrics,final_metrics),scope=config['scope'])
    table=data.meta.iloc[test].copy();table['actual']=data.y[test];table['baseline']=base_test;table['candidate']=final_test
    table.to_csv(args.output/'reserved_test_predictions.csv',index=False)
    pd.DataFrame([dict(model='matched_baseline_ensemble',**base_metrics),dict(model='validation_selected_blend',**final_metrics)]).to_csv(args.output/'final_metrics.csv',index=False)
    save_json(args.output/'blend_selection.json',dict(candidate_weight=weight,rows='blend role only; neither tune nor test'))
    save_json(args.output/'final_results.json',results)
    save_json(args.output/'status.json',dict(training_complete=True,selected=selected,finalized=True))
    save_json(args.output/'evidence_manifest.json',dict(sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in args.output.rglob('*') if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
