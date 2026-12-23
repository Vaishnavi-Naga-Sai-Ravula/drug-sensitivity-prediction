"""Complementary categorical tabular models; reuse uploaded neural weights without retraining."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
import catboost
from catboost import CatBoostRegressor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN,standardize_transform
from scripts.compare_training_50 import metrics,predict,save_json
from scripts.run_validated_search_50 import candidate_gate

CONFIGS=[dict(name='rmse_depth6',depth=6,loss='RMSE'),dict(name='rmse_depth8',depth=8,loss='RMSE'),
         dict(name='mae_depth6',depth=6,loss='MAE'),dict(name='mae_depth8',depth=8,loss='MAE')]


def fitting_offsets(meta,y,fit):
    fallback=float(y[fit].mean())
    frame=meta.iloc[fit][['drug']].copy();frame['y']=y[fit]
    grouped=frame.groupby('drug').y.agg(['sum','count'])
    reference=(grouped['sum']+10*fallback)/(grouped['count']+10)
    return meta.drug.map(reference).fillna(fallback).to_numpy(dtype=np.float32)


def convex_weight(actual,baseline,other):
    direction=other-baseline;denominator=float(direction@direction)
    return float(np.clip((actual-baseline)@direction/denominator,0,1)) if denominator>1e-12 else 0.


def align_source_predictions(original,meta):
    if original.duplicated(['drug','cell']).any():raise ValueError('Duplicate uploaded prediction pairs.')
    positions=pd.MultiIndex.from_frame(original[['drug','cell']]).get_indexer(pd.MultiIndex.from_frame(meta[['drug','cell']]))
    if len(original)!=len(meta) or (positions<0).any():raise ValueError('Uploaded prediction membership differs.')
    return original.iloc[positions].reset_index(drop=True)


def load_neural_prediction(archive,bundle,membership):
    """Rebuild the previously selected neural blend; no fitting to new targets."""
    result=json.loads(archive.read('final_results.json'))
    selected=result['selected_recipe'];blend_weight=result['blend_weight']
    recipes=json.loads(archive.read('protocol.json'))['recipes']
    fit=np.flatnonzero(membership.role.eq('fit'))
    offset=fitting_offsets(bundle.meta,bundle.y,fit)
    with np.load(io.BytesIO(archive.read('preprocessing.npz'))) as scaler:
        X=standardize_transform(bundle.X,scaler['medians'],scaler['means'],scaler['scales'])
    predictions={}
    for name in dict.fromkeys(['baseline',selected]):
        ensemble=[]
        for seed in [42,43,44]:
            model=PathDSPFNN(X.shape[1])
            model.load_state_dict(torch.load(io.BytesIO(archive.read(f'{name}_seed{seed}/best_model.pt')),map_location='cpu',weights_only=True))
            values=predict(model,X,'cpu')
            if recipes[name]['centered']:values+=offset
            ensemble.append(values)
        predictions[name]=np.mean(ensemble,axis=0)
    return predictions['baseline']+blend_weight*(predictions[selected]-predictions['baseline'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','finalize','export'],default='plan')
    parser.add_argument('--device',choices=['CPU','GPU'],default='GPU')
    parser.add_argument('--iterations',type=int,default=2000)
    parser.add_argument('--max-new-models',type=int,default=1)
    args=parser.parse_args()
    if args.iterations<1 or args.max_new_models<1:raise ValueError('Positive tree-iteration and work limits required.')
    if args.output.resolve()==ROOT/'artifacts' or ROOT/'artifacts' in args.output.resolve().parents:raise ValueError('Serving artifacts protected.')
    torch.set_num_threads(2)
    bundle=build_dataset('GDSC')
    with zipfile.ZipFile(args.archive) as archive:
        manifest=json.loads(archive.read('evidence_manifest.json'))
        for name,expected in manifest['sha256'].items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=expected:raise ValueError('Uploaded evidence mismatch: '+name)
        source_protocol=json.loads(archive.read('protocol.json'))
        if source_protocol['data_sha256']!=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest():raise ValueError('Different source data.')
        if source_protocol['feature_names']!=bundle.feature_names:raise ValueError('Feature order differs.')
        membership=pd.read_csv(io.BytesIO(archive.read('membership.csv')))
    pd.testing.assert_frame_equal(membership[['drug','cell']],bundle.meta[['drug','cell']],check_dtype=False)
    if membership.duplicated(['drug','cell']).any() or set(membership.role)!=set(['fit','tune','blend','test']):raise ValueError('Invalid source membership.')
    roles={role:np.flatnonzero(membership.role.eq(role)) for role in ['fit','tune','blend','test']}
    protocol=dict(source_archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        data_sha256=source_protocol['data_sha256'],configs=CONFIGS,device=args.device,iterations=args.iterations,
        feature_names=bundle.feature_names,catboost_version=catboost.__version__,torch_version=str(torch.__version__),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'pathdsp/data.py',ROOT/'pathdsp/model.py',ROOT/'scripts/run_validated_search_50.py']},
        fit_pairs=len(roles['fit']),tune_pairs=len(roles['tune']),blend_pairs=len(roles['blend']),test_pairs=len(roles['test']),
        method='CatBoost on numeric features plus drug/cell categorical IDs; fitting-only drug-centered residuals; '
               'tuning selects tree checkpoint/configuration; separate blend rows select tree/neural weight.',
        scope='Retrospective known-entity pair experiment. Test results already inspected in prior search. '
              'Not independent validation or unseen-drug/cell prediction. No guarantee or automatic serving promotion.')
    args.output.mkdir(parents=True,exist_ok=True)
    pp=args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=protocol:raise ValueError('Config/source/version mismatch. Preserve original setup or use new output folder.')
    else:
        if len(list(args.output.iterdir())):raise ValueError('Use an empty new experiment folder.')
        save_json(pp,protocol);membership.to_csv(args.output/'membership.csv',index=False)
    if args.action=='export':
        with zipfile.ZipFile(args.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for path in args.output.rglob('*'):
                if path.is_file() and path.suffix not in ['.snapshot','.tmp']:z.write(path,path.relative_to(args.output))
        print('Exported',args.output.with_suffix('.zip'),flush=True);return
    if args.action=='plan':
        print(f'Four complementary tabular fits, at most {args.iterations} boosting iterations each, early stopping. '
              'No neural retraining. Tree iterations are not neural epochs. Known-entity scope only.',flush=True);return
    if (args.output/'final_results.json').exists():print('Final results frozen. Export evidence.',flush=True);return
    fit,tune,cal,test=[roles[k] for k in ['fit','tune','blend','test']]
    offset=fitting_offsets(bundle.meta,bundle.y,fit)
    X=pd.DataFrame(bundle.X,columns=bundle.feature_names)
    X['DrugID']=bundle.meta.drug.astype(str).to_numpy();X['CellID']=bundle.meta.cell.astype(str).to_numpy()
    if not (args.output/'neural_predictions.npy').exists():
        with zipfile.ZipFile(args.archive) as archive:
            neural=load_neural_prediction(archive,bundle,membership)
            original=pd.read_csv(io.BytesIO(archive.read('reserved_test_predictions.csv')))
            original=align_source_predictions(original,bundle.meta.iloc[test])
            if not np.allclose(neural[test],original.candidate,atol=2e-5,rtol=1e-5):
                raise ValueError('Reconstructed neural predictions differ from uploaded evidence.')
        np.save(args.output/'neural_predictions.npy',neural)
        save_json(args.output/'neural_cache.json',dict(sha256=hashlib.sha256((args.output/'neural_predictions.npy').read_bytes()).hexdigest()))
    if hashlib.sha256((args.output/'neural_predictions.npy').read_bytes()).hexdigest()!=json.loads((args.output/'neural_cache.json').read_text())['sha256']:raise ValueError('Neural prediction cache changed.')
    neural=np.load(args.output/'neural_predictions.npy')
    target=bundle.y-offset
    completed=[];new=0
    for cfg in CONFIGS:
        folder=args.output/cfg['name'];folder.mkdir(exist_ok=True)
        done=folder/'done.json'
        if done.exists():
            record=json.loads(done.read_text())
            for name,expected in record['sha256'].items():
                if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:raise ValueError('Completed tree output changed.')
            completed.append(record['tuning_metrics']);continue
        if args.action=='finalize':raise ValueError('Training incomplete: continue train action.')
        model=CatBoostRegressor(iterations=args.iterations,depth=cfg['depth'],loss_function=cfg['loss'],
            eval_metric='RMSE',learning_rate=.04,l2_leaf_reg=5,random_seed=42,task_type=args.device,
            thread_count=4,allow_writing_files=True,train_dir=str((folder/'training_log').resolve()))
        print('Training',cfg['name'],flush=True)
        model.fit(X.iloc[fit],target[fit],cat_features=['DrugID','CellID'],
            eval_set=(X.iloc[tune],target[tune]),early_stopping_rounds=100,use_best_model=True,
            save_snapshot=True,snapshot_file=str((folder/'training.snapshot').resolve()),snapshot_interval=30,verbose=200)
        values=model.predict(X)+offset
        score=dict(candidate=cfg['name'],trees=int(model.tree_count_),**metrics(bundle.y[tune],values[tune]))
        np.save(folder/'predictions.npy',values);model.save_model(str(folder/'model.cbm'))
        save_json(done,dict(tuning_metrics=score,sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['model.cbm','predictions.npy']}))
        completed.append(score);new+=1
        pd.DataFrame(completed).to_csv(args.output/'tuning_metrics.csv',index=False)
        if new>=args.max_new_models and len(completed)<len(CONFIGS):print('Model saved. Continue training.',flush=True);return
    tuning=pd.DataFrame(completed).sort_values(['rmse','mae']);tuning.to_csv(args.output/'tuning_metrics.csv',index=False)
    selected=str(tuning.iloc[0].candidate)
    save_json(args.output/'status.json',dict(training_complete=True,selected=selected,finalized=False))
    if args.action=='train':print('TRAINING COMPLETE. Run finalization.',flush=True);return
    tree=np.load(args.output/selected/'predictions.npy')
    weight=convex_weight(bundle.y[cal],neural[cal],tree[cal])
    hybrid=neural+weight*(tree-neural)
    scores={name:metrics(bundle.y[test],values[test]) for name,values in [('uploaded_neural',neural),('selected_tree',tree),('hybrid',hybrid)]}
    pd.DataFrame([dict(model=name,**row) for name,row in scores.items()]).to_csv(args.output/'final_metrics.csv',index=False)
    table=bundle.meta.iloc[test].copy();table['actual']=bundle.y[test]
    for name,values in [('uploaded_neural',neural),('selected_tree',tree),('hybrid',hybrid)]:table[name]=values[test]
    table.to_csv(args.output/'retrospective_test_predictions.csv',index=False)
    result=dict(selected=selected,tree_weight=weight,metrics=scores,gates=candidate_gate(scores['uploaded_neural'],scores['hybrid']),scope=protocol['scope'])
    save_json(args.output/'final_results.json',result)
    save_json(args.output/'status.json',dict(training_complete=True,selected=selected,finalized=True))
    save_json(args.output/'evidence_manifest.json',dict(sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.rglob('*') if p.is_file() and p.suffix not in ['.snapshot','.tmp'] and p.name!='evidence_manifest.json'}))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
