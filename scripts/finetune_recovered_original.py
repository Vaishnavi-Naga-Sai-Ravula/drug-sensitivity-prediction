"""Continue original-feature screen checkpoints in a NEW experiment, preserving source evidence."""
import copy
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
from pathdsp.model import standardize_fit,standardize_transform
from scripts.compare_training_50 import save_json
from scripts.run_matched_cv_50 import fold_roles
from scripts.run_validated_search_50 import train_chunk,drug_offsets,RECIPES,make_network
from scripts.compare_training_50 import metrics,predict
from scripts.train_author_recipe_50 import atomic_checkpoint


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--action',choices=['plan','train','summarize','export'],default='plan')
    parser.add_argument('--epochs',type=int,default=150)
    parser.add_argument('--max-new-epochs',type=int,default=25)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if not 1<=args.epochs<=150 or args.max_new_epochs<1:raise ValueError('New fine-tuning ceiling1..150 and positive epoch chunk required.')
    source=args.source.resolve();output=args.output.resolve()
    if source==output or source in output.parents or output in source.parents:raise ValueError('Source and destination must be separate nonnested directories.')
    if output==ROOT/'artifacts' or ROOT/'artifacts' in output.parents:raise ValueError('Serving artifacts protected.')
    old=json.loads((source/'protocol.json').read_text())
    if old.get('epochs')!=50 or old.get('folds_screened')!=[1,2,3]:raise ValueError('Expected original completed50-epoch three-fold feature screen.')
    # Fresh optimizer: source weights are loaded on CPU, then trained on the requested device.
    for name in ['scripts/run_validated_search_50.py','scripts/run_matched_cv_50.py','pathdsp/data.py','pathdsp/model.py']:
        if old['code_sha256'].get(name)!=sha(ROOT/name):raise ValueError('Source dependency changed: '+name)
    torch.set_num_threads(2)
    bundle=build_dataset('GDSC')
    if old['data_sha256']!=sha(ROOT/'app_data/pathdsp_core.zip'):raise ValueError('Source data mismatch.')
    config=dict(epochs=args.epochs,device=args.device,source_protocol_sha256=sha(source/'protocol.json'),
                data_sha256=old['data_sha256'],torch_version=str(torch.__version__),code_sha256=sha(Path(__file__)),
                source_checkpoints={f'fold{fold}_original':sha(source/f'fold{fold}_original/best_model.pt') for fold in [1,2,3]},
                scope='Continuation of three original-feature inner-validation models only, not outer-test/CV evaluation. '
                      'Source remains intact. WEIGHTS-ONLY warm start; fresh AdamW lr0.00005 and fresh scheduler, patience12. Not exact optimizer resume.')
    pp=output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=config:raise ValueError('Source/configuration changed. Preserve original settings or use a new folder.')
    else:
        if output.exists():raise ValueError('Choose a fresh output directory.')
        output.mkdir(parents=True);save_json(pp,config)
    if args.action=='export':
        with zipfile.ZipFile(output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for path in output.rglob('*'):
                if path.is_file() and path.name!='last_epoch.pt':archive.write(path,path.relative_to(output))
        print('Exported',output.with_suffix('.zip'),flush=True);return
    if args.action=='plan':
        print(f'Fine-tune3 recovered best models for at most{args.epochs} NEW epochs each; fresh optimizer lr0.00005, early-stop12. No test scores.',flush=True);return
    if (output/'extension_results.json').exists():print('Extension frozen. Export evidence.',flush=True);return
    if args.action=='train' and args.device=='cuda' and not torch.cuda.is_available():raise ValueError('GPU unavailable; preserve progress and resume later.')
    rows=[]
    for fold,roles in list(fold_roles(len(bundle.y),42,10))[:3]:
        folder=output/f'fold{fold}_original';src=source/f'fold{fold}_original'
        was_done=(folder/'done.json').exists()
        if args.action=='summarize' and not was_done:raise ValueError('Continue training first.')
        folder.mkdir(exist_ok=True)
        scaler=standardize_fit(bundle.X[roles['fit']]);X=standardize_transform(bundle.X,*scaler)
        saved=np.load(src/'preprocessing.npz')
        for key,expected in zip(['medians','means','scales'],scaler):
            if not np.array_equal(saved[key],expected):raise ValueError('Preprocessing mismatch; do not continue this checkpoint.')
        offset,reference,fallback=drug_offsets(bundle.meta,bundle.y,roles['fit'])
        membership=bundle.meta.copy();membership['role']=''
        for role,indices in roles.items():membership.loc[indices,'role']=role
        pd.testing.assert_frame_equal(pd.read_csv(src/'membership.csv'),membership,check_dtype=False)
        membership.to_csv(folder/'membership.csv',index=False)
        np.savez(folder/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
        reference.to_csv(folder/'drug_reference.csv');save_json(folder/'target_reference.json',dict(fitting_mean=fallback,shrinkage=10))
        if not (folder/'last_epoch.pt').exists():
            record=json.loads((src/'done.json').read_text())
            if sha(src/'best_model.pt')!=record['sha256']['best_model.pt']:
                raise ValueError('Recovered source weights failed verification.')
            torch.manual_seed(42+fold)
            if args.device=='cuda':torch.cuda.manual_seed_all(42+fold)
            model=make_network(X.shape[1],RECIPES['drug_centered']).to(args.device)
            model.load_state_dict(torch.load(src/'best_model.pt',map_location=args.device,weights_only=True))
            initial_score=metrics(bundle.y[roles['tune']],predict(model,X[roles['tune']],args.device)+offset[roles['tune']])['rmse']
            expected=record['tuning_metrics']['rmse']
            if not np.isclose(initial_score,expected,atol=2e-5,rtol=1e-5):
                raise ValueError('Recovered model validation score does not match source.')
            optimizer=torch.optim.AdamW(model.parameters(),lr=.00005,weight_decay=.0001)
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-5)
            atomic_checkpoint(folder/'last_epoch.pt',dict(epoch=0,stale=0,best=float(initial_score),
                history=[dict(epoch=0,tuning_rmse=float(initial_score),learning_rate=.00005,seconds=0.)],
                best_state=copy.deepcopy(model.state_dict()),model=model.state_dict(),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                generator=torch.Generator().manual_seed(42+fold).get_state(),rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if args.device=='cuda' else torch.empty(0,dtype=torch.uint8)))
        result=train_chunk(folder,X,bundle.y,offset,roles,RECIPES['drug_centered'],42+fold,args.epochs,args.device,args.max_new_epochs)
        if result is not None:
            initial=json.loads((src/'done.json').read_text())['tuning_metrics']
            rows.append(dict(fold=fold,initial_rmse=initial['rmse'],initial_mae=initial['mae'],**result))
        if args.action=='train' and not was_done:
            save_json(output/'status.json',dict(training_complete=False,current_fold=fold))
            print('Epoch work saved; continue pending extension.',flush=True);return
    frame=pd.DataFrame(rows);frame.to_csv(output/'validation_comparison.csv',index=False)
    save_json(output/'status.json',dict(training_complete=True,summarized=False))
    if args.action=='train':print('TRAINING COMPLETE. Run summary.',flush=True);return
    mean_delta=float((frame.initial_rmse-frame.rmse).mean())
    save_json(output/'extension_results.json',dict(mean_initial_rmse=float(frame.initial_rmse.mean()),
        mean_extended_rmse=float(frame.rmse.mean()),mean_rmse_reduction=mean_delta,
        material_validation_gain=mean_delta>=.005,outer_test_evaluated=False,published_targets_established=False,
        serving_promotion_approved=False,scope=config['scope'],
        next_step='Confirm on matched outer evaluation only if material improvement; otherwise stop epoch extension.'))
    save_json(output/'status.json',dict(training_complete=True,summarized=True))
    save_json(output/'evidence_manifest.json',dict(sha256={str(p.relative_to(output)):sha(p) for p in output.rglob('*')
              if p.is_file() and p.name not in ['last_epoch.pt','evidence_manifest.json']}))
    print(frame.to_string(index=False),flush=True)


if __name__=='__main__':main()
