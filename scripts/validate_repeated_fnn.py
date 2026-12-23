"""Repeated tenfold research validation on the available bundle, not exact paper reproduction."""
from pathlib import Path
import sys,argparse,json,copy,hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold,train_test_split
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN,standardize_fit,standardize_transform,predict_scaled
from pathdsp.drug_effect_audit import metrics

def partitions(n,folds=10,repeats=5,seed=42):
    for repeat in range(repeats):
        for fold,(development,test) in enumerate(KFold(folds,shuffle=True,random_state=seed+repeat).split(np.arange(n))):
            fit,tune=train_test_split(development,test_size=.1,random_state=seed+repeat*100+fold)
            yield repeat,fold,fit,tune,test

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--folds',type=int,default=10);parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=60);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    if args.folds<2 or args.repeats<1 or args.epochs<1:raise ValueError('Invalid validation counts')
    output=args.output.resolve()
    if output.exists():raise ValueError('Choose a new output directory; no existing experiment or serving files are overwritten.')
    if output==ROOT/'artifacts' or ROOT/'artifacts' in output.parents:raise ValueError('Serving artifact directories are protected.')
    output.mkdir(parents=True)
    bundle=build_dataset('GDSC',include_examples=not args.plan_only)
    plans=list(partitions(len(bundle.y),args.folds,args.repeats,args.seed))
    plan=[{'repeat':r+1,'fold':f+1,'fit_rows':len(fit),'tune_rows':len(tune),'test_rows':len(test)} for r,f,fit,tune,test in plans]
    pd.DataFrame(plan).to_csv(output/'fold_plan.csv',index=False)
    protocol={'folds':args.folds,'repeats':args.repeats,'planned_fits':len(plans),'completed_fits':0,
        'plan_only':args.plan_only,'seed':args.seed,'epochs_limit':args.epochs,
        'input_features':len(bundle.feature_names),
        'recipe':'Fresh PathDSP-family FNN; Xavier/AdamW/MSE; training-only scaling; early stopping on inner tuning rows. Modified serving recipe, not exact author Kaiming/Adam/RMSE replication.',
        'limitations':'Available 1031-feature bundle; historical data already used in development; this is not independent external or clinical validation. Paper-style full historical raw processing is not reproduced.',
        'archive_sha256':hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest()}
    path=output/'protocol.json';path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if args.plan_only:
        print(f'Recorded {len(plans)} fold plans; zero models trained.');return
    torch.set_num_threads(2);scores=[]
    for repeat,fold,fit,tune,test in plans:
        torch.manual_seed(args.seed+repeat*100+fold)
        med,mean,sd=standardize_fit(bundle.X[fit]);x=standardize_transform(bundle.X,med,mean,sd)
        model=PathDSPFNN(x.shape[1])
        for layer in model.modules():
            if isinstance(layer,torch.nn.Linear):torch.nn.init.xavier_uniform_(layer.weight);torch.nn.init.zeros_(layer.bias)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0001)
        loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x[fit]),torch.from_numpy(bundle.y[fit,None])),batch_size=256,shuffle=True)
        best=float('inf');stale=0;history=[]
        for epoch in range(args.epochs):
            model.train()
            for features,target in loader:
                optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(model(features),target)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            score=metrics(bundle.y[tune],predict_scaled(model,x[tune],batch_size=256))['rmse']
            history.append({'epoch':epoch+1,'tune_rmse':score})
            if score<best-1e-5:best=score;state=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            if stale>=10:break
        model.load_state_dict(state)
        prediction=predict_scaled(model,x[test],batch_size=256)
        prefix=f'repeat_{repeat+1:02}_fold_{fold+1:02}'
        result=bundle.meta.iloc[test].copy();result['actual_neglog10_ic50']=bundle.y[test];result['predicted_neglog10_ic50']=prediction
        result.to_csv(output/(prefix+'_predictions.csv'),index=False)
        membership=bundle.meta.copy();membership['role']='fit';membership.loc[tune,'role']='tune';membership.loc[test,'role']='test'
        membership.to_csv(output/(prefix+'_membership.csv'),index=False)
        pd.DataFrame(history).to_csv(output/(prefix+'_history.csv'),index=False)
        scores.append({'repeat':repeat+1,'fold':fold+1,'epochs':len(history),**metrics(bundle.y[test],prediction)})
        pd.DataFrame(scores).to_csv(output/'fold_metrics.csv',index=False)
        protocol['completed_fits']=len(scores);path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        print(scores[-1],flush=True)
    repeat_metrics=pd.DataFrame(scores).groupby('repeat')[['mae','rmse','r2']].mean()
    repeat_metrics.to_csv(output/'repeat_mean_fold_metrics.csv')
    repeat_metrics.agg(['mean','std']).to_csv(output/'repeat_summary.csv')

if __name__=='__main__':main()
