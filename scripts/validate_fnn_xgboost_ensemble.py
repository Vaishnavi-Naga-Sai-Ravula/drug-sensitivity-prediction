"""Offline FNN/XGBoost blending experiment; never replaces serving checkpoints."""
from pathlib import Path
import sys,argparse,json,copy,hashlib,time
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset
from pathdsp.model import PathDSPFNN,standardize_fit,standardize_transform,predict_scaled
from pathdsp.research import partition,conformal_radius
from pathdsp.drug_effect_audit import metrics

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--trees',type=int,default=500)
    parser.add_argument('--seed',type=int,default=20261110)
    args=parser.parse_args()
    if args.epochs<1 or args.trees<1:raise ValueError('Positive training limits required.')
    folder=args.output.resolve()
    if folder.exists() or folder==ROOT or ROOT/'artifacts' in folder.parents or folder==ROOT/'artifacts':
        raise ValueError('Choose a fresh isolated research folder, outside serving artifacts.')
    from xgboost import XGBRegressor
    folder.mkdir(parents=True)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    bundle=build_dataset('GDSC');parts=partition(bundle.meta,'cell',args.seed)
    membership=bundle.meta.copy();membership['role']='unassigned'
    for role,index in parts.items():membership.loc[index,'role']=role
    membership.to_csv(folder/'membership.csv',index=False)
    med,mean,scale=standardize_fit(bundle.X[parts['fit']]);x=standardize_transform(bundle.X,med,mean,scale)
    started=time.perf_counter();model=PathDSPFNN(x.shape[1])
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):torch.nn.init.xavier_uniform_(layer.weight);torch.nn.init.zeros_(layer.bias)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0001)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x[parts['fit']]),torch.from_numpy(bundle.y[parts['fit'],None])),batch_size=256,shuffle=True)
    best=float('inf');stale=0;history=[]
    for epoch in range(args.epochs):
        model.train()
        for features,target in loader:
            optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(model(features),target)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        score=metrics(bundle.y[parts['tune']],predict_scaled(model,x[parts['tune']],batch_size=256))['rmse']
        history.append({'epoch':epoch+1,'tune_rmse':score})
        if score<best-1e-5:best=score;state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if (epoch+1)%5==0:print('Fresh FNN epoch',epoch+1,'tune RMSE',score,flush=True)
        if stale>=8:break
    model.load_state_dict(state);model.eval()
    tree=XGBRegressor(n_estimators=args.trees,max_depth=5,learning_rate=.04,subsample=.8,colsample_bytree=.8,
        tree_method='hist',max_bin=128,n_jobs=2,objective='reg:squarederror',eval_metric='rmse',
        early_stopping_rounds=30,random_state=args.seed)
    print('Training XGBoost on fitting cells; early stopping uses tuning cells only.',flush=True)
    tree.fit(x[parts['fit']],bundle.y[parts['fit']],eval_set=[(x[parts['tune']],bundle.y[parts['tune']])],verbose=False)
    fp={role:predict_scaled(model,x[index],batch_size=256) for role,index in parts.items() if role!='fit'}
    xp={role:tree.predict(x[index]) for role,index in parts.items() if role!='fit'}
    grid=[{'fnn_weight':float(w),'tune_rmse':metrics(bundle.y[parts['tune']],w*fp['tune']+(1-w)*xp['tune'])['rmse']} for w in np.linspace(0,1,11)]
    weight=min(grid,key=lambda row:row['tune_rmse'])['fnn_weight']
    pd.DataFrame(grid).to_csv(folder/'tuning_weights.csv',index=False)
    summaries=[]
    for name,calibration,prediction in [
        ('fresh_fnn',fp['calibration'],fp['test']),
        ('xgboost',xp['calibration'],xp['test']),
        ('tune_selected_blend',weight*fp['calibration']+(1-weight)*xp['calibration'],weight*fp['test']+(1-weight)*xp['test'])]:
        actual=bundle.y[parts['test']]
        radius=conformal_radius(bundle.y[parts['calibration']],calibration,alpha=.1)
        summaries.append({'model':name,**metrics(actual,prediction),'nominal_coverage':.9,
            'test_coverage':float(np.mean(np.abs(actual-prediction)<=radius)),
            'interval_width_log_scale':2*radius,'fnn_weight':weight if name=='tune_selected_blend' else None})
        table=bundle.meta.iloc[parts['test']].copy();table['actual_neglog10_ic50']=actual
        table['predicted_neglog10_ic50']=prediction;table['lower_nominal90']=prediction-radius;table['upper_nominal90']=prediction+radius
        table.to_csv(folder/(name+'_test_predictions.csv'),index=False)
    pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False)
    pd.DataFrame(history).to_csv(folder/'fnn_history.csv',index=False)
    torch.save(model.state_dict(),folder/'research_fnn.pt');tree.save_model(folder/'research_xgboost.json')
    np.savez(folder/'research_scaler.npz',medians=med,means=mean,scales=scale)
    protocol={'scope':'Offline research only; no serving checkpoint or output replaced.',
        'design':'GDSC cell-disjoint fit/tune/calibration/test. Previously used repository data; not independent final validation.',
        'seed':args.seed,'feature_names':bundle.feature_names,'fnn_weight_selected_on_tune':weight,
        'weight_selection':'11 fixed convex weights selected only on tuning responses; test labels do not select weights.',
        'intervals':'Separate calibration residuals; nominal 90% split-conformal intervals. Group/cell dependence and shift limit guarantees; empirical test coverage reported. Never applied to serving predictions or clinical trust badges.',
        'rows':{role:len(index) for role,index in parts.items()},
        'cell_counts':{role:int(bundle.meta.iloc[index].cell.nunique()) for role,index in parts.items()},
        'runtime_seconds':time.perf_counter()-started,
        'archive_sha256':hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
        'serving_model_sha256':hashlib.sha256((ROOT/'artifacts/model.pt').read_bytes()).hexdigest(),
        'status':'One exploratory experiment. No promised R², clinical validity, global novelty or production readiness.'}
    (folder/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)

if __name__=='__main__':main()
