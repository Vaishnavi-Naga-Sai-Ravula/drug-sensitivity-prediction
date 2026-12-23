"""Retrospective drug-effect diagnostics; preserves serving artifacts and predictions."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pathdsp.inference import dataset_resource,model_resource
from pathdsp.model import standardize_transform,predict_scaled
from pathdsp.drug_effect_audit import fit_baselines,baseline_predictions,relative_response,metrics

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(2)
    folder=ROOT/'outputs/drug_effect_audit';folder.mkdir(exist_ok=True)
    rows=[];by_drug=[];audit={};source_files=[]
    for source in ('GDSC','CCLE'):
        bundle=dataset_resource(source)
        if source=='GDSC':
            split_path=ROOT/'outputs/model_split_membership.csv'
            membership=pd.read_csv(split_path)
            fit=membership[(membership.dataset=='GDSC') & (membership.model_split=='fit')]
            keys=set(zip(fit.drug,fit.cell))
            train=np.asarray([(r.drug,r.cell) in keys for r in bundle.meta.itertuples(index=False)])
            test_path=ROOT/'outputs/holdout_predictions.csv';prediction='predicted_neglog10_ic50'
        else:
            split_path=ROOT/'artifacts/ccle_adapted/split_membership.csv'
            membership=pd.read_csv(split_path)
            cells=set(membership.loc[(membership.dataset=='CCLE') & (membership.model_split=='train'),'cell'])
            train=bundle.meta.cell.isin(cells).to_numpy()
            test_path=ROOT/'artifacts/ccle_adapted/ccle_heldout_predictions.csv';prediction='candidate_predicted_neglog10_ic50'
        source_files.extend([split_path,test_path])
        stats=fit_baselines(bundle.meta.loc[train],bundle.y[train])
        frame=pd.read_csv(test_path);actual=frame.actual_neglog10_ic50.to_numpy(float)
        candidates={'served_checkpoint':frame[prediction].to_numpy(float),**baseline_predictions(frame,stats)}
        audit[source]={'fit_rows':int(train.sum()),'test_rows':len(frame),
            'unseen_drug_baseline_fallback_rows':int((~frame.drug.isin(stats['drug_mean'])).sum()),
            'unseen_cell_baseline_fallback_rows':int((~frame.cell.isin(stats['cell_mean'])).sum())}
        if source=='GDSC':
            model,metadata,_=model_resource()
            raw=np.stack([bundle.pair_features(r.drug,r.cell) for r in frame.itertuples(index=False)])
            scaled=standardize_transform(raw,np.asarray(metadata['imputation_medians']),np.asarray(metadata['scaler_means']),np.asarray(metadata['scaler_scales']))
            reproduced=predict_scaled(model,scaled,batch_size=256)
            np.testing.assert_allclose(reproduced,candidates['served_checkpoint'],atol=1e-5)
            cell_columns=sorted(i for group in ('EXP','MUT-Net','CNV-Net') for i in bundle.feature_groups[group])
            fixed=scaled.copy();fixed[:,cell_columns]=0
            candidates['cell_features_at_fit_mean']=predict_scaled(model,fixed,batch_size=256)
            shuffled=scaled.copy();order=np.random.default_rng(42).permutation(len(frame))
            shuffled[:,cell_columns]=scaled[order][:,cell_columns]
            candidates['cell_feature_blocks_shuffled']=predict_scaled(model,shuffled,batch_size=256)
        z_actual,fallback=relative_response(actual,frame,stats)
        audit[source]['relative_scale_fallback_rows']=fallback
        for name,predicted in candidates.items():
            z_prediction,_=relative_response(predicted,frame,stats)
            for scale,a,p in [('neglog10_IC50',actual,predicted),('same_drug_fit_relative_Z',z_actual,z_prediction)]:
                rows.append({'source':source,'model_or_control':name,'scale':scale,**metrics(a,p)})
            for drug,positions in frame.groupby('drug').indices.items():
                a=actual[positions];p=np.asarray(predicted)[positions]
                correlation=float(np.corrcoef(a,p)[0,1]) if len(a)>=3 and np.ptp(a)>1e-12 and np.ptp(p)>1e-12 else None
                by_drug.append({'source':source,'model_or_control':name,'drug':drug,
                                'within_drug_pearson':correlation,**metrics(a,p)})
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    pd.DataFrame(by_drug).to_csv(folder/'per_drug_metrics.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame_metrics=pd.DataFrame(rows)
    figure,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for axis,source in zip(axes,('GDSC','CCLE')):
        selected=frame_metrics[(frame_metrics.source==source)&frame_metrics.model_or_control.isin(['served_checkpoint','drug_mean','additive_means'])]
        pivot=selected.pivot(index='model_or_control',columns='scale',values='r2')
        pivot.rename(columns={'neglog10_IC50':'Original response scale','same_drug_fit_relative_Z':'Training-drug relative response'}).plot.bar(ax=axis,color=['#147d86','#d3944b'],rot=15)
        axis.axhline(0,color='#555555',linewidth=.8);axis.set_title(source+' saved test · retrospective audit')
        axis.set_ylabel('R² (not clinical accuracy)');axis.set_xlabel('');axis.grid(axis='y',alpha=.2)
        axis.legend(fontsize=8)
    figure.suptitle('Drug-average baseline versus served model · independent clinical validity not established')
    figure.savefig(folder/'baseline_comparison.png',dpi=140);plt.close(figure)
    audit['protocol']={
        'source':'Slide-supported research ideas from linked milestone video; local transcript may contain speech-recognition errors.',
        'video':'https://www.youtube.com/watch?v=hZipONccyiY',
        'references':'https://www.nature.com/articles/s41698-024-00583-0',
        'fitting':'All baseline means and SDs use recorded fitting responses only. Unseen entities fall back to fitting global values, with counts recorded.',
        'relative_Z':'(fitting drug mean of negative-log target minus target) / fitting drug SD; same sensitivity direction as displayed Z. Raw predictions remain unchanged.',
        'controls':'GDSC only: fixed cell features at standardized fitting mean, and shuffled intact standardized cell-feature blocks; drug features preserved. These are inference perturbations, not separately retrained ablations.',
        'limitations':['Historical holdout reuse and cross-source cell-identity exposure remain. This is not independent final validation.',
                      'Perturbations can be out of distribution and do not establish pathway causation or patient benefit.',
                      'CCLE candidate is evaluated on its original within-source test, not external GDSC-only transfer.',
                      'No AUC/GR/DSS or new wet-lab measurements are fabricated from IC50.'],
        'sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_files+[ROOT/'artifacts/model.pt',ROOT/'artifacts/ccle_adapted/model.pt']}}
    (folder/'protocol.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
