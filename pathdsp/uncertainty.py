"""Opt-in dropout-draw diagnostics; no calibrated coverage or trust claims."""
from .interactive import show_chart
import copy
import numpy as np
import torch

class PrivateDropout(torch.nn.Module):
    def __init__(self,p,generator):
        super().__init__();self.p=p;self.generator=generator
    def forward(self,x):
        if not self.training or self.p==0:return x
        keep=torch.rand(x.shape,generator=self.generator,device=x.device)>=self.p
        return x*keep.to(x.dtype)/(1-self.p)

def mc_dropout(model,scaled,passes=30,seed=42,target_scale=1.,target_mean=0.):
    values=np.asarray(scaled,dtype=np.float32)
    if values.ndim!=2 or not 1<=len(values)<=256 or not np.isfinite(values).all():raise ValueError('Finite scaled batch of 1–256 rows required.')
    if not 10<=passes<=200 or not np.isfinite(target_scale) or target_scale<=0 or not np.isfinite(target_mean):raise ValueError('Invalid MC configuration.')
    clone=copy.deepcopy(model).cpu().eval()
    generator=torch.Generator(device='cpu');generator.manual_seed(seed)
    count=0
    def replace(parent):
        nonlocal count
        for name,child in list(parent.named_children()):
            if isinstance(child,torch.nn.Dropout):
                replacement=PrivateDropout(child.p,generator);replacement.train();setattr(parent,name,replacement);count+=1
            else:replace(child)
    replace(clone)
    if not count:raise ValueError('The model has no dropout layers.')
    with torch.no_grad():
        x=torch.from_numpy(values)
        samples=np.stack([clone(x).squeeze(-1).numpy()*target_scale+target_mean for _ in range(passes)])
    if not np.isfinite(samples).all():raise ValueError('Nonfinite MC samples.')
    mean=samples.mean(axis=0);sd=samples.std(axis=0,ddof=1)
    return {'draws':samples,'mean':samples.mean(axis=0),'sd':samples.std(axis=0,ddof=1),
            'normal_low':mean-1.96*sd,'normal_high':mean+1.96*sd,
            'low':np.quantile(samples,.025,axis=0),'high':np.quantile(samples,.975,axis=0),
            'passes':passes,'seed':seed,'status':'Uncalibrated dropout-draw spread; not a 95% confidence/prediction interval or clinical trust score.'}

def show_mc_dropout(bundle,drug,cell,deterministic,observed=None):
    import streamlit as st
    import pandas as pd
    from .inference import prepare_pair_context,inference_model_sha256
    from .workspace_report import record_output
    with st.expander('🎲 MC-dropout variability · experimental'):
        st.caption('Thirty stochastic dropout passes on a private model copy. The main prediction remains deterministic. Small spread does not prove correctness. No High/Low clinical trust badge is assigned.')
        st.caption('Dropout is active after each of the four hidden layers during these passes. See Evaluation → Comparison analysis for observed coverage and pair-level errors.')
        key=(bundle.name,drug,cell,inference_model_sha256(bundle.name))
        if st.button('Run 30-pass variability check'):
            model,metadata,predicted,scaled,shifted,scale,mean=prepare_pair_context(bundle,drug,cell)
            result=mc_dropout(model,scaled,30,42,scale,mean)
            table=pd.DataFrame([{'drug':drug,'cell':cell,'deterministic_neglog10_ic50':deterministic,
                'mc_mean_neglog10_ic50':float(result['mean'][0]),'mc_sd_neglog10_ic50':float(result['sd'][0]),
                'mc_draw_q025_neglog10_ic50':float(result['low'][0]),'mc_draw_q975_neglog10_ic50':float(result['high'][0]),
                'mc_mean_minus_1_96_sd':float(result['normal_low'][0]),
                'mc_mean_plus_1_96_sd':float(result['normal_high'][0]),
                'passes':30,'seed':42,'status':result['status']}])
            if observed is not None:
                table['observed_neglog10_ic50'] = observed
                table['observed_inside_mc_mean_sd_range'] = bool(result['normal_low'][0] <= observed <= result['normal_high'][0])
                table['deterministic_abs_error'] = abs(deterministic - observed)
                table['mc_mean_abs_error'] = abs(float(result['mean'][0]) - observed)
                table['mc_minus_deterministic_abs_error'] = table.mc_mean_abs_error - table.deterministic_abs_error
            draws=pd.DataFrame({'pass':np.arange(1,31),'neglog10_ic50':result['draws'][:,0]})
            st.session_state['mc_diagnostic']=(key,table,draws)
        saved=st.session_state.get('mc_diagnostic')
        if not saved or saved[0]!=key:return
        _,table,draws=saved
        st.dataframe(table,hide_index=True,width='stretch')
        st.caption(f'Main deterministic prediction: {float(deterministic):.3f}. The separate dropout mean does not replace it or change your Z-score, gauge, SHAP or evaluation metrics.')
        st.caption('The 2.5th–97.5th draw percentiles summarize these draws only; empirical coverage must be evaluated separately. They omit unmodeled assay noise and do not establish biological confirmation.')
        st.caption('Mean ± 1.96 × SD gives two bounds for the dropout outputs. SD sets the width and is never the value being checked against those bounds. Where a matched measurement exists, the table shows whether that measurement fell inside. Accuracy comes from measured prediction error, and coverage is assessed across held-out pairs.')
        import plotly.graph_objects as go
        trace=go.Figure(go.Scatter(x=draws['pass'], y=draws['neglog10_ic50'], mode='lines+markers'))
        trace.update_layout(xaxis_title='Dropout pass', yaxis_title='−log10(IC50)', height=280)
        show_chart(trace, key='mc_draw_sequence')
        fig=go.Figure(go.Histogram(x=draws.neglog10_ic50,nbinsx=10,name='Dropout draws',marker_color='#22b8a5'))
        fig.add_vline(x=float(deterministic),line_color='#d28b50',annotation_text='Deterministic estimate')
        fig.add_vline(x=float(table.iloc[0].mc_mean_neglog10_ic50),line_dash='dot',line_color='#659ce3',annotation_text='MC mean')
        fig.update_layout(template='plotly_dark' if st.session_state.get('dark_mode') else 'plotly_white',
            title='30 stochastic outputs · variability, not clinical confidence',xaxis_title='−log10(IC50)',yaxis_title='Draw count',
            paper_bgcolor='rgba(0,0,0,0)',height=280,margin=dict(l=25,r=25,t=55,b=35))
        show_chart(fig,key='mc_draw_histogram')
        st.download_button('Download dropout diagnostic',table.to_csv(index=False),'mc_dropout_diagnostic.csv','text/csv')
        record_output(st.session_state,'uncertainty',{'mc_dropout_summary':table,'mc_dropout_draws':draws},{'drug':drug,'cell':cell,'model_sha256':key[-1]})
