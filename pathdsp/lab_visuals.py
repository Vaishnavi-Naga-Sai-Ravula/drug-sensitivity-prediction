"""Scientific views built from real values; illustrative scenes are labeled separately."""
from .interactive import show_chart
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]


def html_view(document,height,alt):
    if hasattr(st,'iframe'):
        st.iframe(document,height=height,alt=alt)
    else:
        components.html(document,height=height)


@st.cache_data(max_entries=1)
def drug_gene_evidence():
    path=ROOT/'app_data/drug_gene_evidence.csv'
    return pd.read_csv(path).fillna('') if path.is_file() else pd.DataFrame()


def gene_evidence_network(drug):
    with st.expander('Explore reported drug–gene evidence'):
        evidence=drug_gene_evidence()
        if evidence.empty:
            st.info('No packaged drug–gene annotations are available.');return
        evidence=evidence[evidence.catalogue_drug.str.casefold().eq(drug.casefold())]
        if evidence.empty:
            st.info('No exact-name DGIdb annotation is packaged for this drug. No gene links are inferred.');return
        st.caption('DGIdb 5.0.13, supplied September 2026 snapshot. Edges are reported drug–gene associations from the named sources, independent of SHAP. They do not establish clinical effectiveness or causal response.')
        st.dataframe(evidence,hide_index=True,width='stretch')
        st.download_button('Download drug–gene evidence',evidence.to_csv(index=False),'drug_gene_evidence.csv','text/csv')
        genes=sorted(evidence.gene_name.unique())[:30]
        if st.button('Render drug–gene network',key='gene_network_'+drug):
            fig=go.Figure();angles=np.linspace(0,2*np.pi,len(genes),endpoint=False)
            x=np.cos(angles);y=np.sin(angles);z=.4*np.sin(angles*2)
            for i,gene in enumerate(genes):
                sources=', '.join(sorted(evidence.loc[evidence.gene_name.eq(gene),'interaction_source_db_name'].unique()))
                fig.add_trace(go.Scatter3d(x=[0,x[i]],y=[0,y[i]],z=[0,z[i]],mode='lines',name=gene,
                    line={'color':'#6c9faa','width':3},text=[sources,sources],hovertemplate='%{text}<extra></extra>',showlegend=False))
            dark=st.session_state.get('dark_mode',False)
            fig.add_trace(go.Scatter3d(x=[0]+x.tolist(),y=[0]+y.tolist(),z=[0]+z.tolist(),mode='markers+text',
                text=[drug]+genes,
                marker={'size':[17]+[9]*len(genes),
                        'color':['#ff9a6c' if dark else '#c95b38']+['#67f3ca' if dark else '#0b7b73']*len(genes),
                        'line':{'width':0.8,'color':'#071726' if dark else '#ffffff'}},
                hovertemplate='%{text}<extra></extra>',showlegend=False))
            fig.update_layout(height=470,title=f'{drug} · Reported 3D Drug–Gene Evidence Network',
                template='plotly_dark' if dark else 'plotly_white',
                paper_bgcolor='#0c1d2c' if dark else '#ffffff',
                font_color='#edf6fb' if dark else '#0f2a3b',
                scene={k:{'visible':False} for k in ('xaxis','yaxis','zaxis')},margin=dict(l=0,r=0,t=48,b=0))
            from .oncology_3d import add_3d_orbit_controls
            add_3d_orbit_controls(fig,dark=dark,radius=1.8,elevation=0.55)
            show_chart(fig,key='drug_gene_network')
            st.caption('Network displays up to 30 genes alphabetically; the table and download retain every matching evidence record.')


def response_gauge(target, observed=None, zscore=None, reference=None, drug=None, *, paired=False):
    """Continuous log-concentration ruler, with no invented response thresholds."""
    log_value = -float(target)
    mean=(reference or {}).get('ic50_zscore_reference_mean_log10')
    sd=(reference or {}).get('ic50_zscore_reference_sd_log10')
    reference_available=mean is not None and sd is not None and float(sd)>0
    observed_log=None if observed is None else -float(observed)
    ref_low=float(mean)-2*float(sd) if reference_available else log_value-1.5
    ref_high=float(mean)+2*float(sd) if reference_available else log_value+1.5
    padding=float(sd)*.15 if reference_available else .15
    display_low=min(ref_low,log_value-padding,observed_log-padding if observed_log is not None else ref_low)
    display_high=max(ref_high,log_value+padding,observed_log+padding if observed_log is not None else ref_high)
    config={'value':log_value,'low':display_low,'high':display_high,'concentration':10.0**log_value,
            'observed':None if observed is None else -float(observed),
            'zscore':zscore,'z_convention':'neglog10','reference_available':reference_available,'reference_mean':mean,
            'reference_source':(reference or {}).get('ic50_zscore_reference_source','GDSC fitting measurements'),'reference_low':ref_low,'reference_high':ref_high,
            'outside_reference':log_value<ref_low or log_value>ref_high,
            'dark':st.session_state.get('dark_mode',False),'reduced':st.session_state.get('reduce_motion',False)}
    if paired:
        ref = reference or {}
        config['quartiles'] = {
            'q25': ref.get('reference_q25_log10_ic50'),
            'q75': ref.get('reference_q75_log10_ic50'),
            'band': ref.get('predicted_reference_quartile'),
            'observed_band': ref.get('observed_reference_quartile'),
            'count': ref.get('ic50_zscore_reference_fit_pairs'),
        }
        if drug and reference_available:
            from .ic50 import gdsc_fitting_log_concentrations
            values = gdsc_fitting_log_concentrations(drug, config['reference_source'])
            if len(values) == config['quartiles']['count']:
                # Model-target Z on -log10(IC50): positive = sensitive, negative = resistant
                config['reference_scores'] = (-(np.asarray(values) - mean) / sd).tolist()
                config['reference_values'] = values
    document=(ROOT/'ui/ic50_gauge.html').read_text(encoding='utf-8')
    encoded = json.dumps(config).replace('<', '\\u003c')
    html_view(document.replace('/*CONFIG*/{}',encoded), 'content' if hasattr(st,'iframe') else 850,
              'Interactive IC50 response and same-drug quartile gauges')
    if paired:
        return
    response_reference_distribution(zscore, mean, sd, drug, config['reference_source'])


def response_reference_distribution(zscore, mean, sd, drug, reference_source=None):
    reference_available = mean is not None and sd is not None and float(sd) > 0
    st.caption('The gauge centers on the labeled reference mean and expands symmetrically for extreme scores.'
               if reference_available else 'The gauge shows concentration only. No compatible reference for this drug.')
    if zscore is not None:
        z = float(zscore)
        span = max(3.5, abs(z) + .5)
        from .ic50 import gdsc_fitting_log_concentrations
        values=gdsc_fitting_log_concentrations(drug, reference_source) if drug and reference_available else ()
        dist=go.Figure()
        if values:
            dist.add_histogram(x=-(np.asarray(values)-mean)/sd,marker_color='#18a999',
                               name='Measured reference fitting responses')
        else:
            dist.update_xaxes(range=[-span,span])
        dist.add_vline(x=z,line_color='#dc9170',annotation_text=f'Prediction Z = {z:+.3f}')
        dist.add_vline(x=0,line_dash='dot')
        dist.update_layout(height=210, title='Relative Sensitivity Z-Score (−log₁₀ IC50) · Same-Drug Reference Mean & SD',
                           xaxis_title='Sensitivity Z on −log₁₀(IC50): Resistant (−) ← 0 (Drug Mean) → Sensitive (+)',yaxis_title='Fitting observations' if values else None,
                           template='plotly_dark' if st.session_state.get('dark_mode') else 'plotly_white',
                           paper_bgcolor='rgba(0,0,0,0)',margin=dict(l=30,r=20,t=45,b=40))
        show_chart(dist,key='response_z_position')
        st.caption(f'{len(values)} same-drug fitting measurements. The marker shows the selected estimate.' if values else 'The axis shows the standardized prediction position.')


def attribution_network(groups, key='attribution_network'):
    """Display actual feature-group contributions; edges encode model assembly only."""
    names=list(groups); values=[float(groups[name]) for name in names]
    angles=np.linspace(0,2*np.pi,len(names),endpoint=False)
    x=np.cos(angles); y=np.sin(angles); z=np.asarray(values)
    dark=st.session_state.get('dark_mode',False)
    fig=go.Figure()
    for i in range(len(names)):
        fig.add_trace(go.Scatter3d(x=[x[i],0],y=[y[i],0],z=[z[i],0],mode='lines',
                                  line={'color':'#67c4d4' if dark else '#3c7a8e','width':3.5},hoverinfo='skip',showlegend=False))
    fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['Model Core'],
        marker={'size':13,'color':'#70b7ff' if dark else '#2563ba','symbol':'diamond'},
        hovertemplate='PathDSP 4-Layer FNN Hub<extra></extra>',showlegend=False))
    fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='markers+text',text=names,
        marker={'size':np.clip(11+np.abs(z)*18,11,26),'color':z,'colorscale':'Tealrose','showscale':True,
                'line':{'width':0.8,'color':'#071726' if dark else '#ffffff'},
                'colorbar':{'title':'SHAP'}},customdata=values,
        hovertemplate='%{text}<br>SHAP contribution %{customdata:.5f}<extra></extra>',showlegend=False))
    fig.update_layout(height=430,title='3D Feature Integration · Exact Five-Group SHAP Contributions',
        template='plotly_dark' if dark else 'plotly_white',
        paper_bgcolor='#0c1d2c' if dark else '#ffffff',
        font_color='#edf6fb' if dark else '#0f2a3b',
        scene={'xaxis':{'visible':False},'yaxis':{'visible':False},
        'zaxis':{'title':'Contribution to −log10(IC50)'}},margin=dict(l=0,r=0,t=52,b=0))
    from .oncology_3d import add_3d_orbit_controls
    add_3d_orbit_controls(fig,dark=dark,radius=1.85,elevation=0.65)
    show_chart(fig,key=key)
    st.caption('Edges represent feature groups entering the model, not measured gene interactions. Height and color show real SHAP contributions; these are associations, not causal effects.')


def architecture_explorer():
    stages={
        'Drug chemistry':('256 CHEM bits','SMILES is parsed upstream into a 256-bit Morgan fingerprint. Prediction loads the prepared matrix.'),
        'Drug pathways':('196 DG-Net','Drug-associated genes are scored upstream using NetPEA and an interaction network.'),
        'Cell expression':('187 EXP','Upstream ssGSEA converts cell expression into pathway scores.'),
        'Mutation + CNV':('196 + 196','Upstream NetPEA derives mutation and CNV pathway features.'),
        'Feature integration':('1,031 inputs','Drug and cell features are assembled in saved order; fitted preprocessing is reused.'),
        'Neural network':('1000 → 800 → 500 → 100','ELU activations and 0.1 training dropout. Evaluation mode disables dropout.'),
        'Response':('−log10(IC50)','Candidate target standardization is reversed before displaying the response. Concentration conversion assumes source μM.')}
    selected=st.selectbox('Explore a pipeline stage',list(stages),key='architecture_stage')
    title,description=stages[selected]
    st.info(f'{selected} · {title}. {description}')
    payload={'stages':[{'name':name,'size':value[0]} for name,value in stages.items()],
             'selected':list(stages).index(selected),'dark':st.session_state.get('dark_mode',False),
             'reduced':st.session_state.get('reduce_motion',False)}
    document=(ROOT/'ui'/'architecture.html').read_text(encoding='utf-8')
    html_view(document.replace('/*CONFIG*/{}',json.dumps(payload)),330,'PathDSP architecture and precomputed feature data flow')
    with st.expander('Inspect the architecture in 3D'):
        dark=st.session_state.get('dark_mode',False)
        names=list(stages)
        fig=go.Figure()
        for i,name in enumerate(names):
            count=5 if i<4 else 9 if i==5 else 6
            ys=np.linspace(-1,1,count)
            fig.add_trace(go.Scatter3d(x=[i]*count,y=ys,z=np.sin(ys*np.pi)*.4,
                mode='markers',name=name,marker={'size':10 if name==selected else 6.5,
                'color':('#67f3ca' if dark else '#0b7b73') if name==selected else ('#70b7ff' if dark else '#3c7a96'),
                'line':{'width':0.7,'color':'#071726' if dark else '#ffffff'}},
                hovertemplate=name+'<br>'+stages[name][0]+'<extra></extra>'))
            if i:
                fig.add_trace(go.Scatter3d(x=[i-1,i],y=[0,0],z=[0,0],mode='lines',
                    line={'width':5,'color':'#67f3ca' if dark else '#0b7b73'},showlegend=False,hoverinfo='skip'))
        fig.update_layout(height=420,template='plotly_dark' if dark else 'plotly_white',
            paper_bgcolor='#0c1d2c' if dark else '#ffffff',font_color='#edf6fb' if dark else '#0f2a3b',
            scene={'xaxis':{'title':'Processing stage','tickvals':list(range(len(names))),'ticktext':names},
            'yaxis':{'visible':False},'zaxis':{'visible':False}},margin=dict(l=0,r=0,t=20,b=0))
        from .oncology_3d import add_3d_orbit_controls
        add_3d_orbit_controls(fig,dark=dark,radius=1.9,elevation=0.55)
        show_chart(fig,key='architecture_3d')
        st.caption('Schematic node counts are illustrative. Exact feature and layer dimensions are shown in the stage descriptions.')
