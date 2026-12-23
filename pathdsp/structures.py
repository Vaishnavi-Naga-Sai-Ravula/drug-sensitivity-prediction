"""Optional PubChem conformer lookup, isolated from prediction features."""
from .interactive import show_chart
import json
from urllib.parse import quote
from urllib.request import Request,urlopen
from pathlib import Path
import numpy as np
import streamlit as st
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parents[1]

@st.cache_data(ttl=86400,max_entries=64,show_spinner=False)
def fetch_structure(name):
    if not isinstance(name,str) or not 1<=len(name)<=128:
        raise ValueError('A catalogue drug name is required.')
    path=ROOT/'app_data/structures'/ (quote(name,safe='')+'.json')
    if path.is_file():
        data=json.loads(path.read_text(encoding='utf-8'))
    else:
        url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'+quote(name,safe='')+'/JSON?record_type=3d'
        with urlopen(Request(url,headers={'User-Agent':'PathDSP-Research/1.0'}),timeout=12) as response:
            raw=response.read(2_000_001)
        if len(raw)>2_000_000:raise ValueError('The public structure record exceeds the lookup limit.')
        data=json.loads(raw)
    compounds=data.get('PC_Compounds',[])
    if len(compounds)!=1:raise ValueError('A unique public compound record was not returned.')
    compound=compounds[0];coords=compound['coords'][0];conformer=coords['conformers'][0]
    if 'z' not in conformer:raise ValueError('A three-dimensional conformer is unavailable.')
    return compound


def show_structure(name):
    with st.expander('Explore a public molecular conformer'):
        st.caption('Optional PubChem lookup by drug name. This view does not alter fingerprints, model inputs or predictions. The public conformer is not a measured binding pose; salts and stereoisomers must be checked against the original assay compound.')
        if st.button('Load molecular structure',key='load_structure_'+name):
            try:
                with st.spinner('Loading the public conformer…'):compound=fetch_structure(name)
                st.session_state['public_structure']=(name,compound)
            except (OSError,ValueError,KeyError,IndexError) as exc:
                st.info(f'A public 3D structure could not be loaded: {exc}. Prediction remains available.')
        saved=st.session_state.get('public_structure')
        if not saved or saved[0]!=name:return
        compound=saved[1];coords=compound['coords'][0];xyz=coords['conformers'][0]
        aids=coords['aid'];positions={aid:i for i,aid in enumerate(aids)}
        elements=dict(zip(compound['atoms']['aid'],compound['atoms']['element']))
        symbols={1:'H',6:'C',7:'N',8:'O',9:'F',15:'P',16:'S',17:'Cl',35:'Br',53:'I'}
        dark=st.session_state.get('dark_mode',False)
        colors={1:'#d7dfe3',6:'#6899ad',7:'#54a4ff',8:'#f07b6e',9:'#67f3ca',17:'#63d69c',16:'#f0cd68'} if dark else {1:'#8fa4b0',6:'#2e5c72',7:'#2463ba',8:'#c9493e',9:'#0b8577',17:'#1e825a',16:'#b88918'}
        atom_count=len(aids)
        bond_count=len(compound.get('bonds',{}).get('aid1',[]))
        fig=go.Figure();bonds=compound.get('bonds',{})
        bx=[];by=[];bz=[]
        for a,b in zip(bonds.get('aid1',[]),bonds.get('aid2',[])):
            if a not in positions or b not in positions:continue
            i,j=positions[a],positions[b]
            bx.extend([xyz['x'][i],xyz['x'][j],None]);by.extend([xyz['y'][i],xyz['y'][j],None]);bz.extend([xyz['z'][i],xyz['z'][j],None])
        fig.add_trace(go.Scatter3d(x=bx,y=by,z=bz,mode='lines',line={'color':'#7aa8bc' if dark else '#5d8396','width':5.5},hoverinfo='skip',showlegend=False))
        fig.add_trace(go.Scatter3d(x=xyz['x'],y=xyz['y'],z=xyz['z'],mode='markers',
            marker={'size':[4.5 if elements[a]==1 else 9 for a in aids],
                    'color':[colors.get(elements[a],'#b28cc0') for a in aids],
                    'line':{'width':0.7,'color':'#071726' if dark else '#ffffff'},'opacity':0.96},
            text=[symbols.get(elements[a],str(elements[a]))+' · atom '+str(a) for a in aids],hovertemplate='%{text}<extra></extra>',showlegend=False))
        fig.update_layout(height=450,title=f'{name} · 3D Conformer ({atom_count} atoms · {bond_count} bonds)',
            template='plotly_dark' if dark else 'plotly_white',paper_bgcolor='#0c1d2c' if dark else '#ffffff',
            font_color='#edf6fb' if dark else '#0f2a3b',
            scene={k:{'visible':False} for k in ('xaxis','yaxis','zaxis')},margin=dict(l=0,r=0,t=48,b=0))
        from .oncology_3d import add_3d_orbit_controls
        add_3d_orbit_controls(fig,dark=dark,radius=1.75,elevation=0.6)
        show_chart(fig,key='public_structure_plot')
        cid=compound['id']['id']['cid']
        st.markdown(f'Public source: [PubChem CID {cid}](https://pubchem.ncbi.nlm.nih.gov/compound/{cid}). Name-matched conformer; original assay structure identity remains to be verified.')
