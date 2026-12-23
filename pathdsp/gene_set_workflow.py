"""Executable gene-set enrichment for research; not a replacement for trained NetPEA inputs."""
from .interactive import show_chart
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

def overrepresentation(genes_text,background_text,gmt_raw):
    def symbols(text):
        values={line.strip() for line in text.splitlines() if line.strip()}
        if not values or len(values)>60000:raise ValueError('Supply 1–60,000 unique gene symbols, one per line.')
        return values
    genes=symbols(genes_text);background=symbols(background_text)
    if not genes<=background:raise ValueError('Every selected gene must be in the assay-tested background. Do not substitute the entire genome without assay justification.')
    if len(genes)>=len(background):raise ValueError('The selected set must be smaller than the tested background.')
    if not gmt_raw or len(gmt_raw)>20_000_000:raise ValueError('Supply a GMT file of at most 20 MB.')
    records=[];seen=set()
    for line in gmt_raw.decode('utf-8-sig').splitlines():
        parts=line.split('\t')
        if len(parts)<3 or not parts[0].strip() or parts[0] in seen:raise ValueError('GMT requires unique pathway names, a description and gene symbols.')
        seen.add(parts[0])
        if len(seen)>10000:raise ValueError('At most 10,000 gene sets are supported.')
        members={s.strip() for s in parts[2:] if s.strip()}&background
        if not members:continue
        overlap=genes&members
        records.append({'pathway':parts[0],'selected_gene_count':len(genes),'tested_background_count':len(background),
            'pathway_genes_in_background':len(members),'overlapping_genes':len(overlap),
            'overlap_symbols':'; '.join(sorted(overlap)),
            'p_value':float(hypergeom.sf(len(overlap)-1,len(background),len(members),len(genes)))})
    if not records:raise ValueError('No pathway genes overlap the assay background.')
    table=pd.DataFrame(records).sort_values(['p_value','pathway']).reset_index(drop=True)
    ranks=np.arange(1,len(table)+1)
    table['BH_adjusted_p']=np.minimum(1,np.minimum.accumulate((table.p_value.to_numpy()*len(table)/ranks)[::-1])[::-1])
    provenance={'method':'One-sided hypergeometric overrepresentation with Benjamini–Hochberg adjustment',
        'selected_genes':len(genes),'tested_background_genes':len(background),'tested_pathways':len(table),
        'selected_sha256':hashlib.sha256('\n'.join(sorted(genes)).encode()).hexdigest(),
        'background_sha256':hashlib.sha256('\n'.join(sorted(background)).encode()).hexdigest(),
        'gmt_sha256':hashlib.sha256(gmt_raw).hexdigest(),
        'limitation':'Research association only. Mutation/gain/loss sets must be analyzed separately with justified selection rules. This is ORA, not RWR/NetPEA or a drug-response prediction. Do not insert these values into the serving FNN.'}
    return table,provenance

def render_gene_set_workflow():
    import streamlit as st
    import json
    import plotly.graph_objects as go
    from .workspace_report import record_output
    st.caption('Analyze selected mutation, CNV gain or CNV loss genes separately. Supply the genes your assay could test as the background. This executes pathway overrepresentation; it does not calculate IC50 or reproduce NetPEA.')
    genes=st.text_area('Selected research gene symbols · one per line',key='ora_genes')
    background=st.text_area('Assay-tested background genes · one per line',key='ora_background')
    gmt=st.file_uploader('Pathways for gene-set analysis (GMT)',type=['gmt'],key='ora_gmt')
    raw=gmt.getvalue() if gmt else b''
    key=hashlib.sha256((genes+'\0'+background).encode()+raw).hexdigest()
    if st.button('Run gene-set pathway analysis',disabled=not genes or not background or not raw):
        st.session_state.pop('ora_result',None)
        try:
            table,provenance=overrepresentation(genes,background,raw)
            st.session_state['ora_result']=(key,table,provenance)
        except (ValueError,UnicodeError) as exc:st.error(str(exc))
    result=st.session_state.get('ora_result')
    if not result or result[0]!=key:return
    _,table,provenance=result
    st.dataframe(table,hide_index=True,width='stretch')
    top=table.head(15).iloc[::-1]
    fig=go.Figure(go.Bar(x=-np.log10(np.maximum(top.BH_adjusted_p.to_numpy(),np.finfo(float).tiny)),y=top.pathway,orientation='h',marker_color='#20ac9d'))
    fig.update_layout(template='plotly_dark' if st.session_state.get('dark_mode') else 'plotly_white',title='Pathway overlap · not drug efficacy',xaxis_title='−log10(BH-adjusted p)',height=450,margin_l=180)
    show_chart(fig,key='ora_chart')
    st.download_button('Download gene-set pathway results',table.to_csv(index=False),'gene_set_pathways.csv','text/csv')
    st.download_button('Download gene-set provenance',json.dumps(provenance,indent=2),'gene_set_provenance.json','application/json')
    st.caption(provenance['limitation'])
    record_output(st.session_state,'gene_set_pathways',{'gene_set_pathways':table},provenance)
