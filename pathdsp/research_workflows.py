"""Executable research extensions, isolated from the established prediction route."""
from pathlib import Path
from functools import lru_cache
from io import BytesIO
import json,hashlib,re,csv
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ENSEMBLE=ROOT/'research/fnn_xgboost_candidate_20261110'

def expression_upload(raw):
    if not raw or len(raw)>20_000_000:raise ValueError('Expression CSV must be nonempty and at most 20 MB.')
    header=next(csv.reader(raw.decode('utf-8-sig').splitlines()),[])[1:]
    if not header or any(not name.strip() for name in header) or len(set(header))!=len(header):
        raise ValueError('Unique nonblank sample names are required.')
    frame=pd.read_csv(BytesIO(raw),index_col=0)
    if not 10<=len(frame)<=60000 or not 1<=len(frame.columns)<=20:
        raise ValueError('Supply 10–60,000 gene rows and 1–20 research sample columns.')
    frame.index=frame.index.astype(str).str.strip()
    if frame.index.duplicated().any() or (frame.index=='').any() or frame.columns.duplicated().any():
        raise ValueError('Unique nonblank gene symbols and sample names are required.')
    values=frame.apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Use finite nonnegative normalized expression values; missing/raw negative values are unsupported.')
    if np.any(np.ptp(values,axis=0)<=0):raise ValueError('Every sample needs variable expression values.')
    return frame.astype(float)

def run_ssgsea(raw,gmt_raw):
    import gseapy as gp
    frame=expression_upload(raw)
    if not gmt_raw or len(gmt_raw)>20_000_000:raise ValueError('Supply a GMT file up to 20 MB.')
    sets={}
    for line in gmt_raw.decode('utf-8-sig').splitlines():
        parts=line.split('\t')
        if len(parts)<3:raise ValueError('Each GMT row requires name, description and gene symbols.')
        if parts[0] in sets:raise ValueError('Duplicate GMT pathway names are not accepted.')
        sets[parts[0]]=list(dict.fromkeys(g.strip() for g in parts[2:] if g.strip()))
    if len(sets)>10000:raise ValueError('Use at most 10,000 gene sets.')
    genes=set(frame.index)
    overlap=pd.DataFrame([{'pathway':name,'genes_in_set':len(values),'matched_expression_genes':len(genes&set(values))} for name,values in sets.items()])
    eligible={name:values for name,values in sets.items() if 5<=len(genes&set(values))<min(501,len(genes))}
    if not eligible:raise ValueError('No pathways have 5–500 overlapping genes and fewer genes than the input universe.')
    result=gp.ssgsea(data=frame,gene_sets=eligible,outdir=None,sample_norm_method='rank',min_size=5,max_size=500,permutation_num=0,threads=2,seed=42,verbose=False)
    table=result.res2d.copy()
    manifest={'operation':'Research ssGSEA; not a drug-response prediction',
        'expression_sha256':hashlib.sha256(raw).hexdigest(),'gmt_sha256':hashlib.sha256(gmt_raw).hexdigest(),
        'genes':len(frame),'samples':len(frame.columns),'eligible_pathways':len(eligible),'gseapy_version':gp.__version__,
        'settings':{'sample_norm_method':'rank','permutation_num':0,'min_size':5,'max_size':500,'seed':42},
        'prediction_compatibility':'Not established. These new scores must not be inserted into the serving FNN without validated training-compatible gene sets, normalization and all required modalities.'}
    return table,overlap,manifest

@lru_cache(maxsize=1)
def ensemble_resource():
    import torch
    from xgboost import XGBRegressor
    from .model import PathDSPFNN
    protocol=json.loads((ENSEMBLE/'protocol.json').read_text())
    protocol['loaded_artifact_sha256']={name:hashlib.sha256((ENSEMBLE/name).read_bytes()).hexdigest() for name in ('research_fnn.pt','research_xgboost.json','research_scaler.npz')}
    model=PathDSPFNN(len(protocol['feature_names']))
    model.load_state_dict(torch.load(ENSEMBLE/'research_fnn.pt',map_location='cpu',weights_only=True));model.eval()
    tree=XGBRegressor();tree.load_model(ENSEMBLE/'research_xgboost.json')
    with np.load(ENSEMBLE/'research_scaler.npz',allow_pickle=False) as z:scaler={k:z[k].copy() for k in ('medians','means','scales')}
    return model,tree,scaler,protocol

def ensemble_pair(drug,cell):
    from .inference import dataset_resource
    from .model import standardize_transform,predict_scaled
    bundle=dataset_resource('GDSC');model,tree,scaler,protocol=ensemble_resource()
    if bundle.feature_names!=protocol['feature_names']:raise ValueError('Ensemble feature schema mismatch.')
    raw=bundle.pair_features(drug,cell)[None,:]
    x=standardize_transform(raw,scaler['medians'],scaler['means'],scaler['scales'])
    fnn=float(predict_scaled(model,x)[0]);xgb=float(tree.predict(x)[0]);weight=float(protocol['fnn_weight_selected_on_tune'])
    membership=pd.read_csv(ENSEMBLE/'membership.csv',usecols=['cell','role']).drop_duplicates()
    roles=membership.loc[membership.cell.eq(cell),'role'].unique()
    return pd.DataFrame([{'drug':drug,'cell':cell,'model':name,'predicted_neglog10_ic50':value,'predicted_ic50_uM_assumed':10.**(-value),
        'observed_neglog10_ic50':bundle.observed_response(drug,cell),
        'research_cell_role':roles[0] if len(roles)==1 else 'unrecorded',
        'scope':'Separate research candidate; not a serving-model replacement or clinical recommendation',
        'artifact_sha256':json.dumps(protocol['loaded_artifact_sha256'],sort_keys=True)}
        for name,value in [('Research FNN',fnn),('Research XGBoost',xgb),('Tuning-selected blend',weight*fnn+(1-weight)*xgb)]])

def parse_sanger(record,sidm):
    data=record.get('data',{})
    if not isinstance(data,dict) or data.get('id')!=sidm:raise ValueError('Sanger returned a different or ambiguous model ID.')
    fields={'model_id':sidm}
    attrs=data.get('attributes',{})
    for key in ('name','tissue','cancer_type','cancer_type_detail'):
        if isinstance(attrs.get(key),(str,int,float)):fields[key]=attrs[key]
    for item in record.get('included',[]):
        if item.get('type') in ('tissue','tissues','cancer_type','cancer_types'):
            relations=data.get('relationships',{})
            linked=any(isinstance(v.get('data'),dict) and v['data'].get('id')==item.get('id') and v['data'].get('type')==item.get('type') for v in relations.values() if isinstance(v,dict))
            if linked:fields[item['type']]=item.get('attributes',{}).get('name','Unavailable')
    return fields

def sanger_lookup(sidm):
    from urllib.request import Request,urlopen
    if not re.fullmatch(r'SIDM\d{5}',sidm):raise ValueError('An exact SIDM identifier is required.')
    url='https://api.cellmodelpassports.sanger.ac.uk/models/'+sidm+'?include=tissue,cancer_type'
    with urlopen(Request(url,headers={'Accept':'application/vnd.api+json','User-Agent':'PathDSP-Research/1.0'}),timeout=10) as response:
        raw=response.read(1_000_001)
    if len(raw)>1_000_000:raise ValueError('Metadata response exceeded size limit.')
    return parse_sanger(json.loads(raw),sidm),{'endpoint':url,'sha256':hashlib.sha256(raw).hexdigest()}

def render_workflows():
    import streamlit as st
    from .inference import dataset_resource
    from .cell_context import cell_annotation
    from .workspace_report import record_output
    st.markdown('### 🛠️ Research tools · Five-Paper Extensions & Workflows')
    with st.expander('📚 Five-Paper Synthesis & Limitations Solved (PathDSP · DeepCCDS · PASO · Precily · Wang et al.)', expanded=True):
        from .literature import literature_coverage
        coverage=literature_coverage()
        st.dataframe(coverage,hide_index=True,width='stretch')
        st.download_button('Download 5-paper coverage & limitations matrix',coverage.to_csv(index=False),'five_paper_method_coverage.csv','text/csv')
    expression,gene_sets,ensemble,metadata,comparison=st.tabs(['🧬 Raw expression → ssGSEA (Precily)','🧩 Mutation/CNV & PASO G-test','🧪 FNN + XGBoost inference','🗂️ Live tissue lookup','📊 4-Method Pathway Scoring (Wang + PASO)'])
    with comparison:
        from .paper_extensions import compare_pathway_scores, pathway_mutation_gtest
        st.caption('Unified executable benchmark combining Wang et al. (2019) DiffRank, Pathway Z-score, and PLAGE (SVD PC1) with PASO (2025) Mann–Whitney U, rank-biserial effect size, and BH-FDR.')
        expression_file=st.file_uploader('Expression for pathway comparison',type=['csv'],key='comparison_expression')
        pathways_file=st.file_uploader('Pathways for comparison',type=['gmt'],key='comparison_gmt')
        token=hashlib.sha256((expression_file.getvalue() if expression_file else b'')+b'\0'+(pathways_file.getvalue() if pathways_file else b'')).hexdigest()
        if st.button('Compare pathway scoring methods',disabled=expression_file is None or pathways_file is None):
            st.session_state.pop('pathway_method_result',None)
            try:
                result=compare_pathway_scores(expression_file.getvalue(),pathways_file.getvalue())
                st.session_state['pathway_method_result']=(token,result)
            except (ValueError,UnicodeError) as exc:
                st.error(str(exc))
        saved=st.session_state.get('pathway_method_result')
        if saved and saved[0]==token:
            result=saved[1]
            st.dataframe(result,hide_index=True,width='stretch')
            st.caption('FDR is adjusted across eligible pathways separately for each sample. These gene-set statistics require a response model trained and evaluated with the resulting feature schema before IC50 inference.')
            st.download_button('Download pathway method comparison',result.to_csv(index=False),'pathway_method_comparison.csv','text/csv')
            record_output(st.session_state,'pathway_comparison',{'pathway_method_comparison':result},{'input_sha256':token,'methods':'DiffRank; Mann–Whitney U; rank-biserial effect; BH FDR'})
    with gene_sets:
        from .gene_set_workflow import render_gene_set_workflow
        render_gene_set_workflow()
        st.markdown('---')
        st.markdown('#### 🧪 PASO Log-Likelihood G-Test (Wu et al., 2025) · Mutation/CNV Pathway Enrichment')
        st.caption('Enter altered genes (e.g., TP53, KRAS, EGFR, BRAF, PIK3CA) to compute exact 2×2 log-likelihood G-statistics, p-values, and BH-FDR across core oncology pathways.')
        raw_genes = st.text_input('Altered / mutated genes (comma-separated)', value='TP53, EGFR, KRAS, PIK3CA, ERBB2', key='paso_gtest_genes')
        if st.button('Run PASO G-Test Enrichment', key='run_paso_gtest_btn'):
            from .paper_extensions import pathway_mutation_gtest
            demo_pathways = {
                'PID_ERBB_NETWORK_PATHWAY': {'EGFR', 'ERBB2', 'ERBB3', 'ERBB4', 'GRB2', 'SHC1', 'PIK3CA', 'AKT1', 'MAPK1', 'SRC'},
                'PID_P53_DOWNSTREAM_PATHWAY': {'TP53', 'MDM2', 'CDKN1A', 'BAX', 'BBC3', 'GADD45A', 'ATM', 'CHEK2', 'RB1'},
                'PID_RAS_RAF_MEK_ERK_PATHWAY': {'KRAS', 'NRAS', 'HRAS', 'BRAF', 'RAF1', 'MAP2K1', 'MAP2K2', 'MAPK1', 'MAPK3'},
                'PID_PI3K_AKT_MTOR_PATHWAY': {'PIK3CA', 'PIK3R1', 'PTEN', 'AKT1', 'AKT2', 'MTOR', 'TSC1', 'TSC2', 'RPTOR'},
                'PID_DNA_REPAIR_HR_PATHWAY': {'BRCA1', 'BRCA2', 'PALB2', 'RAD51', 'ATM', 'ATR', 'CHEK1', 'PARP1'},
            }
            try:
                gt_df = pathway_mutation_gtest([g.strip() for g in raw_genes.split(',') if g.strip()], demo_pathways)
                st.dataframe(gt_df, hide_index=True, width='stretch')
                st.download_button('Download PASO G-test results (CSV)', gt_df.to_csv(index=False), 'paso_mutation_gtest.csv', 'text/csv', key='dl_paso_gtest')
            except ValueError as exc:
                st.error(str(exc))
    with expression:
        st.caption('Upload de-identified research expression: first column gene symbols, remaining columns normalized nonnegative sample expression. This executes ssGSEA. It does not infer drug IC50 from an incomplete or unvalidated omics profile.')
        example=pd.DataFrame({'gene':['DEMO_GENE_'+str(i) for i in range(30)],'synthetic_A':np.arange(1,31),'synthetic_B':np.arange(30,0,-1)})
        example_gmt='\n'.join('SYNTHETIC_SET_'+str(n)+'\tdemonstration only\t'+'\t'.join('DEMO_GENE_'+str(i) for i in range(n,n+10)) for n in (0,15))
        st.download_button('Download synthetic expression template',example.to_csv(index=False),'synthetic_expression.csv','text/csv')
        st.download_button('Download matching synthetic GMT template',example_gmt,'synthetic_pathways.gmt','text/plain')
        raw=st.file_uploader('Research expression matrix (CSV)',type=['csv'],key='raw_expression_research')
        gmt=st.file_uploader('Matching research gene sets (GMT)',type=['gmt'],key='raw_gene_sets')
        input_key=hashlib.sha256((raw.getvalue() if raw else b'')+b'\0'+(gmt.getvalue() if gmt else b'')).hexdigest()
        if st.button('Calculate pathway scores',disabled=raw is None or gmt is None):
            st.session_state.pop('raw_ssgsea_result',None)
            try:
                with st.spinner('Running sample pathway enrichment…'):table,overlap,manifest=run_ssgsea(raw.getvalue(),gmt.getvalue())
                st.session_state['raw_ssgsea_result']=(table,overlap,manifest,input_key)
            except (ValueError,OSError,ImportError) as exc:st.error(str(exc))
        saved=st.session_state.get('raw_ssgsea_result')
        if saved and len(saved)==4 and saved[3]==input_key:
            table,overlap,manifest,_=saved
            st.dataframe(table,hide_index=True,width='stretch')
            st.download_button('Download calculated pathway scores',table.to_csv(index=False),'research_ssgsea.csv','text/csv')
            st.download_button('Download preprocessing provenance',json.dumps(manifest,indent=2),'ssgsea_provenance.json','application/json')
            st.caption(manifest['prediction_compatibility'])
            record_output(st.session_state,'raw_omics',{'ssgsea_scores':table,'pathway_overlap':overlap},manifest)
    with ensemble:
        bundle=dataset_resource('GDSC')
        drug=st.selectbox('Drug for ensemble experiment',bundle.drug_ids,key='ensemble_drug')
        cell=st.selectbox('Cell for ensemble experiment',bundle.cell_ids,key='ensemble_cell')
        st.caption('Runs the saved separately trained FNN, XGBoost and tuning-selected blend on GDSC features. Main Predict outputs remain unchanged. Training/test scope appears in each result.')
        if st.button('Run research ensemble'):
            st.session_state.pop('live_ensemble_result',None)
            try:st.session_state['live_ensemble_result']=ensemble_pair(drug,cell)
            except (ValueError,OSError,ImportError) as exc:st.error(str(exc))
        table=st.session_state.get('live_ensemble_result')
        if table is not None and str(table.iloc[0]['drug'])==drug and str(table.iloc[0]['cell'])==cell:
            st.dataframe(table,hide_index=True,width='stretch')
            st.download_button('Download ensemble predictions',table.to_csv(index=False),'research_ensemble.csv','text/csv')
            record_output(st.session_state,'ensemble',{'ensemble_predictions':table},{'drug':str(table.iloc[0]['drug']),'cell':str(table.iloc[0]['cell']),'scope':'research'})
    with metadata:
        sidm=st.text_input('Exact Sanger cell-model ID',value='SIDM00105',max_chars=9)
        st.dataframe(pd.DataFrame([cell_annotation(sidm)]),hide_index=True,width='stretch')
        st.caption('Local annotations stay available. Refresh contacts Sanger only on click; a network failure cannot change predictions or overwrite packaged metadata.')
        if st.button('Fetch Sanger tissue metadata'):
            st.session_state.pop('sanger_metadata_result',None)
            try:
                fields,provenance=sanger_lookup(sidm)
                st.session_state['sanger_metadata_result']=(fields,provenance)
            except (ValueError,OSError,KeyError) as exc:st.info('Live metadata unavailable; local annotation retained. '+str(exc))
        if 'sanger_metadata_result' in st.session_state and st.session_state['sanger_metadata_result'][0].get('model_id')==sidm:
            fields,provenance=st.session_state['sanger_metadata_result']
            st.dataframe(pd.DataFrame([fields]),hide_index=True,width='stretch')
            record_output(st.session_state,'sanger_metadata',{'metadata':pd.DataFrame([fields])},provenance)
            st.download_button('Download Sanger metadata and provenance',json.dumps({'metadata':fields,**provenance},indent=2),'sanger_metadata.json','application/json')
