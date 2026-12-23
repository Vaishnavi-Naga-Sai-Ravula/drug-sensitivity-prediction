"""Compact tables-and-charts evaluation with full-workspace report exports."""
from .interactive import show_chart
from pathlib import Path
import hashlib
import json
import pandas as pd
import streamlit as st
from .evaluation import build_evaluation, render_report, evidence_zip, readable_selected_pair, readable_rankings, add_holdout_view
from .interactive import evaluation_charts, show_gallery
from .workspace_report import attach_workspace_outputs
from .inference import candidate_evaluation_report, candidate_heldout_predictions

ROOT=Path(__file__).resolve().parents[1]

@st.cache_data(max_entries=4,ttl=900,show_spinner=False)
def evaluation_payload(dataset,drug,cell,fingerprint,_bundle,_model,_metadata):
    return build_evaluation(_bundle,_model,_metadata,drug,cell)


def render_evaluation(get_dataset,get_model):
    st.title('📊 Evaluation')
    st.caption('Regression metrics include MAE, MSE, RMSE, R², Pearson correlation (PCC) and Spearman rank correlation.')
    st.caption('To see exactly what is z-scored and how MAE, RMSE, R² and fold error are calculated, open the Scores & validation tab.')
    from .screening_ui import render_benchmark_showcase
    render_benchmark_showcase(expanded=True, key_suffix='eval_top')
    prior=st.session_state.get('prediction_result',{}).get('key')
    if prior and len(prior)==3 and prior!=st.session_state.get('_evaluation_prior_pair'):
        st.session_state['evaluation_drug'],st.session_state['evaluation_cell']=prior[1:]
        st.session_state['_evaluation_prior_pair']=prior
    source='GDSC'
    st.caption('This view keeps the original GDSC evaluation and GDSC-only external CCLE score, and separately reports the source-calibrated GDSC+CCLE candidate on held-out cell lines. The candidate score is not a GDSC-only transfer score.')
    with st.expander('🗂️ Which dataset is training, testing or inference?'):
        st.markdown('''
- **GDSC serving model:** fitted on GDSC fitting pairs; validation selected its checkpoint. GDSC holdout results are separate, with historical reuse disclosed.
- **GDSC-only → CCLE external test:** the original GDSC checkpoint predicts measured CCLE pairs without fitting to CCLE responses. This is the paper-style transfer question.
- **Joint CCLE route:** another PathDSP-family checkpoint trained on GDSC plus training-cell CCLE responses. Its CCLE test is within-source, not an independent external CCLE test. Cross-source identity overlap limits remain.
- **Mixed-source pair:** available drug features and cell features can be combined for exploratory inference. An unmeasured combination has no observed error or evaluation metric; feature availability is not proof of accuracy.

The supplied CCLE bundle contains a measured response matrix as well as drug and cell features: 24 response-table drugs × 478 cell IDs; 23 drugs and 10,602 measured pairs have all required features. Missing matrix entries remain unmeasured.
''')
    try:
        bundle=get_dataset(source);model,metadata=get_model(tuple(bundle.feature_names))
    except (ValueError,RuntimeError,OSError) as exc:
        st.error(f'Evaluation model or data unavailable: {exc}');return
    from .interface import searchable_catalogue_options, resolve_catalogue_pair
    catalogues={'GDSC':bundle,'CCLE':get_dataset('CCLE')}
    drugs=searchable_catalogue_options(catalogues,'','drug');cells=searchable_catalogue_options(catalogues,'','cell')
    for key,options in [('evaluation_drug',drugs),('evaluation_cell',cells)]:
        if st.session_state.get(key) not in options:st.session_state[key]=options[0]
    left,right=st.columns(2)
    drug=left.selectbox('Reference drug · type to search',drugs,key='evaluation_drug')
    cell=right.selectbox('Cell line · type to search',cells,key='evaluation_cell')
    source,bundle=resolve_catalogue_pair(catalogues,drug,cell)
    from .cell_context import show_cell_context
    show_cell_context(cell)
    annotation_path=ROOT/'app_data/cell_annotations.csv'
    fingerprint=hashlib.sha256((ROOT/'artifacts/manifest.json').read_bytes()+(ROOT/'artifacts/ccle_adapted/manifest.json').read_bytes()
        +(annotation_path.read_bytes() if annotation_path.is_file() else b'annotations_unavailable')+(ROOT/'pathdsp/glossary.py').read_bytes()
        +(ROOT/'pathdsp/biology.py').read_bytes()
        +(ROOT/'pathdsp/project_scope.py').read_bytes()
        +((ROOT/'research/fnn_xgboost_candidate_20261110/protocol.json').read_bytes() if (ROOT/'research/fnn_xgboost_candidate_20261110/protocol.json').is_file() else b'ensemble_unavailable')
        +(ROOT/'pathdsp/ic50.py').read_bytes()+(ROOT/'pathdsp/uncertainty.py').read_bytes()
        +((ROOT/'app_data/biology/provenance.json').read_bytes() if (ROOT/'app_data/biology/provenance.json').is_file() else b'biology_unavailable')
        +((ROOT/'outputs/drug_effect_audit/protocol.json').read_bytes() if (ROOT/'outputs/drug_effect_audit/protocol.json').is_file() else b'drug_effect_audit_unavailable')).hexdigest()
    try:
        with st.spinner('Preparing tables and interactive visualizations…'):
            payload=evaluation_payload(source,drug,cell,fingerprint,bundle,model,metadata)
    except (ValueError,RuntimeError,OSError) as exc:
        st.error(f'Evaluation could not complete: {exc}');return
    tables=payload['tables']
    st.markdown('#### Primary evaluation · original GDSC model')
    st.dataframe(tables['evaluation_metric_summary'],hide_index=True,width='stretch')
    st.caption('The first row is GDSC pair-holdout performance; the second is the original GDSC-only model’s external CCLE transfer. The joint-model results below answer a different question.')
    from .project_brief import evaluation_scope_table
    with st.expander('📋 Compare evaluation designs'):
        st.dataframe(evaluation_scope_table(),hide_index=True,width='stretch')
    view='All drugs'
    if 'saved_holdout_predictions' in tables:
        view=st.selectbox('Held-out chart drug filter',['All drugs']+sorted(tables['saved_holdout_predictions']['drug'].unique(),key=str.casefold))
    payload['context']['interactive_holdout_filter']=view
    payload['context']['evaluation_visible_charts']=['interactive_holdout_view','gdsc_agreement_density','ccle_agreement_density']
    selected,rankings,explanations,validation,scale,comparison_tab=st.tabs(
        ['Selected pair','Drug comparisons','SHAP & pathways','Scores & validation','IC50 scale','Comparison analysis'])
    with selected:
        st.dataframe(tables['evaluation_selected_pair'],hide_index=True,width='stretch')
        st.dataframe(tables['prediction_evidence'],hide_index=True,width='stretch')
    with rankings:
        query=st.text_input('Filter ranked drug names',key='ranking_filter')
        ranking=tables['evaluation_drug_comparisons']
        if query: ranking=ranking[ranking['Drug'].str.contains(query,case=False,regex=False)]
        st.caption('Click a column header to sort. Lower predicted IC50 is an exploratory assay ranking; comparisons do not adjust for assay differences, toxicity or achievable exposure.')
        st.dataframe(ranking,hide_index=True,width='stretch')
    with explanations:
        from .milestone import METHOD_NOTES, describe_features
        st.caption(METHOD_NOTES['Interpreting pathway SHAP'])
        top_count=st.selectbox('Local contributions to display', [10, 20], index=1)
        st.dataframe(tables['local_group_shap'],hide_index=True,width='stretch')
        st.dataframe(describe_features(tables['local_feature_shap']).head(top_count),hide_index=True,width='stretch')
        with st.expander('Top pathway contributions'):
            st.dataframe(describe_features(tables['local_pathway_shap']).head(top_count),hide_index=True,width='stretch')
    with comparison_tab:
        render_comparison_analysis(tables)
    with validation:
        diagnostic=ROOT/'outputs/transformation/cross_source_validation.json'
        if diagnostic.is_file():
            cross=json.loads(diagnostic.read_text(encoding='utf-8'))
            st.markdown('#### Cross-source diagnostic · shared drugs only')
            st.dataframe(pd.DataFrame([cross['metrics']]),hide_index=True,width='stretch')
            st.caption(cross['scope']+' '+ ' '.join(cross['limitations']))
        st.markdown('#### IC50 response scale and model scores')
        st.info('The model target and prediction scores stay on the supplied −log10(IC50) scale. A separate, display-only IC50 z-score expresses each result relative to its labeled same-drug fitting reference; it does not change predictions, observed values, or evaluation metrics.')
        st.latex(r'y=-\log_{10}(IC_{50}[\mu M]),\qquad IC_{50}[\mu M]=10^{-y}')
        st.latex(r'z_{ij}=\frac{x_{ij}-\mu_{j,\mathrm{fit}}}{\sigma_{j,\mathrm{fit}}}')
        st.markdown('''
- **IC50 z-score:** `z = (log10(IC50) − same-drug GDSC-fit mean) / same-drug GDSC-fit SD`. It is unbounded: 0 is the reference mean and ±1 is one SD below or above it. We use log10(IC50), rather than raw μM, because concentration differences are multiplicative. Below 0 is the lower-IC50 sensitivity direction; above 0 is the higher-IC50 resistance direction. This is descriptive, not a validated clinical cutoff.
- **Other z-scores remain distinct:** NetPEA z-scores describe pathway enrichment against randomized gene sets; model-input z-scores scale features using fitting rows. The model target itself remains the supplied `−log10(IC50)`.
- **MAE and RMSE:** prediction errors on the transformed response scale; lower is better. Current GDSC MAE 0.310 is about a **2.04× geometric-mean fold error** (`10^0.310`) across held-out pairs.
- **R²:** compares squared error with a mean-response baseline (1 is perfect, 0 equals the mean baseline, below 0 is worse than it).
- **Correlation:** Pearson/Spearman show linear/rank association, not absolute accuracy. For each pair, `10 ** abs(predicted − observed)` gives its concentration fold error (`1×` is exact).

These are cell-line research scores, not patient-response, treatment or dosing scores.
''')
        st.dataframe(tables['evaluation_score_explanation'],hide_index=True,width='stretch')
        st.caption('For this saved run, 27,166 GDSC pairs were used for fitting, 3,019 for checkpoint selection, and 7,547 for the reported holdout. Current metrics also include a separate 10,602-pair CCLE evaluation. The historical GDSC holdout was reused during model comparisons, so it is not independent final certification. ROC/AUC and confusion-matrix views use the GDSC training median only as an exploratory split.')
        st.markdown('#### CCLE source-calibrated candidate · held-out cell lines')
        try:
            candidate_report = candidate_evaluation_report()
            ccle_report = candidate_report['per_source_test_metrics']['CCLE']
            ccle_split = candidate_report['split']['CCLE']['test']
            comparison = pd.DataFrame([
                {'Model': 'Existing GDSC-trained model', **ccle_report['current_gdsc_trained_model_raw_scale']},
                {'Model': 'Joint GDSC+CCLE candidate', **ccle_report['joint_candidate_raw_scale']},
            ])[['Model', 'n', 'mae', 'rmse', 'r2', 'pearson_r', 'spearman_r']]
            st.dataframe(comparison, hide_index=True, width='stretch')
            st.caption(
                f"Candidate evaluation used {ccle_split['pairs']:,} measured CCLE pairs across "
                f"{ccle_split['cell_lines']:,} cell lines held out from both fitting and checkpoint selection. "
                "Training used GDSC and responses from other CCLE cell lines. These scores are on supplied −log10(IC50), "
                "and do not guarantee close values for every individual pair. The original external CCLE table above remains the GDSC-only transfer result."
            )
            st.caption(
                "Candidate training standardizes each response using that source-and-drug's training mean and SD, "
                "then reverses the transform before showing predictions. EXP, MUT-Net and CNV-Net inputs get "
                "source-specific training median/IQR scaling; the aligned feature set contains 1,031 shared columns. "
                "KNN imputation is available when training features are missing; the supplied matrices currently have no missing entries. "
                "The display-only IC50 z-score uses GDSC fitting rows where available, with a separately labeled CCLE training-cell reference for CCLE-only drugs."
            )
            ccle_pairs = candidate_heldout_predictions()
            figure_path = ROOT / 'artifacts' / 'ccle_adapted' / 'ccle_heldout_actual_vs_predicted.png'
            if figure_path.is_file():
                st.image(str(figure_path), caption='CCLE held-out cell lines · original GDSC model versus joint candidate', width='stretch')
            visible_columns = [
                'drug', 'cell', 'actual_neglog10_ic50', 'candidate_predicted_neglog10_ic50',
                'actual_ic50_uM_assuming_source_unit', 'candidate_predicted_ic50_uM_assuming_source_unit',
                'absolute_log_error', 'concentration_fold_error',
                'predicted_ic50_zscore_gdsc_fit_reference', 'observed_ic50_zscore_gdsc_fit_reference',
            ]
            st.caption(f'Full candidate actual-versus-predicted table: {len(ccle_pairs):,} held-out CCLE drug–cell pairs. Showing up to the first 100 here.')
            st.dataframe(ccle_pairs[visible_columns].head(100), hide_index=True, width='stretch')
            st.download_button(
                'Download all CCLE held-out predictions (CSV)', ccle_pairs.to_csv(index=False),
                'ccle_candidate_heldout_predictions.csv', 'text/csv'
            )
            payload['tables']['ccle_candidate_heldout_metrics'] = comparison
            payload['tables']['ccle_candidate_heldout_predictions'] = ccle_pairs
            inventory = payload['tables']['evaluation_table_inventory']
            extra_inventory = pd.DataFrame([
                {'Table': name, 'Rows': len(payload['tables'][name]), 'Columns': len(payload['tables'][name].columns), 'Export': 'Complete embedded CSV and ZIP CSV'}
                for name in ('ccle_candidate_heldout_metrics', 'ccle_candidate_heldout_predictions')
            ])
            inventory = inventory[~inventory['Table'].isin(extra_inventory['Table'])]
            payload['tables']['evaluation_table_inventory'] = pd.concat([inventory, extra_inventory], ignore_index=True)
            if figure_path.is_file():
                payload['figures']['ccle_candidate_heldout_actual_vs_predicted'] = {
                    'title': 'CCLE held-out cell lines · original GDSC model versus joint candidate',
                    'png': figure_path.read_bytes(),
                }
            st.download_button(
                'Download CCLE candidate evaluation (CSV)', comparison.to_csv(index=False),
                'ccle_candidate_heldout_metrics.csv', 'text/csv'
            )
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            st.warning(f'CCLE candidate evaluation is unavailable: {exc}')
        for name in sorted(name for name in tables if name.startswith('research_')):
            st.dataframe(tables[name], hide_index=True, width='stretch')
        st.dataframe(tables['evaluation_metric_summary'],hide_index=True,width='stretch')
        saved=st.selectbox('Validation table',sorted(name for name in tables if name.startswith('saved_')))
        st.dataframe(tables[saved],hide_index=True,width='stretch')
    with scale:
        st.dataframe(tables['ic50_scale_reference'],hide_index=True,width='stretch')
        st.dataframe(tables['ic50_same_drug_context'].astype(str),hide_index=True,width='stretch')
        st.dataframe(tables['clinical_dose_duration_cost_availability'],hide_index=True,width='stretch')
    st.dataframe(tables['evaluation_interpretation_notes'],hide_index=True,width='stretch')
    show_gallery(evaluation_charts(payload,dark=st.session_state.get('dark_mode',False)),dark=st.session_state.get('dark_mode',False))
    with st.expander('🧊 Explore saved prediction errors in 3D'):
        st.caption('Drag to rotate and scroll to zoom. Height and color both show absolute log error; they are not another biological measurement. At most 1,500 reproducibly sampled GDSC saved-test rows are drawn. Full rows remain downloadable. Historical holdout reuse limits apply.')
        if st.button('Render 3D error landscape'):
            st.session_state['show_error_landscape']=True
        if st.session_state.get('show_error_landscape'):
            from .error_landscape import error_landscape
            show_chart(error_landscape(payload['tables']['saved_holdout_predictions'],st.session_state.get('dark_mode',False)),key='saved_error_landscape')
    csv_table=st.selectbox('Download complete table',sorted(tables))
    st.download_button('Download selected table (CSV)',tables[csv_table].to_csv(index=False),csv_table+'.csv','text/csv')
    snapshots=st.session_state.get('workspace_outputs',{})
    calculator=None
    if 'ic50_reference' in st.session_state and 'ic50_comparison' in st.session_state:
        calculator=(st.session_state['ic50_reference'],st.session_state['ic50_comparison'])
    snapshot_token=hashlib.sha256(json.dumps([sorted(snapshots),calculator],default=str).encode()).hexdigest()
    key=(source,drug,cell,fingerprint,view,snapshot_token)
    if st.button('Prepare complete report and evidence bundle',type='primary'):
        with st.spinner('Embedding interactive charts and all generated workspace results…'):
            add_holdout_view(payload,view)
            attach_workspace_outputs(payload,snapshots,calculator)
            report=render_report(payload)
            from .pdf_report import evaluation_pdf
            pdf=evaluation_pdf(payload)
            st.session_state['evaluation_export']={'key':key,'report':report,'pdf':pdf,'zip':evidence_zip(payload,report,pdf)}
    exported=st.session_state.get('evaluation_export',{})
    if exported.get('key')==key:
        left,middle,right=st.columns(3)
        left.download_button('Download evaluation report (HTML)',exported['report'],'pathdsp_evaluation_report.html','text/html')
        if 'pdf' in exported:
            middle.download_button('Download evaluation report (PDF)',exported['pdf'],'pathdsp_evaluation_report.pdf','application/pdf')
        right.download_button('Download complete evidence (ZIP)',exported['zip'],'pathdsp_evaluation_evidence.zip','application/zip')


def render_comparison_analysis(tables):
    from .milestone import METHOD_NOTES
    from .screening_ui import render_benchmark_showcase
    import plotly.express as px

    st.subheader('PathDSP, Monte Carlo dropout and dataset transfer')
    render_benchmark_showcase(expanded=True, key_suffix='eval')
    cv_upload = tables.get('research_matched_cv_upload')
    if cv_upload is not None:
        with st.expander('Completed matched tenfold CV results'):
            st.caption('Verified uploaded one-repetition CV. Mean outer-fold metrics; pooled metrics are '
                       'separate in the evidence archive. The enhancement improved the matched baseline '
                       'but missed published numerical targets. Feature-version and historical-data limitations remain.')
            st.dataframe(cv_upload, hide_index=True, width='stretch')
    tabular_upload = tables.get('research_tabular_hybrid_upload')
    if tabular_upload is not None:
        with st.expander('Completed tabular-hybrid results'):
            st.caption('Verified uploaded retrospective known-pair experiment. The blend gave a small '
                       'improvement over the neural estimate but did not meet the published numerical targets. '
                       'No unseen-entity or independent-validation claim; serving checkpoint unchanged.')
            st.dataframe(tabular_upload, hide_index=True, width='stretch')
    validated_upload = tables.get('research_validated_search_upload')
    if validated_upload is not None:
        with st.expander('Completed controlled-search results'):
            st.caption('Uploaded nine-fit search: matched baseline and selected drug-centered blend. '
                       'Metrics were recomputed from predictions. The blend improved the matched baseline '
                       'but did not reach the published numerical targets. Historical dataset reuse limits apply; '
                       'the serving checkpoint is unchanged.')
            st.dataframe(validated_upload, hide_index=True, width='stretch')
    uploaded = tables.get('research_uploaded_colab_metrics')
    if uploaded is not None:
        with st.expander('Verified uploaded Colab results'):
            st.caption('Recomputed from uploaded predictions and checked against completion hashes. '
                       'These are historical one-seed holdouts, not repeated CV. No serving checkpoint was replaced.')
            st.dataframe(uploaded, hide_index=True, width='stretch')
            st.download_button('Download verified Colab metrics', uploaded.to_csv(index=False),
                               'biovyra_verified_colab_metrics.csv', 'text/csv')
    diagnostic = tables.get('research_uploaded_tree_diagnostic')
    if diagnostic is not None:
        with st.expander('Complementary tree and blend diagnostic'):
            st.caption('Candidates selected by inner-tuning RMSE. Historical test reuse and tuning reuse '
                       'limit conclusions; these are experimental results, not a released model.')
            st.dataframe(tables['research_uploaded_tree_tuning'], hide_index=True, width='stretch')
            st.dataframe(diagnostic, hide_index=True, width='stretch')
    with st.expander('New training workflow: maximum 50 epochs'):
        st.markdown('**Bounded recovered-feature check:** `notebooks/BIOVYRA_Expression_Neural_Screen.ipynb` '
                    'tests the original, appended-nine and replacement-expression inputs on three '
                    'inner-validation splits (nine fits maximum). It reports screening metrics only; '
                    'full evaluation is not expanded automatically. The recovered features are '
                    'alternative inputs, not an established restoration or accuracy improvement.')
        st.markdown('**Current data-quality step:** `notebooks/BIOVYRA_Expression_Rebuild.ipynb` '
                    'reconstructs and audits processed RNA-seq pathway inputs on CPU before further model '
                    'searches. The nine absent pathways have fewer than 15 genes in the available modern '
                    'PID file, consistent with a possible minimum-size filtering issue. This is not proof '
                    'of the performance cause; missing cells and source-version differences remain explicit. '
                    'It does not train a model or change serving inputs.')
        st.markdown('**Matched CV follow-up:** `notebooks/BIOVYRA_Matched_CV_50.ipynb` '
                    'evaluates the fixed baseline and drug-centered enhancement in matching outer folds. '
                    'One tenfold repetition requires 20 cold-start fits, with a maximum of 50 epochs each. '
                    'Both mean-fold and pooled metrics are reported. Feature and protocol differences '
                    'from the paper remain explicit; scores are not guaranteed.')
        st.markdown('**Complementary tabular follow-up:** `notebooks/BIOVYRA_Tabular_Hybrid.ipynb` '
                    'reuses the completed neural search weights and tests four categorical tabular models. '
                    'It is a known-drug/cell pair experiment with separate tuning and blend rows, '
                    'not evidence for unseen drugs/cells. Its boosting iterations are not neural epochs; '
                    'no paper-beating result is established by preparing this experiment.')
        st.markdown('**Current controlled search:** `notebooks/BIOVYRA_Validated_Search_50.ipynb` '
                    'compares five predefined candidates, confirms the selected family and baseline '
                    'with additional seeds, and selects a blend on separate rows. The final evaluation '
                    'is frozen once exposed. Numeric target and matched-baseline checks are reported '
                    'explicitly; the historical dataset is not new independent validation.')
        st.markdown('**Author-recipe follow-up:** `notebooks/BIOVYRA_Author_Recipe_50.ipynb` and '
                    '`notebooks/BIOVYRA_Author_Recipe_50_bundle.zip` use the local author-prepared inputs, '
                    'Kaiming initialization, Adam, RMSE loss, batch 12 and weight decay 0.00001. '
                    'The epoch ceiling stays 50; completed epochs can resume with optimizer and random state. '
                    'The completed budget-limited author-recipe holdout did not improve the earlier '
                    'candidate; it remains experimental and is not a new serving model.')
        st.markdown('Use `notebooks/BIOVYRA_Complete_Training_50.ipynb` with '
                    '`notebooks/BIOVYRA_training_50_bundle.zip`. Start with one seed, Adam/AdamW '
                    'and dropout 0.1/0.2; confirm candidates using inner tuning and repeated evaluation. '
                    'Early stopping can finish before 50 epochs. Optional exhaustive LODO/LOCO can '
                    'run in saved work chunks. These experiments do not replace this app’s saved model.')
        st.caption('Q25/Q75 and display Z-scores do not change regression training or metrics. '
                   'Published PathDSP CV and the saved BIOVYRA holdout use different protocols; '
                   'the current results do not establish superiority over the paper.')
    st.caption('Published PathDSP repeated cross-validation reported MAE 0.24 and RMSE 0.35. Use the matched rows below to compare point estimates from the same checkpoint and split.')
    with st.expander('Paper and supplied notebook reference metrics'):
        st.caption('Reference results retain their original protocols. BIOVYRA grouped holdouts and the published exhaustive LODO/LOCO refits evaluate different partitions.')
        st.dataframe(tables['research_paper_evaluation_reference'],hide_index=True,width='stretch')
    with st.expander('Methods, metrics and limitations'):
        for topic, note in METHOD_NOTES.items():
            st.markdown(f'**{topic}**')
            st.write(note)
    grouped = tables.get('research_grouped_generalization')
    if grouped is not None:
        st.markdown('**Grouped unseen-drug and unseen-cell tests**')
        st.dataframe(grouped[['protocol','fit_rows','test_rows','mae','mse','rmse','r2']], hide_index=True, width='stretch')
    metrics = tables.get('research_mc_metric_comparison')
    if metrics is None:
        st.info('Run the source and dropout comparison script to generate the experiment.')
        return
    cohort = st.selectbox('Comparison cohort', metrics.cohort.drop_duplicates().tolist())
    cohort_metrics = metrics[metrics.cohort.eq(cohort)].drop(columns='cohort')
    st.dataframe(cohort_metrics, hide_index=True, width='stretch')
    pairs = tables['research_mc_pair_comparison']
    rows = pairs[pairs.cohort.eq(cohort)]
    model = st.selectbox('Model for pair comparison', rows.model.drop_duplicates().tolist())
    rows = rows[rows.model.eq(model)]
    fig = px.histogram(rows, x='mc_minus_deterministic_abs_error', nbins=55,
                       labels={'mc_minus_deterministic_abs_error': 'MC absolute error minus deterministic absolute error'},
                       template='plotly_dark' if st.session_state.get('dark_mode') else 'plotly_white')
    fig.add_vline(x=0, line_dash='dash')
    show_chart(fig)
    st.caption('Negative values mark pairs where the MC mean was closer to the measured response.')
    query = st.text_input('Find a drug or cell line in this cohort').strip()
    if query:
        rows = rows[rows.drug.str.contains(query, case=False, regex=False)
                    | rows.cell.str.contains(query, case=False, regex=False)]
    st.dataframe(rows[['drug','cell','actual_neglog10_ic50','deterministic','mc_mean',
                       'deterministic_abs_error','mc_abs_error','mc_pair_result']], hide_index=True, width='stretch')
    st.download_button('Download displayed pair comparison (CSV)', rows.to_csv(index=False),
                       'pathdsp_pair_comparison.csv', 'text/csv')
    st.markdown('**GDSC and CCLE prediction agreement**')
    st.dataframe(tables['research_source_agreement'], hide_index=True, width='stretch')
    reduction = tables.get('research_gdsc_error_reduction')
    if reduction is not None:
        st.markdown('**GDSC error reduction on the historical pair split**')
        st.caption('XGBoost and the blend weight were selected on validation pairs. Results are from a previously used holdout.')
        st.dataframe(reduction, hide_index=True, width='stretch')
    dropout = tables.get('research_training_dropout_comparison')
    if dropout is not None:
        st.markdown('**Training dropout 0.1 versus 0.2**')
        st.caption('Fresh paired 25-epoch CPU experiment with one seed and common fitting, tuning and test rows. Compare assay error, deterministic-to-MC gap and observed interval coverage.')
        st.dataframe(dropout, hide_index=True, width='stretch')
