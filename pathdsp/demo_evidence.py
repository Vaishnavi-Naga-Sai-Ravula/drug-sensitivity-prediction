"""Judge-facing evidence explorer. Presentation only; never participates in inference."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

STEPS={
 '1 · Select': ('A supported research question','Choose a drug and cancer cell line. The catalogue checks whether the required feature rows exist. Availability does not establish prediction accuracy.'),
 '2 · Prepare': ('Five biological and chemical input groups','Join 256 chemistry, 196 drug-pathway, 187 expression, 196 mutation-pathway and 196 copy-number-pathway values. Apply the saved route-specific preprocessing in exactly the training feature order.'),
 '3 · Predict': ('A continuous drug-response estimate','The saved neural network predicts −log10(IC50). Converting with 10⁻ʸ gives a concentration under the documented source-unit assumption. Opening the app does not retrain the model.'),
 '4 · Interpret': ('Relative position and model explanations','Same-drug Z-scores and Q25/Q75 are descriptive references. SHAP and Integrated Gradients describe model contributions. MC dropout describes model variation; none establishes clinical sensitivity or causality.'),
 '5 · Verify': ('Measurements, scope and a reproducible record','Compare with measured responses where available. Keep serving-model, experimental-CV and external-transfer results separate. Export the evidence and inspect limitations before drawing a research conclusion.')}


def render_demo_evidence():
    with st.expander('Explore the prediction workflow and latest evidence'):
        stage=st.radio('Follow a prediction',list(STEPS),horizontal=True,key='demo_workflow_stage')
        title,description=STEPS[stage]
        with st.container(border=True):
            st.subheader(title)
            st.write(description)
        path=Path(__file__).resolve().parents[1]/'app_data/latest_experiment_evidence.json'
        if path.is_file():
            evidence=json.loads(path.read_text())
            st.markdown('**Latest completed experimental CV · separate from the serving model**')
            aggregation=st.radio('Metric aggregation',['Pooled held-out pairs','Mean across folds'],horizontal=True,key='demo_metric_aggregation')
            key='pooled_metrics' if aggregation=='Pooled held-out pairs' else 'mean_fold_metrics'
            frame=pd.DataFrame(evidence[key])
            st.dataframe(frame,hide_index=True,width='stretch')
            st.caption(evidence['scope'])
            if key=='mean_fold_metrics':st.caption('Spearman is available as a pooled statistic; it is not mixed into this mean-fold table.')
            st.download_button('Download latest experiment evidence',path.read_bytes(),'biovyra_latest_experiment_evidence.json','application/json',key='demo_evidence_download')
        st.markdown('**Research reference, not a treatment recommendation**')
        st.write('Useful for exploring supported cell-line hypotheses and prioritizing questions for further investigation. '
                 'It does not replace wet-lab confirmation, patient assessment or clinical judgment. '
                 'Patient benefit, prospective clinical validity and production capacity have not been established.')
