"""Shared plain-language project description for the app and research reports."""
PROJECT_BRIEF='''PathDSP Lab explores cancer cell-line drug response using drug chemistry and pathway-level expression, mutation and copy-number features. Its neural networks estimate IC50; existing assay measurements are shown separately when available.

The paper-style experiment fits GDSC and tests transfer to CCLE. A separate joint-trained model supports CCLE research predictions. Mixed-source combinations are exploratory and are not automatically validated by appearing in the catalogue.

The workspace combines MAE, RMSE, R² and Pearson correlation, interactive SHAP, same-cell drug comparisons, cancer annotations, reference-relative Z/quartile bands and supporting CRISPR evidence. Optional dropout variability and 3D error views help inspect model behavior; they do not establish biological confirmation or clinical confidence.

This is a research prototype for hypothesis exploration, not a validated patient-treatment or dose-selection system. Independent scientific, clinical and hosted operational validation remain necessary.'''

def evaluation_scope_table():
    import pandas as pd
    return pd.DataFrame([
        {'Evaluation':'GDSC holdout','Fitting data':'GDSC fitting pairs','Question':'Performance on other recorded GDSC pairs','Limitation':'Historical holdout reused during model selection'},
        {'Evaluation':'GDSC-only → CCLE external','Fitting data':'GDSC only','Question':'Transfer to another screening dataset','Limitation':'Assay shift and source-identity overlap require attention; preserve weak transfer results'},
        {'Evaluation':'Joint model → CCLE holdout','Fitting data':'GDSC plus CCLE training-cell responses','Question':'Within-CCLE prediction on source-held-out cells','Limitation':'Not independent external CCLE validation; known cross-source cell exposure'},
        {'Evaluation':'Mixed-source inference','Fitting data':'Existing saved checkpoint; no request-time fitting','Question':'Estimate from separately sourced compatible feature rows','Limitation':'Exact combination may lack measurements and evaluated coverage; no accuracy claim'},
    ])
