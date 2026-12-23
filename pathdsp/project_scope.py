"""Research scope and paper-reproduction status; no clinical promises."""
import pandas as pd
from pathlib import Path

def future_scope_table():
    ensemble_done=(Path(__file__).resolve().parents[1]/'research/fnn_xgboost_candidate_20261110/protocol.json').is_file()
    return pd.DataFrame([
        {'Direction':'Raw genomic integration','Current status':'Executable raw-expression ssGSEA explorer; Proposed full multimodal patient-to-IC50 integration remains unvalidated',
         'Planned work':'Versioned expression/mutation/CNV processing, gene-ID mapping, ssGSEA/NetPEA-compatible feature generation and validation on independent research samples.',
         'Release gate':'Raw patient-specific clinical predictions remain unavailable until appropriate consent/governance, representative clinical validation and applicable review. No patient files should be uploaded to the current app.'},
        {'Direction':'External Sanger tissue metadata','Current status':'Executable exact-ID API lookup with provenance export and local fallback; live Sanger response not verified from this environment',
         'Planned work':'Exact-ID, versioned Sanger tissue/cancer annotation refresh with provenance, conflict review and local-cache fallback; display full names in rankings.',
         'Release gate':'Validate API responses and identifiers before accepting updates. Metadata does not establish a drug indication or improve response accuracy by itself.'},
        {'Direction':'Advanced ensembles','Current status':'Executable separate FNN–XGBoost inference and comparison; not a serving model replacement' if ensemble_done else 'Future XGBoost + FNN experiment; not a serving model',
         'Planned work':'Compare single models and stacking/blending with out-of-fold predictions; choose weights on training/tuning data only.',
         'Release gate':'Untouched evaluation, baseline comparison, uncertainty and subgroup checks before promotion. Preserve the serving checkpoint until evidence supports replacement.'},
    ])

def enhancement_table():
    return pd.DataFrame([
        ('Model','PathDSP FNN architecture','Same FNN family; serving GDSC and joint-source CCLE checkpoints remain unchanged','Modified training recipe and current validation limitations are disclosed.'),
        ('Relative response','No agreed universal clinical sensitivity cutoff','Original relative Z-score plus additive fitting-drug Q25/Q75 bands','Reference-panel descriptions, not validated biological or clinical classes.'),
        ('Uncertainty','Point prediction','Optional 30-pass MC-dropout diagnostic, separate from the deterministic prediction','Central dropout-draw spread is uncalibrated; no clinical trust badge or 95% coverage claim.'),
        ('Comparisons','Drug–cell response regression','Selected drugs for one cell; additional cell-line ranking for one drug','Single-source cell rankings; Z references differ between drugs. No treatment superiority claim.'),
        ('Usability','Research code and analysis','Existing Streamlit interface, interactive SHAP, cancer context and complete evidence downloads','Interface accessibility does not establish clinical safety or hosted production capacity.'),
        ('Biology','Pathway-derived features and SHAP','Existing pathway explanations plus exact-ID drug-associated-gene/CRISPR cross-check','Associations and gene knockout screens do not confirm drug mechanism or patient benefit.'),
    ],columns=['Area','Base-paper starting point','Current additive implementation','Evidence limit'])

def paper_coverage_table():
    return pd.DataFrame([
        ('Data and pathway inputs','Partial reproduction','Author-processed GDSC/CCLE bundle is used; expression has 187 rather than the paper-described 196 pathways.'),
        ('Raw feature generation','Not fully reproduced','CHEM, ssGSEA and NetPEA inputs are supplied precomputed; full historical raw-data/ID/network/permutation workflow has not been regenerated.'),
        ('FNN regression','Implemented with modifications','Same hidden widths, ELU and dropout; current serving training uses Xavier/AdamW/MSE rather than the author-code Kaiming/Adam/RMSE recipe.'),
        ('Repeated tenfold CV','Not completed','The paper specifies ten folds repeated five times. Current serving evaluations are fixed holdouts, not those 50 fits.'),
        ('Exhaustive LODO and LOCO','Not completed','Recorded grouped unseen-drug/cell research tests are not equivalent to refitting once for every individual drug/cell.'),
        ('Independent GDSC-to-CCLE transfer','Implemented, with limitations','Original GDSC-only external results are preserved. The joint CCLE model is a separate within-source experiment; identity overlap is disclosed.'),
        ('Paper matched-cohort CCLE subset','Not reproduced exactly','The specific six-drug/35-cell paper cohort requires authenticated historical mappings and assay compatibility.'),
        ('SHAP explanations','Implemented with modifications','Exact group SHAP and approximate Gradient SHAP; not a claim to duplicate every original case-study attribution.'),
        ('Input/feature contribution experiments','Partial','Research baselines and inference perturbation controls exist; complete paper-style retrained feature-combination experiments remain open.'),
        ('Other published models','Outside requested serving scope','DeepDSC and the paper comparison architectures have not been installed as serving models. Research baselines remain separately labeled.'),
    ],columns=['Paper component','Status','Evidence / remaining requirement'])
