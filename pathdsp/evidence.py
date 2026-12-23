"""Explicit evidence boundaries for source-routed model predictions."""
import hashlib
from functools import lru_cache
from pathlib import Path
import pandas as pd
from .inference import pair_scope

ROOT=Path(__file__).resolve().parents[1]


@lru_cache(maxsize=8)
def _file_digest(path, modified_ns, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_digest(path):
    stat=path.stat()
    return _file_digest(str(path),stat.st_mtime_ns,stat.st_size)


def prediction_evidence(dataset,drug,cell,shifted=False,*,scope_source=None,candidate=False,drug_feature_source=None,cell_feature_source=None,observed_response_source=None):
    scope=pair_scope(scope_source or dataset,drug,cell,candidate=candidate)
    cross_source=bool(drug_feature_source and cell_feature_source and drug_feature_source.upper()!=cell_feature_source.upper())
    if dataset.upper() == 'CCLE':
        model_path=ROOT/'artifacts'/'ccle_adapted'/'model.pt'
        validation_scope='Joint GDSC+CCLE candidate; CCLE score is a held-out-cell-line evaluation using training responses from other CCLE cell lines'
        applicability='CCLE source-calibrated research estimate; individual accuracy is not guaranteed'
        model_family='Joint GDSC+CCLE candidate FNN'
    else:
        model_path=ROOT/'artifacts'/'model.pt'
        validation_scope='Historical GDSC pair holdout reused during development; independent final certification is not available'
        applicability='feature distribution warning' if shifted else 'repository feature catalogue; individual accuracy not guaranteed'
        model_family='GDSC deployment FNN'
    if cross_source:
        applicability='cross-source feature combination not represented in evaluation; exploratory estimate only'
        validation_scope += '; this cross-source feature combination was not evaluated'
    if shifted and dataset.upper()=='CCLE':
        applicability += '; feature distribution warning'
    from .readiness import research_applicability
    return {
        **research_applicability(dataset,cross_source,shifted),
        'dataset':dataset,'drug':drug,'cell':cell,'model_split':scope,
        'model_family':model_family,
        'drug_feature_source':drug_feature_source or dataset,
        'cell_feature_source':cell_feature_source or dataset,
        'observed_response_source':observed_response_source or 'unavailable for this pair',
        'model_sha256':file_digest(model_path),
        'data_archive_sha256':file_digest(ROOT/'app_data/pathdsp_core.zip'),
        'target_definition':'Supplied −log10(IC50); source unit requires assay verification',
        'concentration_unit_status':'μM conversion conditional; original assay metadata not bundled',
        'validation_scope':validation_scope,
        'cross_source_identity_limit':'Existing joint candidate split has known cross-source biological-cell overlap (6 CCLE test cells and 3 GDSC test cells mapped to other-source train/validation); 16 CCLE test identities unresolved. See outputs/readiness_identity/summary.json. This limits globally unseen-cell claims; does not alter source-specific split labels.',
        'applicability':applicability,
        'prediction_interval_status':'Unavailable for serving checkpoint: no untouched independent calibration set',
        'patient_health_status':'Unavailable: cell-line data contain no patient records',
        'clinical_use_status':'Research only; not validated for diagnosis, drug selection, dose or duration',
        'pathway_evidence':'Numeric enrichment and SHAP associations; no verified drug-to-pathway prescription map',
        'ranking_scope':'Within-dataset cell-line research comparison; no toxicity or exposure adjustment',
    }


def evidence_table(dataset,drug,cell,shifted=False,**kwargs):
    return pd.DataFrame([{'Evidence':key.replace('_',' ').capitalize(),'Details':str(value)}
                         for key,value in prediction_evidence(dataset,drug,cell,shifted,**kwargs).items()])


def research_tables():
    directory=ROOT/'research/validation-20261030'
    names=('benchmark_summary','within_cell_rankings','fnn_summary','fnn_within_cell_rankings')
    tables={'research_'+name:pd.read_csv(directory/(name+'.csv')) for name in names if (directory/(name+'.csv')).is_file()}
    for name in ('metrics','per_drug_metrics'):
        path=ROOT/'outputs/drug_effect_audit'/f'{name}.csv'
        if path.is_file():tables['research_drug_effect_audit_'+name]=pd.read_csv(path)
    candidate=ROOT/'research/fnn_xgboost_candidate_20261110'
    if (candidate/'protocol.json').is_file() and (candidate/'summary.csv').is_file():
        tables['research_fnn_xgboost_candidate']=pd.read_csv(candidate/'summary.csv')
    return tables
