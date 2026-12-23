"""Comparison evidence and local feature interpretation for the research reports."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / 'outputs' / 'milestone_comparison'
METHOD_NOTES = {
    'MAE, MSE and RMSE': 'MAE averages absolute errors. MSE emphasizes large misses through squaring. RMSE is its square root, in log-response units. PathDSP preferred MAE because its errors were Laplacian and also reported RMSE for comparison with prior work. The released GDSC FNN optimized MSE and selected checkpoints by validation RMSE.',
    'LODO and LOCO': 'Leave-one-drug-out refits with one drug excluded. Leave-one-cell-out refits with one cell line excluded. The local grouped tests instead hold out several drugs or cells together. The published repeated 10-fold and exhaustive protocols differ from our holdouts.',
    'PathDSP and uncertainty': 'PathDSP reports a point estimate with SHAP explanations. The Monte Carlo experiment reuses each checkpoint for 30 passes with dropout active after each of four hidden layers (10% probability), including during inference. The output layer stays active. The mean is an alternate point estimate. Empirical draw percentiles and mean +/- 1.96 SD describe the draws.',
    'Interval coverage': 'SD sets the width of mean +/- 1.96 SD. Coverage checks whether measured responses fall between the bounds across held-out pairs. The validation-selected blend uses a separate set of cell lines to estimate a nominal 90% residual interval. Pairs within one cell can be correlated.',
    'Source comparison': 'GDSC-only and CCLE-only fresh FNNs use identical test rows within each target cohort. Exact known identities share split roles across sources. Unresolved identities, differences in assay response scale and unseen drugs can affect comparisons.',
    'Z-score and quartiles': 'The model predicts y = -log10(IC50). Its same-drug Z is (y - fitting mean) / fitting SD. Positive Z points toward sensitivity. Concentration-oriented Z has the opposite sign. Fitting measurements determine Q25 and Q75. On the model scale, below Q25 points toward resistance, above Q75 toward sensitivity, and the inclusive middle is intermediate.',
    'Interpreting pathway SHAP': 'SHAP was chosen to match PathDSP and show signed local effects. Gradient SHAP estimates each contribution relative to background pairs. Positive values raise -log10(IC50) and lower estimated IC50. Negative values do the reverse. Correlated features can share attribution. Biological causality requires independent experiments.',
}


def comparison_tables():
    files = {
        'research_mc_metric_comparison': 'metric_comparison',
        'research_mc_pair_comparison': 'pair_comparison',
        'research_source_agreement': 'source_agreement',
        'research_matched_assays': 'matched_assays',
        'research_grouped_cell_membership': 'grouped_cell_membership',
        'research_gdsc_error_reduction': 'gdsc_error_reduction',
        'research_gdsc_error_reduction_pairs': 'gdsc_error_reduction_pairs',
    }
    tables = {key: pd.read_csv(COMPARISON / f'{name}.csv', low_memory=False) for key, name in files.items()
              if (COMPARISON / f'{name}.csv').is_file()}
    uploaded_runs = []
    for label, folder, filename in [
        ('Uploaded four-model 50-epoch holdout', 'uploaded_training50_holdout_review', 'verified_uploaded_metrics.csv'),
        ('Uploaded lower-learning-rate holdout', 'uploaded_training50_low_lr_review', 'verified_metrics.csv'),
    ]:
        path = ROOT / 'research' / folder / filename
        if path.is_file():
            uploaded_runs.append(pd.read_csv(path).assign(experiment=label))
    if uploaded_runs:
        tables['research_uploaded_colab_metrics'] = pd.concat(uploaded_runs, ignore_index=True)
    validated_upload = ROOT / 'research/validated_search50_uploaded_review/verified_metrics.csv'
    if validated_upload.is_file():
        tables['research_validated_search_upload'] = pd.read_csv(validated_upload)
    tabular_upload = ROOT / 'research/uploaded_tabular_hybrid_review/verified_metrics.csv'
    if tabular_upload.is_file():
        tables['research_tabular_hybrid_upload'] = pd.read_csv(tabular_upload)
    cv_upload = ROOT / 'research/uploaded_matched_cv50_review/mean_fold_metrics.csv'
    if cv_upload.is_file():
        tables['research_matched_cv_upload'] = pd.read_csv(cv_upload)
    diagnostic = ROOT / 'research/uploaded_holdout_tree_diagnostic'
    if (diagnostic / 'protocol.json').is_file():
        tables['research_uploaded_tree_diagnostic'] = pd.read_csv(diagnostic / 'evaluation_metrics.csv')
        tables['research_uploaded_tree_tuning'] = pd.read_csv(diagnostic / 'tuning_metrics.csv')
    dropout_folder = ROOT / 'research/dropout_comparison_20261119'
    dropout_metrics = dropout_folder / 'metric_comparison.csv'
    dropout_protocol = dropout_folder / 'protocol.json'
    if dropout_metrics.is_file() and dropout_protocol.is_file():
        import json
        protocol = json.loads(dropout_protocol.read_text(encoding='utf-8'))
        if protocol.get('completed_fits') == len(protocol.get('rates', [])) * len(protocol.get('seeds', [])):
            tables['research_training_dropout_comparison'] = pd.read_csv(dropout_metrics)
    grouped = ROOT / 'research/validation-20261030/fnn_summary.csv'
    if grouped.is_file():
        tables['research_grouped_generalization'] = pd.read_csv(grouped).assign(
            protocol=lambda frame: frame.split.map({
                'pair': 'Random pair holdout', 'drug': 'Grouped unseen drugs',
                'cell': 'Grouped unseen cells', 'both': 'Grouped unseen drugs and cells',
            }),
            mse=lambda frame: frame.rmse ** 2,
        )
    tables['research_paper_evaluation_reference'] = pd.DataFrame([
        {'Evaluation':'PathDSP repeated tenfold CV','MAE':.24,'RMSE':.35,'R²':.92,'PCC':.96,
         'Evidence':'Published paper; 5 repetitions; supplied 2021 data representation'},
        {'Evaluation':'PathDSP exhaustive LODO','MAE':.83,'RMSE':.98,'R²':np.nan,'PCC':np.nan,
         'Evidence':'Published mean across individually excluded drugs; RMSE SD 0.62'},
        {'Evaluation':'PathDSP exhaustive LOCO','MAE':.45,'RMSE':.59,'R²':np.nan,'PCC':np.nan,
         'Evidence':'Published mean across individually excluded cell lines; RMSE SD 0.17'},
        {'Evaluation':'OncoPath tenfold reproduction','MAE':.3156,'RMSE':.4263,'R²':.8746,'PCC':.9353,
         'Evidence':'Supplied notebook output; corrected PPT confirms MAE/RMSE/R²; PCC comes from notebook; raw Drive rows not downloaded'},
    ])
    return tables


def describe_features(features):
    result = features.copy()
    labels = result.feature.str.split('__', n=1)
    result['feature_group'] = labels.str[0]
    result['feature_label'] = labels.str[-1]
    result['feature_context'] = result.feature_group.map({
        'CHEM': 'Morgan fingerprint bit',
        'DGNet': 'Drug target network pathway', 'DG-Net': 'Drug target network pathway',
        'EXP': 'Cell expression pathway activity',
        'MUTNet': 'Somatic mutation network pathway', 'MUT-Net': 'Somatic mutation network pathway',
        'CNVNet': 'Copy-number network pathway', 'CNV-Net': 'Copy-number network pathway',
    }).fillna('Prepared model feature')
    result['ic50_effect'] = np.select(
        [result.shap_value > 0, result.shap_value < 0],
        ['Lowers estimated IC50', 'Raises estimated IC50'],
        default='Zero contribution',
    )
    result['absolute_shap'] = result.shap_value.abs()
    result['ic50_contribution_factor'] = np.power(10.0, -result.shap_value)
    return result.sort_values('absolute_shap', ascending=False, kind='stable')
