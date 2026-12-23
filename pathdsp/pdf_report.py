"""Static PDF summary backed by the same data as CSV and HTML exports."""
from io import BytesIO
from textwrap import wrap

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import pandas as pd

from .milestone import METHOD_NOTES


def evaluation_pdf(payload):
    stream = BytesIO()
    tables = payload['tables']
    context = payload['context']

    with PdfPages(stream, metadata={'Title': 'PathDSP Lab | Research prediction report'}) as pdf:
        page = 0

        def start(title):
            nonlocal page
            page += 1
            fig = Figure(figsize=(8.27, 11.69), facecolor='white')
            fig.text(.08, .95, 'PATHDSP LAB  /  CELL-LINE RESEARCH', color='#146965', fontsize=10, weight='bold')
            fig.text(.08, .903, title, color='#102839', fontsize=22, weight='bold')
            fig.text(.08, .045, 'PathDSP Lab  |  Research report', color='#526879', fontsize=9)
            fig.text(.92, .045, str(page), ha='right', color='#526879', fontsize=9)
            return fig

        def line(fig, y, value, *, color='#102839', size=10, weight='normal'):
            fig.text(.08, y, value, va='top', color=color, fontsize=size, weight=weight)
            return y - .022

        def paragraph(fig, y, value):
            for row in wrap(value, 91):
                y = line(fig, y, row)
            return y - .009

        def number(value):
            return 'Unavailable' if pd.isna(value) else f'{float(value):.4g}'

        fig = start('Selected prediction')
        y = paragraph(fig, .85, f"{context['drug']}  /  {context['cell']}  /  {context['dataset']}")
        selected = tables['selected_pair'].iloc[0]
        observed = selected.get('observed_neglog10_ic50', selected.get('actual_neglog10_ic50'))
        y = line(fig, y, f"Predicted -log10(IC50)     {number(selected.get('predicted_neglog10_ic50'))}")
        y = line(fig, y, f"Measured -log10(IC50)     {number(observed)}")
        y = line(fig, y, f"Predicted IC50 (uM assumed)     {number(selected.get('predicted_ic50_uM_assuming_source_unit'))}")
        y = line(fig, y, f"Measured IC50 (uM assumed)     {number(selected.get('observed_ic50_uM_assuming_source_unit'))}")
        for kind in ('predicted', 'observed'):
            value = selected.get(f'{kind}_ic50_zscore')
            target_z = None if pd.isna(value) else -value
            y = line(fig, y, f"{kind.title()} model-target Z {number(target_z)}    |    Concentration Z {number(value)}")
        y = paragraph(fig, y, f"Estimated reference band  {selected.get('predicted_reference_quartile', 'Unavailable')}")
        y = line(fig, y, 'Same-drug fitting reference cutoffs', weight='bold')
        for label, reverse in (('q25', 'q75'), ('q75', 'q25')):
            y = line(fig, y, f"{label.upper()} of -log10(IC50)  {number(selected.get('reference_' + label + '_neglog10_ic50'))}"
                             f"   |   {reverse.upper()} of log10(IC50)  {number(selected.get('reference_' + reverse + '_log10_ic50'))}")
        y = paragraph(fig, y - .014, METHOD_NOTES['Z-score and quartiles'])
        y = paragraph(fig, y, 'The estimate and available measurement refer to cell-line assays. Reference bands describe this dataset. Concentration units in the app follow the source assumption.')
        y = paragraph(fig, y, f"Generated {context.get('generated_at_utc', '')}")
        fingerprint = context.get('model_sha256')
        if fingerprint:
            y = paragraph(fig, y, f"Model file fingerprint (SHA-256)\n{fingerprint}")
        paragraph(fig, y, 'Model SHAP describes how input features contributed to the selected prediction.')
        pdf.savefig(fig)

        features = tables.get('local_feature_shap')
        if features is not None and not features.empty:
            from .milestone import describe_features
            ranked = describe_features(features).head(20)
            fig = start('Top 20 model SHAP features')
            y = paragraph(fig, .85, METHOD_NOTES['Interpreting pathway SHAP'])
            y = line(fig, y, 'Input feature and effect on estimated IC50', weight='bold')
            for rank, feature in enumerate(ranked.itertuples(), 1):
                label = feature.feature.replace('__', ' / ', 1)
                if len(label) > 58:
                    label = label[:55] + '...'
                sign = 'lower' if feature.shap_value > 0 else 'higher' if feature.shap_value < 0 else 'zero'
                y = line(fig, y, f'{rank:2}.  {label}   {feature.shap_value:+.4f}   {sign}   {feature.ic50_contribution_factor:.3f}x', size=9)
            paragraph(fig, y - .01, 'The full feature identifiers and signed values are in the CSV evidence bundle.')
            pdf.savefig(fig)

        metrics = tables.get('research_mc_metric_comparison')
        if metrics is not None:
            for cohort, rows in metrics.groupby('cohort', sort=False):
                fig = start(cohort)
                y = .85
                for model, variants in rows.groupby('model', sort=False):
                    y = line(fig, y, model, weight='bold')
                    for row in variants.itertuples():
                        y = line(fig, y, f'{row.method}  |  {row.pairs:,} pairs', color='#146965', weight='bold')
                        y = line(fig, y, f'MAE {row.mae:.3f}    MSE {row.mse:.3f}    RMSE {row.rmse:.3f}    R2 {row.r2:.3f}    PCC {row.pcc:.3f}')
                        if pd.notna(row.coverage):
                            normal = f'   Normal-range coverage {row.normal_range_coverage:.1%}' if pd.notna(row.normal_range_coverage) else ''
                            y = line(fig, y, f'Observed coverage {row.coverage:.1%}   Mean width {row.mean_interval_width:.3f}' + normal, size=9)
                            y = line(fig, y, f'Pairs improved {int(row.improved):,}    worsened {int(row.worsened):,}    tied {int(row.ties):,}', size=9)
                        y -= .008
                    y -= .011
                paragraph(fig, y - .012, 'PathDSP published MAE 0.24 and RMSE 0.35 for its repeated cross-validation protocol. Compare methods on the same cohort and split above. Full per-pair values are in the CSV evidence bundle.')
                pdf.savefig(fig)

        fig = start('Methods and interpretation')
        y = .85
        for label, note in METHOD_NOTES.items():
            y = line(fig, y, label, weight='bold')
            y = paragraph(fig, y, note)
        pdf.savefig(fig)

        agreement = tables.get('research_source_agreement')
        grouped = tables.get('research_grouped_generalization')
        if agreement is not None or grouped is not None:
            fig = start('Source and generalization')
            y = .85
            if agreement is not None:
                for row in agreement.itertuples():
                    y = line(fig, y, f'{row.target} | {row.comparison}', weight='bold')
                    y = line(fig, y, f'{row.pairs:,} pairs   Prediction PCC {number(row.prediction_pcc)}   Mean absolute prediction gap {number(row.mean_absolute_prediction_gap)}', size=9)
                    if pd.notna(getattr(row, 'gdsc_model_rmse', None)):
                        y = line(fig, y, f'GDSC-trained RMSE {number(row.gdsc_model_rmse)}    CCLE-trained RMSE {number(row.ccle_model_rmse)}', size=9)
                    else:
                        y = line(fig, y, f'Measured PCC {number(row.observed_pcc)}    Mean absolute measurement gap {number(row.mean_absolute_observed_gap)}', size=9)
                    y -= .01
            if grouped is not None:
                y = line(fig, y, 'Previous FNN grouped test results', weight='bold')
                for row in grouped.itertuples():
                    y = line(fig, y, f'{row.protocol}  |  MAE {row.mae:.3f}   MSE {row.mse:.3f}   RMSE {row.rmse:.3f}   R2 {row.r2:.3f}', size=9)
            paragraph(fig, y - .01, 'Reference   Tang and Gottlieb (2021), PathDSP. doi.org/10.1038/s41598-021-82612-7')
            pdf.savefig(fig)

        reduction = tables.get('research_gdsc_error_reduction')
        if reduction is not None:
            fig = start('GDSC error reduction')
            y = paragraph(fig, .85, 'The XGBoost fit and blend weight used the saved GDSC fitting and validation partitions. The results below use the same historical holdout as the released FNN.')
            for row in reduction.itertuples():
                y = line(fig, y, f'{row.method}  |  {row.pairs:,} pairs', weight='bold')
                y = line(fig, y, f'MAE {row.mae:.3f}    MSE {row.mse:.3f}    RMSE {row.rmse:.3f}    R2 {row.r2:.3f}    PCC {row.pcc:.3f}')
                y -= .016
            paragraph(fig, y, 'The historical split has been used for previous model comparisons. The paper scores used a different split protocol. The evidence bundle includes every pair and its absolute error change.')
            pdf.savefig(fig)

    return stream.getvalue()
