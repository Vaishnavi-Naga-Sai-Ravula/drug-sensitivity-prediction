from __future__ import annotations

import importlib.util
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pathdsp.section_content import OVERVIEW_CARDS, OVERVIEW_BLOCKS, METHODS_SCIENCE
from pathdsp.interactive import attribution_chart, show_gallery
from pathdsp.workspace_report import record_output
from pathdsp.interface import apply_theme, molecular_intro, searchable_pair, searchable_catalogue_pair, resolve_catalogue_pair, present_plot
from pathdsp.inference import (
    candidate_model_resource,
    candidate_target_reference,
    infer_candidate_features,
    infer_features,
    inference_model_sha256,
    inference_model_version,
    pair_scope,
)
from pathdsp.validation import read_feature_upload
from pathdsp.data import build_dataset
from pathdsp.explain import exact_group_shap, shap_feature_values
from pathdsp.model import (
    artifact_digest,
    load_model_bundle,
    predict_scaled,
    standardize_transform,
)


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"

st.set_page_config(page_title="BIOVYRA · Computational Oncology Studio", page_icon="🧬", layout="wide", initial_sidebar_state="auto")
st.markdown("""
<style>
.block-container, [data-testid="stMainBlockContainer"], .stMainBlockContainer {width: 100% !important; max-width: 100% !important; padding-top: 1.4rem; padding-bottom: 2.8rem;}
.st-key-cinematic_portal {margin: 0 !important; padding: 0 !important; height: 0 !important; min-height: 0 !important; overflow: hidden !important;}
.hero {padding: 1.2rem 1.4rem; border-radius: 16px; background: linear-gradient(115deg,#102a43,#176b87); color: white; margin-bottom: 1.2rem;}
.hero h1 {margin: 0 0 .25rem 0; font-size: 2.2rem;}
.hero p {margin: 0; color: #e4f3f7; font-size: 1rem;}
.notice {padding: .85rem 1rem; border-left: 4px solid #f2994a; background: #fff8ed; border-radius: 7px; color: #333;}
</style>
""", unsafe_allow_html=True)


from pathdsp.intro import cinematic_intro
cinematic_intro()
apply_theme()
from pathdsp.auth_ui import ensure_authenticated_session, render_telemetry_bar, current_user
ensure_authenticated_session()
render_telemetry_bar()
st.caption('Research prototype · cancer cell-line estimates only. Not validated for patient treatment or dose selection. Service readiness does not establish clinical safety.')

@st.cache_data(show_spinner="Loading the supplied PathDSP matrices…")
def get_dataset(name: str):
    # Prediction/overview only need the compact drug and cell tables; avoid
    # expanding every measured drug-cell pair into a 155 MB feature matrix.
    return build_dataset(name, include_examples=False)


@st.cache_data(show_spinner="Preparing GDSC examples for training…")
def get_training_dataset():
    return build_dataset("GDSC", include_examples=True)


@st.cache_resource(show_spinner=False)
def _get_deploy_model(feature_names: tuple[str, ...], bundle_revision: str):
    return load_model_bundle(ARTIFACT_DIR, list(feature_names))


def get_deploy_model(feature_names: tuple[str, ...]):
    return _get_deploy_model(feature_names, artifact_digest(ARTIFACT_DIR / "manifest.json"))


def ic50_from_target(value: float) -> float:
    return float(np.power(10.0, -np.clip(value, -20, 20)))


def shap_direction(value: float) -> str:
    if value > 0:
        return "pushes the model toward a higher −log10(IC50), and therefore a lower predicted IC50"
    if value < 0:
        return "pushes the model toward a lower −log10(IC50), and therefore a higher predicted IC50"
    return "has approximately no signed contribution for this prediction"


def build_pair_shap_report(
    drug: str,
    cell: str,
    prediction: float,
    baseline: float,
    actual: float | None,
    group_values: dict[str, float],
    feature_frame: pd.DataFrame | None = None,
) -> str:
    """Create a plain-language, downloadable report for one drug-cell pair."""
    group_rows = sorted(group_values.items(), key=lambda item: abs(item[1]), reverse=True)
    lines = [
        f"### SHAP interpretation for {drug} × {cell}",
        "",
        f"- **Predicted response:** {prediction:.4f} on the −log10(IC50 in μM) scale "
        f"(approximately {ic50_from_target(prediction):.4g} μM).",
        f"- **Zero-standardized baseline:** {baseline:.4f} on the same scale "
        f"(approximately {ic50_from_target(baseline):.4g} μM).",
    ]
    if actual is not None:
        lines.append(
            f"- **Observed response in the supplied GDSC matrix:** {actual:.4f} on the same scale "
            f"(approximately {ic50_from_target(actual):.4g} μM)."
        )
    else:
        lines.append("- **Observed response:** not present for this pair in the supplied GDSC response matrix.")
    group_sum = float(sum(group_values.values()))
    additivity_error = (prediction - baseline) - group_sum
    lines.extend([
        "",
        "The exact five-group Shapley contributions sum to the prediction minus the zero-standardized baseline "
        f"(additivity residual: {additivity_error:.2e}). A positive contribution {shap_direction(1.0)}; "
        "a negative contribution moves it in the opposite direction.",
        "",
        "**Largest exact group contributions** (units are the model's transformed response):",
    ])
    for name, value in group_rows[:5]:
        lines.append(f"- **{name}: {value:+.4f}** — {shap_direction(value)}.")

    if feature_frame is not None and not feature_frame.empty:
        top_features = feature_frame.assign(
            absolute_shap=feature_frame["shap_value"].abs()
        ).sort_values("absolute_shap", ascending=False).head(8)
        lines.extend([
            "",
            "**Largest local feature-level contributions** (estimated with Gradient SHAP / expected gradients):",
        ])
        for row in top_features.itertuples(index=False):
            lines.append(f"- **{row.feature}: {row.shap_value:+.4f}** — {shap_direction(float(row.shap_value))}.")
        lines.extend([
            "",
            "Feature-level values are approximate and depend on the sampled background pairs. Morgan fingerprint "
            "labels such as `CHEM__mBit_11` are bit indices, not named chemical fragments.",
        ])
    lines.extend([
        "",
        "**Interpretation limit:** this describes how the fitted model used these inputs. It does not establish "
        "that a feature or pathway causes drug response and does not define a clinical sensitivity category.",
    ])
    return "\n".join(lines)


def show_metric_cards(metrics: dict) -> None:
    cols = st.columns(5)
    cards = [
        ("Holdout MAE", f"{metrics.get('mae_neglog10_ic50', float('nan')):.3f}"),
        ("Holdout RMSE", f"{metrics.get('rmse_neglog10_ic50', float('nan')):.3f}"),
        ("R²", f"{metrics.get('r2', float('nan')):.3f}"),
        ("Pearson r", f"{metrics.get('pearson_r', float('nan')):.3f}"),
        ("Exploratory AUC", f"{metrics.get('exploratory_auc', float('nan')):.3f}"),
    ]
    for col, (label, value) in zip(cols, cards):
        col.metric(label, value)


def show_image(name: str, caption: str) -> None:
    path = OUTPUT_DIR / "figures" / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


def get_saved_metrics() -> dict | None:
    path = OUTPUT_DIR / "metrics.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


page = st.radio(
    "Workspace section",
    ["Overview", "Predict", "Explorer", "Evaluation", "Explainability", "History", "Methods & deploy"],
    horizontal=True,
    key="navigation",
    label_visibility="collapsed",
)


molecular_intro(page)

if page == "Overview":
    st.subheader("🏠 Research overview")
    from pathdsp.auth_ui import render_command_center
    render_command_center()
    from pathdsp.screening_ui import render_readiness_ribbon, render_benchmark_showcase, render_research_papers_and_repo_card
    render_readiness_ribbon()
    from pathdsp.demo_evidence import render_demo_evidence
    render_demo_evidence()
    render_benchmark_showcase(expanded=True, key_suffix="overview")
    render_research_papers_and_repo_card(key_suffix="overview")
    from pathdsp.project_brief import PROJECT_BRIEF
    with st.expander('ℹ️ What this project does and how to interpret it'):
        st.markdown(PROJECT_BRIEF)
    def open_prediction():
        st.session_state["navigation"] = "Predict"
    st.button("Enter the prediction lab →", type="primary", on_click=open_prediction)
    cards = st.columns(3)
    for col, (step,title,description) in zip(cards,OVERVIEW_CARDS):
        col.markdown(f'<div class="workflow-card"><small>{step}</small><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)

    st.subheader("From a question to an evidence trail")
    left, right = st.columns(2)
    with left:
        st.markdown(OVERVIEW_BLOCKS[0])
    with right:
        st.markdown(OVERVIEW_BLOCKS[1])

elif page == "Predict":
    st.title("💊 Predict drug response")
    st.caption("Search by drug and cell-line name. When an item appears in more than one source, the established prediction route is selected automatically.")
    history_panel = st.expander("Recent predictions")
    catalogues = {}
    try:
        gdsc_bundle = get_dataset("GDSC")
    except Exception as exc:
        st.error(f"The GDSC prediction catalogue is unavailable: {exc}")
        st.stop()
    catalogues["GDSC"] = gdsc_bundle
    try:
        ccle_bundle = get_dataset("CCLE")
        if ccle_bundle.feature_names == gdsc_bundle.feature_names:
            catalogues["CCLE"] = ccle_bundle
        else:
            st.warning("CCLE identifiers are hidden because its feature order does not match the released model.")
    except Exception as exc:
        st.warning(f"The CCLE catalogue could not be loaded; GDSC remains available. Details: {exc}")
    try:
        model, metadata = get_deploy_model(tuple(gdsc_bundle.feature_names))
    except Exception as exc:
        st.error(f"Prediction model or features are unavailable: {exc}")
        st.stop()

    from pathdsp.cell_context import cell_display_label, show_cell_context
    drug_options, cell_options = searchable_catalogue_pair(catalogues, "predict_all")
    with st.form("pair_prediction"):
        c1, c2 = st.columns(2)
        drug = c1.selectbox("Drug", drug_options, key="predict_catalogue_drug")
        cell = c2.selectbox("Cancer cell line", cell_options, key="predict_catalogue_cell")
        if cell:
            c2.caption(f"Selected: **{cell_display_label(cell)}**")
        source, resolved_bundle = resolve_catalogue_pair(catalogues, drug, cell)
        pair_available = resolved_bundle is not None
        submitted = st.form_submit_button("Predict response", type="primary", disabled=not pair_available)
    show_cell_context(cell)
    if pair_available:
        bundle = resolved_bundle
    else:
        source = "GDSC"
        bundle = gdsc_bundle
    if drug and cell and not pair_available:
        st.info("These selections are not available together. Choose a different drug or cell line.")
    cross_source_pair = bool(pair_available and getattr(bundle, "is_cross_source", False))
    if cross_source_pair:
        drug_feature_source, cell_feature_source = bundle.pair_feature_sources(drug, cell)
        st.warning(
            f"No single source contains both feature rows. The estimate will combine drug features from {drug_feature_source} "
            f"with cell-line features from {cell_feature_source}. This combination was not represented in model evaluation; "
            "an observed IC50 may be unavailable."
        )
    else:
        drug_feature_source = cell_feature_source = source
    model_version = None
    candidate_preprocessing = None
    if source == "CCLE":
        try:
            model, metadata, candidate_preprocessing, model_version = candidate_model_resource()
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"The CCLE candidate model is unavailable: {exc}")
            st.stop()
        if not cross_source_pair:
            st.info("CCLE predictions use the joint GDSC+CCLE candidate. Its evaluation is a held-out CCLE cell-line test, with responses from other CCLE cell lines used for training. The pair scope below identifies whether this cell line was in the candidate's fit, validation or held-out test split.")
    else:
        model, metadata = get_deploy_model(tuple(gdsc_bundle.feature_names))
        model_version = inference_model_version(source)
    pair_key = (source, drug, cell)
    if drug:
        from pathdsp.structures import show_structure
        show_structure(drug)
    if submitted:
        try:
            raw_x = bundle.pair_features(drug, cell).reshape(1, -1)
            if source == "CCLE":
                predictions, x_scaled, shifted = infer_candidate_features(
                    raw_x, bundle.feature_names, source, [drug], model=model,
                    metadata=metadata, preprocessing=candidate_preprocessing,
                    drug_feature_sources=[drug_feature_source],
                    cell_feature_sources=[cell_feature_source],
                    target_sources=[cell_feature_source],
                )
            else:
                predictions, x_scaled, shifted = infer_features(raw_x, model, metadata)
            target_scale = 1.0
            target_mean = 0.0
            if source == "CCLE":
                target_reference = candidate_target_reference(
                    metadata, cell_feature_source, drug,
                    preferred_sources=(cell_feature_source, drug_feature_source),
                )
                if target_reference is not None:
                    target_scale = float(target_reference["scale"])
                    target_mean = float(target_reference["mean"])
            baseline_val = float(predict_scaled(model, np.zeros_like(x_scaled))[0]) * target_scale + target_mean
            mc_quick = None
            try:
                from pathdsp.uncertainty import mc_dropout
                mc_res = mc_dropout(model, x_scaled, passes=30, seed=42, target_scale=target_scale, target_mean=target_mean)
                mc_quick = {
                    "mean": float(mc_res["mean"][0]),
                    "sd": float(mc_res["sd"][0]),
                    "normal_low": float(mc_res["normal_low"][0]),
                    "normal_high": float(mc_res["normal_high"][0]),
                    "passes": 30,
                }
            except Exception:
                mc_quick = None
            st.session_state["prediction_result"] = {
                "key": pair_key,
                "predicted": float(predictions[0]),
                "baseline": baseline_val,
                "mc": mc_quick,
                "groups": {},
                "shifted": shifted,
                "revision": model_version,
            }
        except (KeyError, ValueError, RuntimeError) as exc:
            st.error(f"Prediction unavailable: {exc}")
            st.session_state.pop("prediction_result", None)
        else:
            try:
                group_values = exact_group_shap(model, x_scaled[0], metadata["feature_groups"])
                if source == "CCLE":
                    target_reference = candidate_target_reference(
                        metadata, cell_feature_source, drug,
                        preferred_sources=(cell_feature_source, drug_feature_source),
                    )
                    if target_reference is None:
                        raise ValueError("Candidate attribution scale is unavailable.")
                    group_values = {name: float(value) * float(target_reference["scale"]) for name, value in group_values.items()}
                st.session_state["prediction_result"]["groups"] = group_values
            except (KeyError, ValueError, RuntimeError) as exc:
                st.warning(f"Feature attribution unavailable: {exc}")
    saved_prediction = st.session_state.get("prediction_result", {})
    if saved_prediction.get("key") == pair_key and saved_prediction.get("revision") == model_version:
        predicted = saved_prediction["predicted"]
        if saved_prediction["shifted"]:
            st.warning("Some inputs are far outside training scaling. This distribution check is a heuristic, not an accuracy guarantee.")
        if hasattr(bundle, "observed_response_with_source"):
            observed_source, actual = bundle.observed_response_with_source(drug, cell)
        else:
            actual = bundle.observed_response(drug, cell)
            observed_source = source if actual is not None else None
        st.subheader(f"{drug} × {cell}")
        scope = pair_scope(
            cell_feature_source, drug, cell, candidate=(source == "CCLE")
        )
        st.caption(f"{source} · MSE-FNN research estimate · pair scope: {scope}")
        from pathdsp.readiness import research_applicability
        applicability=research_applicability(source,cross_source_pair,bool(saved_prediction['shifted']))
        st.markdown('**Research use: '+applicability['research_use_category']+'**')
        if applicability['distribution_warning']:
            st.warning('Feature-distribution warning: some input features differ substantially from fitting data. Prediction accuracy is not established for this profile.')
        if source == 'CCLE':
            st.caption('Evaluation limitation: the joint model held out cell IDs separately by source. An identity audit found some test cells represented in other-source training/validation, so this is not proof of globally unseen-cell performance. Details are in Prediction evidence.')
        if source == "CCLE" and ("fit cell line" in scope or "validation cell line" in scope):
            st.warning("This cell line was used in candidate fitting or checkpoint selection. This result is not a held-out accuracy check." + (" Its measured response is shown for context." if actual is not None else " No measured response is available for this pair."))
        from pathdsp.ic50 import concentration_from_target, ic50_zscore_summary
        actual = float(actual) if actual is not None and np.isfinite(actual) else None
        from pathdsp.biology import show_biological_evidence
        biology_summary,biology_table=show_biological_evidence(drug,cell,actual)
        comparable = actual is not None and observed_source == source and not cross_source_pair
        zscore_summary = ic50_zscore_summary(bundle, drug, predicted, actual)
        if actual is None:
            st.info(
                f"🧪 **Novel / Untested Pair (AI Prediction Only):** No wet-lab assay exists for **{drug} × {cell}** in the bundled GDSC/CCLE spreadsheets yet. "
                "The **Model estimate** on the left is BIOVYRA's live neural-network prediction for this untested combination."
            )
        if zscore_summary['relative_direction_agreement'].startswith('Disagreement:'):
            pz = zscore_summary.get("predicted_neglog10_ic50_zscore")
            oz = zscore_summary.get("observed_neglog10_ic50_zscore")
            if pz is not None and oz is not None and abs(pz) < 0.65 and abs(oz) < 0.65:
                st.info(
                    f"Both the prediction (Z = {pz:+.3f}) and lab measurement (Z = {oz:+.3f}) fall in the **Intermediate (Q25–Q75) band near this drug's average** "
                    f"— they simply lie slightly on opposite sides of the Z = 0.00 midline."
                )
            else:
                st.warning(zscore_summary['relative_direction_agreement'])
        from pathdsp.screening_ui import render_v8_pair_panel
        render_v8_pair_panel(
            bundle,
            drug,
            cell,
            predicted,
            actual if comparable else None,
            source=source,
            cross_source=cross_source_pair,
            mc_summary=saved_prediction.get("mc"),
        )
        for panel, heading, target, score_key in zip(
            st.columns(2), ("Model estimate (AI Prediction)", "Measured response (Wet-Lab Dataset)"), (predicted, actual),
            ("predicted_neglog10_ic50_zscore", "observed_neglog10_ic50_zscore"),
        ):
            with panel.container(border=True):
                st.markdown(f"#### {heading}")
                score = zscore_summary[score_key]
                missing_lbl = "Not tested in lab" if heading.startswith("Measured") else "Unavailable"
                st.metric("−log₁₀(IC50)", missing_lbl if target is None else f"{target:.3f}")
                st.metric("IC50 (μM assumed)", missing_lbl if target is None else f"{concentration_from_target(target):.4g}")
                st.metric("Relative IC50 Z-score", missing_lbl if score is None else f"{score:+.3f}")
                if score is not None:
                    st.caption("Computed on **−log₁₀(IC50)** (`Z = (y − μ_drug) / σ_drug`): **+ = more sensitive** (lower IC50) · **0 = drug average** · **− = more resistant** (higher IC50).")
                st.caption(zscore_summary['predicted_reference_quartile' if score_key.startswith('predicted') else 'observed_reference_quartile'])
                if target is None:
                    st.caption("This drug × cell pair has no wet-lab assay recorded in GDSC/CCLE — AI estimate shown at left.")
                elif score is None:
                    st.caption("No compatible reference for this drug.")
                elif abs(score) < 0.5:
                    side = "slightly more sensitive than average" if score > 0 else "slightly more resistant than average" if score < 0 else "at the drug average"
                    st.caption(f"Near drug average (Intermediate · {side})")
                else:
                    st.caption("Relatively sensitive (higher −log₁₀ IC50 / lower IC50 than drug average)" if score > 0 else "Relatively resistant (lower −log₁₀ IC50 / higher IC50 than drug average)")
        from pathdsp.lab_visuals import response_gauge, response_reference_distribution
        response_gauge(predicted, actual, zscore_summary['predicted_neglog10_ic50_zscore'],reference=zscore_summary,drug=drug,paired=True)
        with st.expander('📐 Q25/Q75 reference bands · Z-score and IC50 scales'):
            from pathdsp.ic50 import quartile_threshold_table
            thresholds = quartile_threshold_table(zscore_summary)
            st.caption('Lower IC50 means greater relative sensitivity. Below concentration Q25 is the lower quartile, Q25 through Q75 is intermediate, and above Q75 is the upper quartile. On −log₁₀(IC50), below Q25 points toward resistance and above Q75 toward sensitivity.')
            st.caption('Cutoffs use same-drug fitting measurements. When the selected pair has no assay result, only the prediction is positioned. Quartile bands describe relative response within this reference panel.')
            if thresholds.empty:
                st.info('Distinct same-drug quartiles are unavailable for this reference.')
            else:
                for cutoff in thresholds.to_dict('records'):
                    z = cutoff['Relative IC50 Z-score']
                    z_text = 'unavailable' if z is None else f'{z:+.3f}'
                    concentration = cutoff['IC50 (µM assumed)']
                    concentration_text = 'unavailable' if concentration is None else f'{concentration:.4g} µM (assumed)'
                    st.caption(f"{cutoff['Fitting-panel cut point']} · concentration Z {z_text} · "
                               f"{concentration_text} · {cutoff['Same cut point on model scale']} "
                               f"= {cutoff['−log10(IC50) at the same cut point']:.3f}")
                st.download_button('Download quartile thresholds',thresholds.to_csv(index=False),'quartile_thresholds.csv','text/csv')
                record_output(st.session_state,'quartiles',{'reference_thresholds':thresholds},{'drug':drug,'cell':cell,'reference_source':zscore_summary['ic50_zscore_reference_source']})
        st.caption(f"Reference: {zscore_summary.get('ic50_zscore_reference_source') or 'unavailable'}. Z-scores are standardized directly on the dataset & PathDSP target **−log₁₀(IC50)**: **positive (+)** is more sensitive (lower IC50), **0** is the same-drug average, and **negative (−)** is more resistant (higher IC50).")
        response_reference_distribution(zscore_summary['predicted_neglog10_ic50_zscore'],
                                        zscore_summary['ic50_zscore_reference_mean_log10'],
                                        zscore_summary['ic50_zscore_reference_sd_log10'],drug,
                                        zscore_summary['ic50_zscore_reference_source'])
        from pathdsp.uncertainty import show_mc_dropout
        show_mc_dropout(bundle,drug,cell,predicted,actual if comparable else None)
        from pathdsp.evidence import evidence_table
        evidence = evidence_table(
            source, drug, cell, saved_prediction["shifted"],
            scope_source=cell_feature_source, candidate=(source == "CCLE"),
            drug_feature_source=drug_feature_source, cell_feature_source=cell_feature_source,
            observed_response_source=observed_source,
        )
        with st.expander("Prediction evidence · provenance, applicability and uncertainty"):
            st.dataframe(evidence, hide_index=True, width="stretch")
        st.caption("Conversion to μM assumes the supplied target was formed from IC50 measured in μM. Check source assay metadata when interpreting concentration values.")
        if comparable:
            log_error = abs(predicted - actual)
            fold_error = float(np.power(10.0, min(log_error, 20)))
            st.info(f"Comparison with measurement: absolute log-scale error {log_error:.3f}; concentration difference {fold_error:.2f}×. A 1.0 difference on the log scale means a tenfold IC50 difference.")
            if log_error > 0.5:
                st.warning("This pair has a substantial prediction error. The measured value and model estimate are shown separately; this estimate should not be treated as an accurate replacement for the measurement.")
            if source == "GDSC":
                st.caption("This pair is part of the GDSC reference table used to develop the deployable model. Treat this row as a development-data illustration; use the held-out table and metrics for performance claims.")
        elif actual is not None:
            st.caption("Measurement and prediction use different source contexts. Comparison error is unavailable.")
        result = pd.DataFrame([{
            "dataset": source, "drug": drug, "cell": cell,
            "actual_neglog10_ic50": actual, "predicted_neglog10_ic50": predicted,
            "observed_response_source": observed_source,
            "actual_ic50_uM": None if actual is None else ic50_from_target(actual), "predicted_ic50_uM": ic50_from_target(predicted),
            "concentration_unit_status": "μM assumed from supplied target",
            "absolute_log_error": abs(predicted-actual) if comparable else None,
            "concentration_fold_error": float(10 ** min(abs(predicted-actual),20)) if comparable else None,
            **zscore_summary,
            "model_sha256": inference_model_sha256(source),
            "patient_health_status": "Unavailable — cell-line dataset; no patient records",
            "model_split": scope,
            "cross_source_features": cross_source_pair,
            "drug_feature_source": drug_feature_source,
            "cell_feature_source": cell_feature_source,
            "dose_duration_cost_status": "Not determined from cell-line IC50",
        }])
        from pathdsp.cell_context import cell_annotation
        cell_meta_info = cell_annotation(cell)
        for key,value in cell_meta_info.items(): result[key]=value
        for key,value in biology_summary.items(): result[key]=value
        for key,value in applicability.items(): result[key]=value
        mc_quick = saved_prediction.get("mc")
        from pathdsp.pair_report import build_pair_pdf_report, mc_stability_label, render_dual_shap_panel, short_sensitivity_badge
        if mc_quick:
            stab_label, stab_tone = mc_stability_label(mc_quick["sd"])
            st.markdown(
                f"""
                <div class="stability-banner" role="region" aria-label="Monte Carlo Dropout stability summary">
                  <div class="stab-tile"><small>MC Dropout Mean (30 passes)</small><strong>{mc_quick['mean']:+.4f}</strong></div>
                  <div class="stab-tile"><small>MC Standard Deviation (σ)</small><strong>{mc_quick['sd']:.4f}</strong></div>
                  <div class="stab-tile"><small>Approx. 95% Spread (μ ± 1.96σ)</small><strong>[{mc_quick['normal_low']:+.3f}, {mc_quick['normal_high']:+.3f}]</strong></div>
                  <div class="stab-tile stab-{stab_tone}"><small>MC Prediction Stability</small><strong>{stab_label}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("MC Stability (Stable: σ < 0.150, Moderately Stable: 0.150 ≤ σ < 0.205, Variable: σ ≥ 0.205) reflects consistency across 30 stochastic dropout passes; it is not clinical proof.")
        if submitted:
            from datetime import datetime, timezone
            from pathdsp.auth_store import save_analysis_record
            history_row = {
                "Time (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "Drug": drug, "Cell line": cell, "Cell-line name": cell_meta_info.get("cell_line_name"),
                "Model source": source, "Measurement source": observed_source,
                "Predicted -log10(IC50)": predicted, "Measured -log10(IC50)": actual,
                "Predicted IC50 (µM assumed)": ic50_from_target(predicted),
                "Measured IC50 (µM assumed)": None if actual is None else ic50_from_target(actual),
                "Prediction band": zscore_summary.get("predicted_reference_quartile"),
            }
            st.session_state["recent_predictions"] = [history_row, *st.session_state.get("recent_predictions", [])[:29]]
            try:
                mc_int = f"[{mc_quick['normal_low']:+.3f}, {mc_quick['normal_high']:+.3f}]" if mc_quick else ""
                mc_stab = mc_stability_label(mc_quick["sd"])[0] if mc_quick else ""
                save_analysis_record(
                    current_user()["email"],
                    "Prediction",
                    f"{drug} × {cell}",
                    dataset=source,
                    details=f"{cell_meta_info.get('cancer_type') or 'Cell line'} · {cell_meta_info.get('cell_line_name') or cell}",
                    key_score=float(predicted),
                    predicted_ic50_uM=ic50_from_target(predicted),
                    uncertainty_interval=mc_int,
                    mc_stability=mc_stab,
                    sensitivity_band=short_sensitivity_badge(
                        zscore_summary.get("predicted_reference_quartile"),
                        zscore_summary.get("predicted_ic50_zscore"),
                    ),
                )
            except Exception:
                pass
        record_output(st.session_state,'biology',{'biological_crosscheck':biology_table,'evidence_origin':pd.DataFrame([biology_summary])},{'drug':drug,'cell':cell})
        from pathdsp.workspace_report import record_output
        record_output(st.session_state,"predict",{"prediction_evidence":evidence,"prediction":result,"group_shap":pd.DataFrame({"feature_group":list(saved_prediction["groups"]),"shap_value":list(saved_prediction["groups"].values())})},{"dataset":source,"drug":drug,"cell":cell,"model_sha256":result.iloc[0]["model_sha256"]})
        dl_csv, dl_pdf = st.columns(2)
        dl_csv.download_button("Download this prediction (CSV)", result.to_csv(index=False), f"BIOVYRA_{drug}_{cell}.csv", "text/csv", use_container_width=True)
        pdf_bytes = build_pair_pdf_report(
            drug=drug,
            cell=cell,
            source=source,
            predicted=predicted,
            actual=actual if comparable else None,
            zscore_summary=zscore_summary,
            cell_meta=cell_meta_info,
            mc_summary=mc_quick,
            group_values=saved_prediction["groups"],
            model_sha256=str(result.iloc[0]["model_sha256"]),
        )
        dl_pdf.download_button(
            "📄 Download Precision Oncology Report (PDF)",
            pdf_bytes,
            f"BIOVYRA_{drug}_{cell}.pdf",
            "application/pdf",
            key=f"download_pair_pdf_{drug}_{cell}",
            use_container_width=True,
        )
        from pathdsp.ic50 import render_ic50_interpretation
        scale_tables = render_ic50_interpretation(bundle, drug, predicted, actual)
        record_output(st.session_state,"predict_scale",scale_tables,{"dataset":source,"drug":drug,"cell":cell,"model_sha256":result.iloc[0]["model_sha256"]})
        group_values = saved_prediction["groups"]
        if group_values:
            baseline_val = float(saved_prediction.get("baseline", predicted - sum(group_values.values())))
            render_dual_shap_panel(
                group_values,
                baseline_val,
                predicted,
                dark=st.session_state.get("dark_mode", False),
                key_prefix="predict_local",
            )
            st.caption("Positive SHAP contribution raises predicted −log10(IC50), corresponding to lower IC50 under the source transform. These are model associations, not causal effects.")

    st.markdown("---")
    with history_panel:
        history = st.session_state.get("recent_predictions", [])
        if history:
            recent = pd.DataFrame(history)
            st.caption("Most recent first. This history lasts for the current browser session.")
            st.dataframe(recent, hide_index=True, width="stretch")
            st.download_button("Download prediction history (CSV)", recent.to_csv(index=False),
                               "pathdsp_prediction_history.csv", "text/csv")
            if st.button("Clear prediction history"):
                st.session_state.pop("recent_predictions", None)
                st.rerun()
        else:
            st.caption("Completed predictions will appear here.")
    from pathdsp.comparison_ui import render_comparison, render_multi_cell_comparison, render_cell_line_ranking
    from pathdsp.screening_ui import render_wetlab_screening
    if drug and cell and pair_available:
        render_comparison(bundle, drug, cell)
        render_multi_cell_comparison(bundle, drug, cell)
        render_cell_line_ranking(bundle, drug)
        render_wetlab_screening(bundle, cell)
    else:
        st.caption("Matched-cell drug comparisons appear after choosing a compatible drug and cell line.")
    st.subheader("Batch predictions from a PathDSP-ready CSV/TSV")
    st.caption("The file must contain all model feature columns with the same definitions and units. Blank values (up to 20% per row) use the selected model's saved imputation values. CCLE rows need a drug identifier for per-drug response-scale reversal. Nonnumeric or infinite features are rejected. Limit: 2,048 rows / 20 MB.")
    from pathdsp.evaluation import sample_features
    example = sample_features(bundle)
    record_output(st.session_state,"predict_sample",{"populated_feature_sample":example},{"dataset":source,"model_sha256":inference_model_sha256(source)})
    st.download_button("Download populated feature example (CSV)", example.to_csv(index=False), "pathdsp_feature_example.csv", "text/csv")
    st.download_button("Download populated feature example (TSV)", example.to_csv(index=False, sep="\t"), "pathdsp_feature_example.tsv", "text/tab-separated-values")
    st.caption("The example contains five real drug–cell feature rows, every required model feature, and identifier columns. It can be uploaded directly. Response targets are deliberately excluded from model inputs.")
    uploaded = st.file_uploader("Upload feature rows", type=["csv", "tsv", "txt"], key="batch_upload", help="Uploads need all 1,031 model features with the same definitions and units as the released model.")
    if uploaded is not None:
        try:
            sep = "\t" if uploaded.name.lower().endswith((".tsv", ".txt")) else ","
            file_bytes = uploaded.getvalue()
            header_frame = pd.read_csv(BytesIO(file_bytes), sep=sep, nrows=0)
            declared_sources = []
            if "dataset" in header_frame.columns:
                declared_frame = pd.read_csv(BytesIO(file_bytes), sep=sep, usecols=["dataset"], nrows=2049)
                declared_sources = sorted(set(declared_frame["dataset"].dropna().astype(str).str.strip().str.upper()))
            if len(declared_sources) > 1 or (declared_sources and declared_sources[0] not in ("GDSC", "CCLE")):
                raise ValueError("Upload one source at a time and label it GDSC or CCLE in the dataset column.")
            batch_source = declared_sources[0] if declared_sources else source
            if batch_source == "CCLE":
                batch_model, batch_metadata, batch_preprocessing, _ = candidate_model_resource()
            else:
                batch_model, batch_metadata = get_deploy_model(tuple(gdsc_bundle.feature_names))
                batch_preprocessing = None
            input_frame, raw = read_feature_upload(file_bytes, sep, batch_metadata["feature_names"])
            if batch_source == "CCLE":
                if "drug" not in input_frame.columns:
                    raise ValueError("CCLE batch predictions need a drug identifier in every row so the candidate can reverse its per-drug response scaling.")
                batch_pred, _, shifted = infer_candidate_features(
                    raw, batch_metadata["feature_names"], batch_source,
                    input_frame["drug"].astype(str).tolist(), model=batch_model,
                    metadata=batch_metadata, preprocessing=batch_preprocessing,
                )
            else:
                batch_pred, _, shifted = infer_features(raw, batch_model, batch_metadata)
            out = input_frame.copy()
            if 'cell' in out.columns:
                from pathdsp.cell_context import cell_annotation
                annotations=pd.DataFrame([cell_annotation(value) for value in out['cell']],index=out.index)
                for key in annotations.columns: out[key]=annotations[key]
            out["predicted_neglog10_ic50"] = batch_pred
            out["predicted_ic50_uM_assuming_source_unit"] = np.power(10.0, -np.clip(batch_pred, -20, 20))
            if "drug" in out.columns:
                from pathdsp.ic50 import training_log_ic50_references, ic50_zscore_for_target, ic50_zscore_direction
                from pathdsp.inference import dataset_resource
                zscore_bundle = dataset_resource("GDSC") if batch_source == "CCLE" else bundle
                zscore_references = training_log_ic50_references(zscore_bundle)
                out["ic50_zscore_reference_source"] = [zscore_references.get(str(name).strip().casefold(), {}).get("source") for name in out["drug"]]
                out["predicted_ic50_zscore"] = [ic50_zscore_for_target(value, drug_name, zscore_references) for value, drug_name in zip(batch_pred, out["drug"])]
                out["predicted_sensitivity_position"] = [ic50_zscore_direction(value) for value in out["predicted_ic50_zscore"]]
                observed_column = next((name for name in ("observed_neglog10_ic50", "actual_neglog10_ic50", "resp") if name in out.columns), None)
                if observed_column is not None:
                    observed_targets = pd.to_numeric(out[observed_column], errors="coerce")
                    out["observed_ic50_zscore"] = [ic50_zscore_for_target(value, drug_name, zscore_references) for value, drug_name in zip(observed_targets, out["drug"])]
                    out["observed_sensitivity_position"] = [ic50_zscore_direction(value) for value in out["observed_ic50_zscore"]]
                from pathdsp.ic50 import quartile_summary
                measured_for_bands=observed_targets if observed_column is not None else [None]*len(out)
                band_records=[quartile_summary(value,actual,zscore_references.get(str(name).strip().casefold()))
                              for value,actual,name in zip(batch_pred,measured_for_bands,out['drug'])]
                if band_records:
                    for key in band_records[0]:out[key]=[record[key] for record in band_records]
            if shifted:
                st.warning("Some uploaded rows contain features far outside training scaling. Interpret predictions cautiously.")
            if "predicted_ic50_zscore" in out.columns:
                st.caption("IC50 z-scores compare each drug with its labeled fitting reference (GDSC by default; CCLE training cells for CCLE-only drugs) in log10(IC50) space, not raw μM space. They are unbounded: 0 is the reference mean and ±1 is one SD below or above. Below 0 is the lower-IC50 sensitivity direction; above 0 is the higher-IC50 resistance direction. This is a descriptive research scale, not a clinical cutoff.")
            from pathdsp.workspace_report import record_output
            record_output(st.session_state,"batch",{"batch_predictions":out},{"dataset":batch_source,"model_sha256":inference_model_sha256(batch_source)})
            st.caption(f"Showing the first {min(100, len(out)):,} rows of {len(out):,}. The download contains every row and its original model-split label where available.")
            st.dataframe(out.head(100), width="stretch")
            st.download_button("Download all predictions", out.to_csv(index=False), "pathdsp_batch_predictions.csv", "text/csv")
            st.download_button("Download predictions as JSON", out.to_json(orient="records", indent=2, double_precision=15), "pathdsp_batch_predictions.json", "application/json")
        except (ValueError, RuntimeError, OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(str(exc))

elif page == "Explorer":
    from pathdsp.explorer_history_ui import render_prediction_explorer
    render_prediction_explorer(get_dataset)

elif page == "History":
    from pathdsp.explorer_history_ui import render_history_hub
    render_history_hub()

elif page == "Evaluation":
    from pathdsp.evaluation_ui import render_evaluation
    render_evaluation(get_dataset, get_deploy_model)

elif page == "Explainability":
    st.title("🔎 Model explanations")
    guide_path = ROOT / "SHAP_INTERPRETATION_GUIDE.md"
    if guide_path.is_file():
        with st.expander("SHAP theory: what the values mean and how to read them", expanded=False):
            st.markdown(guide_path.read_text(encoding="utf-8"))
    else:
        st.info("SHAP values are model attributions relative to a baseline. Positive values raise predicted −log10(IC50), corresponding to lower predicted IC50; they are not causal effects.")
    try:
        bundle = get_dataset("GDSC")
        model, metadata = get_deploy_model(tuple(bundle.feature_names))
    except Exception as exc:
        st.error(f"Model or feature data are unavailable: {exc}")
        st.stop()
    catalogues={"GDSC":bundle,"CCLE":get_dataset("CCLE")}
    drugs, cells = searchable_catalogue_pair(catalogues, "explain")
    if not drugs or not cells:
        st.stop()
    drug = st.selectbox("Drug for local explanation", drugs, key="explain_drug")
    cell = st.selectbox("Cell line for local explanation", cells, key="explain_cell")
    source,bundle=resolve_catalogue_pair(catalogues,drug,cell)
    from pathdsp.cell_context import show_cell_context
    show_cell_context(cell)
    from pathdsp.inference import prepare_pair_context
    model,metadata,predictions,x_scaled,shifted,target_scale,target_mean=prepare_pair_context(bundle,drug,cell)
    predicted_target=float(predictions[0])
    baseline_target=float(predict_scaled(model,np.zeros_like(x_scaled))[0])*target_scale+target_mean
    if getattr(bundle,'is_cross_source',False):
        st.warning('This explanation describes an exploratory cross-source estimate. The exact combination has no matching held-out validation.')
    medians=np.asarray(metadata.get('imputation_medians',metadata.get('input_scaler_medians')),dtype=np.float32)
    means=np.asarray(metadata.get('scaler_means',metadata.get('input_scaler_means')),dtype=np.float32)
    scales=np.asarray(metadata.get('scaler_scales',metadata.get('input_scaler_scales')),dtype=np.float32)
    observed_target = bundle.observed_response(drug, cell)
    from pathdsp.biology import show_biological_evidence
    show_biological_evidence(drug,cell,observed_target)
    metric_cols = st.columns(3)
    metric_cols[0].metric("Predicted −log10(IC50)", f"{predicted_target:.3f}")
    metric_cols[1].metric("Predicted IC50 (μM)", f"{ic50_from_target(predicted_target):.4g}")
    if observed_target is not None:
        metric_cols[2].metric("Observed IC50 (μM)", f"{ic50_from_target(observed_target):.4g}")
    else:
        metric_cols[2].metric("Observed IC50", "Not available")
    from pathdsp.ic50 import ic50_zscore_summary
    zscore_summary = ic50_zscore_summary(bundle, drug, predicted_target, observed_target)
    zscore_cols = st.columns(2)
    zscore_cols[0].metric("Predicted Sensitivity Z-score (−log₁₀ IC50)", "Unavailable" if zscore_summary["predicted_neglog10_ic50_zscore"] is None else f"{zscore_summary['predicted_neglog10_ic50_zscore']:+.3f}")
    zscore_cols[1].metric("Observed Sensitivity Z-score (−log₁₀ IC50)", "Not tested in lab" if zscore_summary["observed_neglog10_ic50_zscore"] is None else f"{zscore_summary['observed_neglog10_ic50_zscore']:+.3f}")
    st.caption("Same-drug reference standardized directly on **−log₁₀(IC50)**: **positive (+)** = more sensitive (lower IC50), **0** = drug average, **negative (−)** = more resistant (higher IC50).")
    st.caption("Conversion assumes the supplied transformed target used μM. These cell-line model results are research outputs, not treatment advice.")
    group_values = exact_group_shap(model, x_scaled[0], metadata["feature_groups"])
    group_values={name:float(value)*target_scale for name,value in group_values.items()}
    group_frame = pd.DataFrame({"feature_group": group_values.keys(), "shap_value": group_values.values()})
    group_frame["absolute_shap"] = group_frame["shap_value"].abs()
    from pathdsp.interactive import group_waterfall
    show_gallery({'local_group_waterfall':group_waterfall(group_values,baseline_target,predicted_target)},dark=st.session_state.get('dark_mode',False))
    from pathdsp.lab_visuals import attribution_network
    attribution_network(group_values)
    from pathdsp.lab_visuals import gene_evidence_network
    gene_evidence_network(drug)
    st.dataframe(group_frame.sort_values("absolute_shap", ascending=False), width="stretch", hide_index=True)
    group_report = build_pair_shap_report(
        drug, cell, predicted_target, baseline_target, observed_target, group_values
    )
    st.markdown(group_report)
    from pathdsp.workspace_report import record_output
    record_output(st.session_state,"explainability",{"group_shap":group_frame,"ic50_zscore":pd.DataFrame([zscore_summary])},{"drug":drug,"cell":cell,"model_sha256":inference_model_sha256(source)},text=group_report)
    st.download_button("Download local SHAP interpretation report (.md)", group_report,
                       "local_shap_interpretation_report.md", "text/markdown", key="download_group_shap_report")
    with st.expander('Integrated Gradients · explanation cross-check'):
        st.caption('Inspired by DeepCCDS’s use of Integrated Gradients. This analysis attributes the current FNN to a standardized-zero reference. Positive contributions raise −log10(IC50). Compare feature rankings with SHAP and inspect the numerical completeness residual.')
        if st.button('Calculate Integrated Gradients'):
            from pathdsp.paper_extensions import integrated_gradients
            ig_table,ig_diagnostics=integrated_gradients(model,x_scaled[0],metadata['feature_names'],target_scale=target_scale)
            st.session_state['integrated_gradients_result']=((source,drug,cell,inference_model_sha256(source)),ig_table,ig_diagnostics)
        saved_ig=st.session_state.get('integrated_gradients_result')
        if saved_ig and saved_ig[0]==(source,drug,cell,inference_model_sha256(source)):
            _,ig_table,ig_diagnostics=saved_ig
            st.dataframe(ig_table.head(20),hide_index=True,width='stretch')
            st.caption(f"Prediction minus baseline {ig_diagnostics['prediction_minus_baseline']:.5f}; attribution sum {ig_diagnostics['attribution_sum']:.5f}; completeness residual {ig_diagnostics['completeness_residual']:.6g}.")
            if st.session_state.get("local_feature_shap_pair") == (source, drug, cell):
                from pathdsp.paper_extensions import compare_ig_vs_shap
                agree = compare_ig_vs_shap(ig_table, st.session_state["local_feature_shap_frame"])
                st.info(
                    f"**Cross-Explainer Consistency (DeepCCDS IG vs. PathDSP SHAP):** "
                    f"Pearson r = **{agree['pearson_r']:.3f}**, Spearman ρ = **{agree['spearman_rho']:.3f}**, "
                    f"Top-20 shared drivers = **{agree['top20_overlap_count']}/20**."
                )
            st.download_button('Download Integrated Gradients',ig_table.to_csv(index=False),'integrated_gradients.csv','text/csv')
            record_output(st.session_state,'integrated_gradients',{'integrated_gradients':ig_table,'integration_diagnostics':pd.DataFrame([ig_diagnostics])},{'drug':drug,'cell':cell,'model_sha256':inference_model_sha256(source)})

    if importlib.util.find_spec("shap"):
        if st.button("Calculate feature-level SHAP values for this pair", type="primary"):
            rng = np.random.default_rng(17)
            background_rows = rng.choice(len(bundle.meta), size=min(32, len(bundle.meta)), replace=False)
            background_raw = np.stack([
                bundle.pair_features(bundle.meta.iloc[i]["drug"], bundle.meta.iloc[i]["cell"])
                for i in background_rows
            ])
            background = standardize_transform(background_raw, medians, means, scales)
            try:
                if source == 'CCLE':
                    _,background,_=infer_candidate_features(background_raw,bundle.feature_names,bundle.name,[bundle.meta.iloc[i]['drug'] for i in background_rows])
                values = shap_feature_values(model, background, x_scaled[0], nsamples=64)*target_scale
                feature_frame = pd.DataFrame({"feature": metadata["feature_names"], "shap_value": values})
                st.session_state["local_feature_shap_pair"] = (source, drug, cell)
                st.session_state["local_feature_shap_frame"] = feature_frame
            except Exception as exc:
                st.error(f"Feature-level SHAP could not run: {exc}")
    else:
        st.info("Exact five-group SHAP is available now. Install the `shap` package to calculate feature-level Gradient SHAP values.")
    if st.session_state.get("local_feature_shap_pair") == (source, drug, cell):
        feature_frame = st.session_state["local_feature_shap_frame"]
        local_report = build_pair_shap_report(
            drug, cell, predicted_target, baseline_target, observed_target, group_values, feature_frame
        )
        st.subheader("Feature-level local explanation report")
        st.markdown(local_report)
        record_output(st.session_state,"explainability",{"feature_shap":feature_frame},{"drug":drug,"cell":cell,"model_sha256":inference_model_sha256(source)},text=local_report)
        categorized=feature_frame.assign(feature_group=feature_frame.feature.str.split('__').str[0].replace({'MUTNet':'MUT-Net','CNVNet':'CNV-Net'}))
        categories=sorted(categorized.feature_group.unique())
        selected_groups=st.multiselect('Filter feature SHAP by input type',categories,default=categories,key='shap_feature_group_filter')
        filtered=categorized[categorized.feature_group.isin(selected_groups)]
        count = st.selectbox("Number of contributing features", [10, 20], index=1)
        from pathdsp.milestone import METHOD_NOTES, describe_features
        top_features = describe_features(filtered).head(count)
        display_frame = top_features.sort_values('shap_value')
        if not display_frame.empty:
            st.caption(METHOD_NOTES['Interpreting pathway SHAP'])
            st.dataframe(top_features[['feature_label','feature_context','shap_value','ic50_effect','ic50_contribution_factor']],
                         hide_index=True,width='stretch')
            st.caption('The factor is 10 raised to the negative SHAP value. It expresses the size of this attribution on the IC50 scale.')
            show_gallery({'explain_feature_shap':attribution_chart(display_frame,'feature','shap_value',f'Feature SHAP · top {count}')},dark=st.session_state.get('dark_mode',False))
        else:
            st.caption('Select an input type to display contributions. The full SHAP download is retained.')
        record_output(st.session_state,'explainability',{'filtered_feature_shap_view':top_features},{'drug':drug,'cell':cell,'selected_groups':selected_groups,'top':count})
        st.download_button("Download local feature SHAP values (.csv)", describe_features(feature_frame).to_csv(index=False),
                           "feature_shap_values.csv", "text/csv", key="download_local_feature_shap")
        st.download_button("Download feature-level interpretation report (.md)", local_report,
                           "local_feature_shap_interpretation_report.md", "text/markdown", key="download_local_feature_report")

    feature_summary_path = OUTPUT_DIR / "global_feature_shap.csv"
    feature_figure_path = OUTPUT_DIR / "figures" / "feature_shap_global.png"
    if feature_summary_path.is_file():
        st.subheader("Global feature-level SHAP on sampled GDSC pairs")
        feature_summary = pd.read_csv(feature_summary_path)
        show_gallery({"global_feature_shap":attribution_chart(feature_summary.head(25),"feature","mean_absolute_shap","Global feature SHAP · top 25")},dark=st.session_state.get("dark_mode",False))
        st.dataframe(feature_summary.head(10), width="stretch", hide_index=True)
        st.download_button("Download global feature SHAP summary", feature_summary_path.read_bytes(),
                           "global_feature_shap.csv", "text/csv")
    global_path = OUTPUT_DIR / "global_group_shap.csv"
    if global_path.is_file():
        st.subheader("Global group importance on held-out examples")
        global_frame = pd.read_csv(global_path).sort_values("mean_absolute_group_shap")
        metrics_path = OUTPUT_DIR / "metrics.json"
        shap_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        feature_summary = pd.read_csv(feature_summary_path) if feature_summary_path.is_file() else pd.DataFrame()
        top_group = global_frame.sort_values("mean_absolute_group_shap", ascending=False).iloc[0]
        report_lines = [
            "## Global SHAP summary report",
            "",
            "SHAP values decompose model output relative to a baseline. Mean absolute values describe average contribution magnitude, while signed averages describe net direction and may hide mixed effects.",
            "",
            f"- The largest mean absolute **group-level** contribution in the saved holdout summary is **{top_group['feature_group']}** ({top_group['mean_absolute_group_shap']:.4f}).",
            "- The saved group summary is calculated on held-out examples with exact five-group Shapley values.",
        ]
        if not feature_summary.empty:
            top_features = feature_summary.head(5)
            sample_count = shap_metrics.get("feature_shap_examples", "the recorded sample")
            background_count = shap_metrics.get("feature_shap_background_examples", "the recorded background")
            method = shap_metrics.get("feature_shap_method", "Gradient SHAP / expected gradients")
            model_scope = shap_metrics.get("feature_shap_model", "see metrics.json for model scope")
            report_lines.extend([
                f"- Feature-level summary: **{method}**, using {sample_count} sampled GDSC pairs and {background_count} background pairs; model scope: {model_scope}.",
                "- Top feature labels by mean absolute SHAP in this sample: " + ", ".join(
                    f"`{row.feature}` ({row.mean_absolute_shap:.4f})" for row in top_features.itertuples(index=False)
                ) + ".",
                "- A feature's mean absolute SHAP is an importance magnitude, not a signed biological effect. Fingerprint bit labels require molecular mapping before they can be described as chemical fragments.",
            ])
        report_lines.extend([
            "",
            "These are model attributions, not causal findings. The sampled feature-level summary is exploratory and should be checked for stability across held-out folds and random seeds.",
        ])
        global_report = "\n".join(report_lines)
        st.markdown(global_report)
        record_output(st.session_state,"explainability",{"global_group_shap":global_frame,"global_feature_shap":feature_summary},{"model_sha256":artifact_digest(ARTIFACT_DIR/"model.pt")},text=global_report)
        show_gallery({'global_group_shap':attribution_chart(global_frame,'feature_group','mean_absolute_group_shap','Global group SHAP')},dark=st.session_state.get('dark_mode',False))
        st.download_button("Download global group SHAP summary", global_path.read_bytes(),
                           "global_group_shap.csv", "text/csv")
        st.download_button("Download global SHAP interpretation report (.md)", global_report,
                           "global_shap_interpretation_report.md", "text/markdown")

elif page == "Methods & deploy":
    st.title("📘 Methods, training and deployment")
    from pathdsp.lab_visuals import architecture_explorer
    architecture_explorer()
    st.markdown("### What the app implements")
    st.markdown(METHODS_SCIENCE)
    st.info("The active research checkpoint was trained with scripts/train_mse.py using Xavier initialization, AdamW and MSE loss. The evaluated checkpoint is served directly, with no final refit on held-out rows. The older train.py workflow remains a separate legacy experiment.")
    st.markdown("### Train or retrain")
    st.caption("Candidate training runs offline in a separate research directory. The serving application cannot overwrite the active checkpoint or its evaluation evidence.")
    col1, col2 = st.columns(2)
    epochs = col1.slider("Maximum epochs", 5, 100, 30, 5, key="research_epochs")
    split_mode = col2.selectbox("Holdout strategy", ["pair", "cell", "drug"], index=0,
                                help="Pair split matches the paper's random pair evaluation. Cell/drug holdouts probe harder generalization settings.",key="research_split")
    training_enabled = False
    record_output(st.session_state,"methods",{"training_configuration":pd.DataFrame([{"max_epochs":epochs,"split_mode":split_mode,"training_enabled":training_enabled}])},{"model_sha256":artifact_digest(ARTIFACT_DIR/"model.pt")})
    st.info("Serving mode: training is isolated from the application. Run the research validation scripts in a new output directory; review independent validation before promoting any candidate.")
    st.button("Train model and generate evaluation outputs", type="primary", disabled=True)
    st.code("python scripts/validate_research.py --output research/new-run\npython scripts/validate_fnn.py --directory research/new-run", language="bash")
    st.markdown("### Run locally")
    st.code("python -m venv .venv\n.venv\\Scripts\\Activate.ps1  # Windows\npip install -r requirements.txt\nstreamlit run app.py", language="powershell")
    st.markdown("### Deploy")
    st.markdown("1. Push the app files, `app_data/pathdsp_core.zip` and the trained `artifacts/` folder to a GitHub repository. Keep raw omics files and the full PPI bundle out of the deployment repo.\n2. In Streamlit Community Cloud, create an app from that repo and set the entry point to `app.py`.\n3. For a container deployment, build with the included `Dockerfile`; the app listens on port 8501.\n4. Share the published URL after checking it with the included sample drug and cell line.")
    st.markdown("### Research paper and upstream code")
    from pathdsp.screening_ui import render_research_papers_and_repo_card
    render_research_papers_and_repo_card(key_suffix="methods")
    st.markdown("Tang & Gottlieb, *Explainable drug sensitivity prediction through cancer pathway enrichment*, Scientific Reports (2021). The upstream code and MIT license are in `PathDSP-main/`.")
    st.markdown("This dashboard is a research prototype. Cell-line results do not establish patient benefit, causation or treatment choice. Patient data should not be uploaded.")


    with st.expander('🔬 Drug-effect bias audit · does the cell information matter?'):
        audit_path=ROOT/'outputs/drug_effect_audit/metrics.csv'
        if audit_path.is_file():
            st.caption('Retrospective saved-test diagnostics with training-only response baselines. Drug-normalized metrics probe variation within drugs. Cell-feature controls are inference perturbations, not retrained ablations or biological proof. Existing holdout/identity limitations remain.')
            audit_frame=pd.read_csv(audit_path)
            st.dataframe(audit_frame,hide_index=True,width='stretch')
            st.download_button('Download drug-effect audit',audit_frame.to_csv(index=False),'drug_effect_audit.csv','text/csv')
            chart=ROOT/'outputs/drug_effect_audit/baseline_comparison.png'
            if chart.is_file():st.image(str(chart),caption='Original and drug-relative performance; R² is not clinical accuracy.')
        else:
            st.caption('Run scripts/audit_drug_effects.py offline to generate the audit; serving predictions are unchanged.')

    from pathdsp.project_scope import future_scope_table,paper_coverage_table,enhancement_table
    with st.expander('🧩 Base paper and current platform · additions and evidence limits'):
        st.dataframe(enhancement_table(),hide_index=True,width='stretch')
    candidate_path=ROOT/'research/fnn_xgboost_candidate_20261110'
    if (candidate_path/'protocol.json').is_file():
        with st.expander('🧪 Separate FNN–XGBoost research experiment'):
            st.dataframe(pd.read_csv(candidate_path/'summary.csv'),hide_index=True,width='stretch')
            st.caption('Fresh models on a cell-disjoint GDSC fit/tune/calibration/test split. Blend weights were selected on tuning cells. Retrospective research, not independent final validation; no serving model was replaced. Nominal 90% calibration intervals achieved about 87.4% coverage on these test cells.')
    from pathdsp.research_workflows import render_workflows
    render_workflows()
    with st.expander('📋 What is reproduced from the base paper?'):
        st.dataframe(paper_coverage_table(),hide_index=True,width='stretch')
        st.caption('Serving checkpoints use fixed holdouts. Repeated tenfold CV, exhaustive leave-one-out refits and historical raw-feature regeneration are not claimed complete.')

# A shared glossary is reachable from every research section.
from pathdsp.glossary import show_glossary
show_glossary()
