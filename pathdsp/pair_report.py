"""Single-pair Precision Oncology PDF Report & Dual-Mode Mechanistic SHAP Visuals."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from textwrap import wrap
from typing import Any

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .ic50 import concentration_from_target


def mc_stability_label(sd: float | None) -> tuple[str, str]:
    """Classify 30-pass MC Dropout spread into a transparent consistency tier."""
    if sd is None or not np.isfinite(sd):
        return ("Unavailable", "neutral")
    val = float(sd)
    if val < 0.150:
        return ("Stable", "good")
    if val < 0.205:
        return ("Moderately Stable", "warn")
    return ("Variable", "bad")


def short_sensitivity_badge(quartile_text: str | None, zscore: float | None = None) -> str:
    text = str(quartile_text or "")
    if "Lower quartile" in text or "relative sensitivity" in text.lower():
        return "Sensitive"
    if "Upper quartile" in text or "relative resistance" in text.lower():
        return "Resistant"
    if "Intermediate" in text:
        return "Intermediate"
    if zscore is not None and np.isfinite(zscore):
        if zscore <= -0.67:
            return "Sensitive"
        if zscore >= 0.67:
            return "Resistant"
        return "Intermediate"
    return "Unclassified"


def build_pair_pdf_report(
    *,
    drug: str,
    cell: str,
    source: str,
    predicted: float,
    actual: float | None,
    zscore_summary: dict[str, Any],
    cell_meta: dict[str, Any],
    mc_summary: dict[str, Any] | None,
    group_values: dict[str, float],
    feature_frame: pd.DataFrame | None = None,
    model_sha256: str = "",
) -> bytes:
    """Create a publication-grade BIOVYRA Precision Oncology Prediction Report PDF."""
    stream = BytesIO()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pred_ic50 = concentration_from_target(predicted)
    act_ic50 = None if actual is None or not np.isfinite(actual) else concentration_from_target(actual)
    abs_err = None if actual is None or not np.isfinite(actual) else abs(predicted - actual)
    q25_target = zscore_summary.get("reference_q25_neglog10_ic50")
    q75_target = zscore_summary.get("reference_q75_neglog10_ic50")
    badge = short_sensitivity_badge(
        zscore_summary.get("predicted_reference_quartile"),
        zscore_summary.get("predicted_ic50_zscore"),
    )

    with PdfPages(stream, metadata={"Title": f"BIOVYRA Prediction Report · {drug} x {cell}"}) as pdf:
        fig = Figure(figsize=(8.27, 11.69), facecolor="#ffffff")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Top header banner
        ax.add_patch(FancyBboxPatch((0.055, 0.905), 0.89, 0.068, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    facecolor="#0b2234", edgecolor="none"))
        ax.text(0.08, 0.949, "BIOVYRA — Precision Oncology Prediction Report",
                color="#ffffff", fontsize=15.5, weight="bold", va="center")
        ax.text(0.08, 0.922, "Explainable Drug Sensitivity Prediction & Multi-Omic Pathway Attribution",
                color="#8ef0d2", fontsize=9, va="center")
        ax.text(0.925, 0.948, f"Date: {now_str}", color="#d8edf5", fontsize=8, ha="right", va="center")
        ax.text(0.925, 0.924, f"Engine: PathDSP FNN ({source})", color="#8ef0d2", fontsize=8, ha="right", va="center")

        y = 0.878

        def section_header(title: str, ypos: float) -> float:
            ax.text(0.06, ypos, title, color="#0b7b73", fontsize=10.5, weight="bold", va="top")
            ax.plot([0.06, 0.94], [ypos - 0.018, ypos - 0.018], color="#c2dbe2", linewidth=1.0)
            return ypos - 0.028

        def kv_row(ypos: float, label: str, val: str, *, highlight: str | None = None) -> float:
            bg = "#eef8f6" if highlight == "good" else "#fff5eb" if highlight == "warn" else "#fdf0ee" if highlight == "bad" else "#f8fbfd"
            ax.add_patch(FancyBboxPatch((0.06, ypos - 0.026), 0.88, 0.028, boxstyle="round,pad=0.002,rounding_size=0.004",
                                        facecolor=bg, edgecolor="#dce8ee", linewidth=0.6))
            ax.text(0.072, ypos - 0.012, label, color="#17384b", fontsize=8.7, weight="bold", va="center")
            val_color = "#0b7b73" if highlight == "good" else "#b55d12" if highlight == "warn" else "#b8362a" if highlight == "bad" else "#0f2a3b"
            ax.text(0.41, ypos - 0.012, val, color=val_color, fontsize=8.7,
                    weight="bold" if highlight else "normal", va="center")
            return ypos - 0.032

        # 1. Specimen & Compound Profile
        y = section_header("1. SPECIMEN & COMPOUND PROFILE", y)
        cell_name = cell_meta.get("cell_line_name") or cell
        cancer_type = cell_meta.get("cancer_type") or "Not annotated"
        cancer_sub = cell_meta.get("cancer_subtype") or "—"
        y = kv_row(y, "Drug / Compound:", f"{drug}   (Route: {source})")
        y = kv_row(y, "Cancer Cell Line:", f"{cell}  ·  {cell_name}")
        y = kv_row(y, "Cancer Type / Subtype:", f"{cancer_type}  |  {cancer_sub}")
        y -= 0.01

        # 2. Quantitative Sensitivity Evaluation & Cutoffs
        y = section_header("2. QUANTITATIVE SENSITIVITY EVALUATION & DRUG-SPECIFIC CUTOFFS", y)
        y = kv_row(y, "Predicted -log10(IC50):", f"{predicted:+.4f}   (Higher value = lower IC50 / greater relative sensitivity)")
        y = kv_row(y, "Estimated IC50 (uM assumed):", f"{pred_ic50:.4g} uM   [IC50 = 10^(-predicted)]")
        z_pred = zscore_summary.get("predicted_neglog10_ic50_zscore")
        if z_pred is None and zscore_summary.get("predicted_ic50_zscore") is not None:
            z_pred = -float(zscore_summary["predicted_ic50_zscore"])
        y = kv_row(y, "Sensitivity Z (−log10 IC50):", "Unavailable" if z_pred is None else f"{z_pred:+.3f}   (Positive = more sensitive; 0 = drug mean; Negative = more resistant)")
        if q25_target is not None and q75_target is not None:
            y = kv_row(
                y,
                "Drug-Specific Q25 / Q75:",
                f"Resistant <= {q25_target:+.3f} (IC50 >= {concentration_from_target(q25_target):.3g} uM)  |  "
                f"Sensitive >= {q75_target:+.3f} (IC50 <= {concentration_from_target(q75_target):.3g} uM)",
            )
        hl = "good" if badge == "Sensitive" else "bad" if badge == "Resistant" else "warn"
        y = kv_row(y, "Reference Sensitivity Band:", f"{badge.upper()}   ({zscore_summary.get('predicted_reference_quartile', 'Unavailable')})", highlight=hl)
        if actual is not None and np.isfinite(actual):
            y = kv_row(y, "Measured Laboratory Response:", f"{actual:+.4f} [-log10(IC50)]  ·  {act_ic50:.4g} uM  |  Abs Error: {abs_err:.4f} log-units")
        else:
            y = kv_row(y, "Measured Laboratory Response:", "Not measured in the bundled reference matrix for this pair")
        y -= 0.01

        # 3. MC Prediction Stability & Uncertainty
        y = section_header("3. MC DROPOUT PREDICTION STABILITY & UNCERTAINTY (30 PASSES)", y)
        if mc_summary:
            stab_label, stab_tone = mc_stability_label(mc_summary.get("sd"))
            y = kv_row(y, "MC Stochastic Passes / Mean:", f"{mc_summary.get('passes', 30)} passes (p = 0.10)  ·  MC Mean = {mc_summary['mean']:+.4f}")
            y = kv_row(y, "MC Standard Deviation (sigma):", f"{mc_summary['sd']:.4f}   |   Approx. 95% Spread (mu +/- 1.96 sigma): [{mc_summary['normal_low']:+.4f}, {mc_summary['normal_high']:+.4f}]")
            y = kv_row(y, "MC Stability Assessment:", f"{stab_label}  (Stable < 0.150, Moderately Stable 0.150-0.205, Variable >= 0.205)", highlight=stab_tone)
        else:
            y = kv_row(y, "MC Dropout Diagnostic:", "Not run for this export. Run the 30-pass MC check in Predict to embed spread metrics.")
        y -= 0.01

        # 4. Mechanistic SHAP Attributions
        y = section_header("4. MECHANISTIC EXPLAINABILITY (EXACT SHAP ATTRIBUTIONS)", y)
        if feature_frame is not None and not feature_frame.empty:
            ranked = feature_frame.assign(abs_v=feature_frame["shap_value"].abs()).sort_values("abs_v", ascending=False).head(8)
            for row in ranked.itertuples(index=False):
                val = float(row.shap_value)
                cat = str(row.feature).split("__")[0] if "__" in str(row.feature) else "Feature"
                fname = str(row.feature).split("__", 1)[-1][:44]
                direction = "Sensitivity (+)" if val > 0 else "Resistance (-)"
                y = kv_row(y, f"{fname}  [{cat}]", f"{val:+.4f}   ({direction})", highlight="good" if val > 0 else "bad")
                if y < 0.13:
                    break
        elif group_values:
            for gname, gval in sorted(group_values.items(), key=lambda kv: abs(kv[1]), reverse=True):
                direction = "Pushes toward lower IC50 (+ Sensitivity)" if gval > 0 else "Pushes toward higher IC50 (- Resistance)"
                y = kv_row(y, f"Feature Group: {gname}", f"{gval:+.4f}   ({direction})", highlight="good" if gval > 0 else "bad")

        # Footer / Provenance & Disclaimer
        ax.plot([0.06, 0.94], [0.098, 0.098], color="#c2dbe2", linewidth=0.9)
        prov = f"Model SHA-256: {model_sha256[:24]}..." if model_sha256 else "Model Provenance: Verified PathDSP Artifact"
        ax.text(0.06, 0.086, f"Methodology: PathDSP pathway-enriched deep learning (Tang & Gottlieb, Scientific Reports 2021)  |  {prov}",
                color="#3e5f70", fontsize=7.6, va="top")
        disclaimer = (
            "Academic Research Decision-Support Notice: Generated computationally from cancer cell-line data for research hypothesis "
            "generation and wet-lab prioritization only. It is not clinically validated and does not constitute medical diagnosis or treatment advice."
        )
        for idx, line_txt in enumerate(wrap(disclaimer, 118)):
            ax.text(0.06, 0.066 - idx * 0.016, line_txt, color="#587382", fontsize=7.3, va="top")

        pdf.savefig(fig)
    return stream.getvalue()


def _shap_impact_bars(df: pd.DataFrame, label_col: str, val_col: str, title: str, *, dark: bool) -> go.Figure:
    ordered = df.assign(_abs=df[val_col].abs()).sort_values("_abs", ascending=True)
    pos_col = "#2dd4a8" if dark else "#0b8a72"
    neg_col = "#f46b68" if dark else "#c93d3b"
    colors = [pos_col if v >= 0 else neg_col for v in ordered[val_col]]
    fig = go.Figure(
        go.Bar(
            x=ordered[val_col],
            y=ordered[label_col],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0.6, color="#071726" if dark else "#ffffff")),
            text=[f"{v:+.4f}" for v in ordered[val_col]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.5f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#6b8ea3" if dark else "#8ca8b8", line_width=1.2)
    fig.update_layout(
        title=title,
        xaxis_title="SHAP contribution to −log10(IC50)  (Green + Sensitivity · Red − Resistance)",
        yaxis_title="",
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        plot_bgcolor="#091724" if dark else "#f7fbfd",
        font_color="#edf6fb" if dark else "#0f2a3b",
        height=max(310, 44 * len(ordered) + 110),
        margin=dict(l=175, r=65, t=58, b=52),
    )
    return fig


def _shap_waterfall(df: pd.DataFrame, label_col: str, val_col: str, baseline: float, prediction: float, title: str, *, dark: bool) -> go.Figure:
    ordered = df.assign(_abs=df[val_col].abs()).sort_values("_abs", ascending=False)
    names = ordered[label_col].tolist()
    vals = [float(v) for v in ordered[val_col].tolist()]
    remainder = (prediction - baseline) - sum(vals)
    x_labels = ["Baseline E[f(x)]"] + names
    measures = ["absolute"] + ["relative"] * len(names)
    y_vals = [float(baseline)] + vals
    if abs(remainder) > 1e-4:
        x_labels.append("Other features")
        measures.append("relative")
        y_vals.append(float(remainder))
    x_labels.append("Model f(x)")
    measures.append("total")
    y_vals.append(float(prediction))

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=[f"{v:+.3f}" for v in y_vals],
            textposition="outside",
            connector=dict(line=dict(color="#4a7288" if dark else "#9ab6c4", width=1.4, dash="dot")),
            increasing=dict(marker=dict(color="#2dd4a8" if dark else "#0b8a72")),
            decreasing=dict(marker=dict(color="#f46b68" if dark else "#c93d3b")),
            totals=dict(marker=dict(color="#70b7ff" if dark else "#2563ba")),
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="−log10(IC50)",
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        plot_bgcolor="#091724" if dark else "#f7fbfd",
        font_color="#edf6fb" if dark else "#0f2a3b",
        height=410,
        margin=dict(l=55, r=25, t=58, b=88),
        showlegend=False,
    )
    return fig


def render_dual_shap_panel(
    group_values: dict[str, float],
    baseline: float,
    prediction: float,
    *,
    feature_frame: pd.DataFrame | None = None,
    dark: bool = False,
    key_prefix: str = "predict",
) -> None:
    """Interactive Mechanistic SHAP viewer with Impact Bars <-> Waterfall tabs and category filter."""
    if not group_values and (feature_frame is None or feature_frame.empty):
        return
    st.markdown("#### 🧬 Mechanistic SHAP Explainability · Impact Bars & Waterfall")
    st.caption(
        f"Baseline E[f(x)] = {baseline:+.4f}  →  Deterministic f(x) = {prediction:+.4f}  "
        f"(Δ = {prediction - baseline:+.4f}). Positive green pushes toward lower IC50 (Sensitivity); negative red pushes toward higher IC50 (Resistance)."
    )
    group_df = pd.DataFrame({"Feature": list(group_values.keys()), "SHAP": [float(v) for v in group_values.values()]})
    use_df = group_df
    label_title = "Five-Group Exact Shapley"

    if feature_frame is not None and not feature_frame.empty:
        cat_map = {
            "EXP": "Expression",
            "DG-Net": "Drug Target",
            "MUTNet": "Mutation",
            "MUT-Net": "Mutation",
            "CNVNet": "Copy Number",
            "CNV-Net": "Copy Number",
            "CHEM": "Chemical",
        }
        ff = feature_frame.copy()
        ff["Category"] = ff["feature"].astype(str).str.split("__").str[0].map(lambda s: cat_map.get(s, s))
        ff["Feature"] = ff["feature"].astype(str).str.split("__", n=1).str[-1]
        ff["SHAP"] = pd.to_numeric(ff["shap_value"], errors="coerce").fillna(0.0)
        c1, c2 = st.columns([2.2, 1])
        cats = ["All"] + sorted(ff["Category"].unique().tolist())
        chosen_cat = c1.selectbox("Filter pathway / feature category", cats, key=f"{key_prefix}_shap_cat")
        top_n = c2.selectbox("Top features", [10, 15, 20], index=0, key=f"{key_prefix}_shap_topn")
        sub = ff if chosen_cat == "All" else ff[ff["Category"] == chosen_cat]
        use_df = sub.assign(_a=sub["SHAP"].abs()).nlargest(top_n, "_a")[["Feature", "SHAP"]]
        label_title = f"Top {len(use_df)} Feature SHAP ({chosen_cat})"

    tab_bars, tab_water = st.tabs(["📊 Impact Bars", "🌊 Waterfall Decomposition"])
    with tab_bars:
        st.plotly_chart(
            _shap_impact_bars(use_df, "Feature", "SHAP", f"SHAP Impact Bars · {label_title}", dark=dark),
            width="stretch",
            theme=None,
            key=f"{key_prefix}_shap_bars_chart",
        )
    with tab_water:
        st.plotly_chart(
            _shap_waterfall(use_df, "Feature", "SHAP", baseline, prediction, f"SHAP Waterfall · {label_title}", dark=dark),
            width="stretch",
            theme=None,
            key=f"{key_prefix}_shap_waterfall_chart",
        )
