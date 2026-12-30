"""Interactive 3D oncology visualizations with smooth orbit animation for Light & Dark modes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def add_3d_orbit_controls(
    fig: go.Figure,
    *,
    dark: bool = False,
    radius: float = 1.9,
    elevation: float = 0.72,
    steps: int = 36,
) -> go.Figure:
    """Attach pure-Plotly Play/Pause 3D camera orbit animation (zero CDN/external JS)."""
    angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    frames = [
        go.Frame(
            name=f"orbit_{i}",
            layout=dict(
                scene_camera=dict(
                    eye=dict(
                        x=float(radius * np.cos(theta)),
                        y=float(radius * np.sin(theta)),
                        z=float(elevation + 0.14 * np.sin(theta * 2)),
                    )
                )
            ),
        )
        for i, theta in enumerate(angles)
    ]
    fig.frames = frames
    fig.update_layout(meta={"orbit3d": True})
    return fig


def screening_landscape_3d(frame: pd.DataFrame, cell_label: str, *, dark: bool = False) -> go.Figure:
    """3D interactive landscape of all screened drugs for a selected cancer cell line."""
    data = frame.copy()
    # Unified Sensitivity Z on -log10(IC50) scale: positive (+) = more sensitive, negative (-) = more resistant
    z_scores = -pd.to_numeric(data.get("predicted_ic50_zscore"), errors="coerce").fillna(0.0).to_numpy(float)
    neglog = pd.to_numeric(data["predicted_neglog10_ic50"], errors="coerce").to_numpy(float)
    ranks = np.arange(1, len(data) + 1, dtype=float)
    ic50_um = pd.to_numeric(data["predicted_ic50_uM_assuming_source_unit"], errors="coerce").to_numpy(float)
    tiers = data["wetlab_priority_tier"].astype(str).tolist()
    drugs = data["drug"].astype(str).tolist()
    quartiles = data["predicted_reference_quartile"].fillna("Unavailable").astype(str).tolist()

    fig = go.Figure()
    # Vertical drop stems from each compound down to the z=0 reference plane for strong 3D depth perception
    sx, sy, sz = [], [], []
    for r, yv, zv in zip(ranks, neglog, z_scores):
        sx.extend([r, r, None])
        sy.extend([yv, yv, None])
        sz.extend([0.0, zv, None])
    fig.add_trace(
        go.Scatter3d(
            x=sx,
            y=sy,
            z=sz,
            mode="lines",
            line=dict(color="rgba(103,243,202,0.28)" if dark else "rgba(11,123,115,0.28)", width=2),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Main 3D drug markers (positive Z = relatively sensitive -> vibrant teal/emerald; negative Z = resistant -> coral)
    fig.add_trace(
        go.Scatter3d(
            x=ranks,
            y=neglog,
            z=z_scores,
            mode="markers",
            name="Screened drugs",
            marker=dict(
                size=np.clip(7.5 + 2.0 * np.clip(z_scores, -2.5, 2.5), 4.5, 11.5),
                color=z_scores,
                colorscale=[
                    [0.0, "#f26b5e" if dark else "#c23b2b"],
                    [0.35, "#f0b95b" if dark else "#c97a16"],
                    [0.65, "#59b6ff" if dark else "#2563ba"],
                    [1.0, "#10d9a7" if dark else "#067d6b"],
                ],
                reversescale=False,
                opacity=0.92,
                line=dict(width=0.6, color="#061420" if dark else "#ffffff"),
                colorbar=dict(title="Sensitivity Z<br>(−log10 IC50)"),
            ),
            customdata=np.column_stack([drugs, ic50_um, quartiles, tiers]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Sensitivity Rank: #%{x:.0f}<br>"
                "Predicted −log10(IC50): %{y:.3f}<br>"
                "Predicted IC50: %{customdata[1]:.4g} μM (assumed)<br>"
                "Sensitivity Z (−log10 IC50): %{z:+.3f}<br>"
                "Band: %{customdata[2]}<br>"
                "Tier: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    # Highlight top 5 candidate drugs with text callouts in 3D space
    top_n = min(5, len(data))
    fig.add_trace(
        go.Scatter3d(
            x=ranks[:top_n],
            y=neglog[:top_n],
            z=z_scores[:top_n],
            mode="text",
            text=drugs[:top_n],
            textposition="top center",
            textfont=dict(size=10, color="#9dfae0" if dark else "#095e58"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    bg_plane = "#0a1f2e" if dark else "#f2f8fb"
    grid_col = "#24475b" if dark else "#c5dae5"
    axis = dict(backgroundcolor=bg_plane, gridcolor=grid_col, showbackground=True)
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=540,
        title=f"3D In Silico Candidate Landscape · {cell_label} ({len(data)} compounds)",
        scene=dict(
            xaxis=dict(axis, title="Sensitivity Rank (1 = lowest IC50)"),
            yaxis=dict(axis, title="Predicted −log10(IC50)"),
            zaxis=dict(axis, title="Sensitivity Z (+ = Sensitive · − = Resistant)"),
            camera=dict(eye=dict(x=1.65, y=1.55, z=0.72)),
        ),
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        font_color="#edf6fb" if dark else "#0f2a3b",
        margin=dict(l=0, r=0, t=58, b=0),
        uirevision="screening-landscape-3d",
    )
    return add_3d_orbit_controls(fig, dark=dark, radius=1.95, elevation=0.74)


RESEARCH_PROGRESSION = [
    {"Stage": "v1 · Live Serving FNN (80/20)", "Protocol": "GDSC 80/20 holdout (7,547 pairs)", "MAE": 0.3097, "MSE": 0.1761, "RMSE": 0.4197, "R2": 0.8800, "PCC": 0.9385, "Spearman": 0.9144},
    {"Stage": "v2 · Upgraded FNN (80/20)", "Protocol": "GDSC 80/20 holdout (7,547 pairs)", "MAE": 0.3074, "MSE": 0.1755, "RMSE": 0.4189, "R2": 0.8805, "PCC": 0.9388, "Spearman": None},
    {"Stage": "Codex 10-Fold GPU FNN Blend", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2869, "MSE": 0.1502, "RMSE": 0.3875, "R2": 0.8964, "PCC": 0.9469, "Spearman": None},
    {"Stage": "Reproduced PathDSP Author FNN", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2783, "MSE": 0.1429, "RMSE": 0.3780, "R2": 0.9014, "PCC": 0.9494, "Spearman": 0.9259},
    {"Stage": "PathDSP v3 · GatedDAE + GraphMF + KRR", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2608, "MSE": 0.1250, "RMSE": 0.3536, "R2": 0.9137, "PCC": 0.9559, "Spearman": None},
    {"Stage": "PathDSP v4 · SWA + Dual-ARD + EASE + XGB", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2593, "MSE": 0.1243, "RMSE": 0.3525, "R2": 0.9142, "PCC": 0.9562, "Spearman": None},
    {"Stage": "PathDSP v5 · DiffBiAxial + GP-ARD + EB", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2580, "MSE": 0.1226, "RMSE": 0.3502, "R2": 0.9154, "PCC": 0.9568, "Spearman": 0.9356},
    {"Stage": "PathDSP v6 · Bi-Level EB + Super-ARD", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2579, "MSE": 0.1227, "RMSE": 0.3503, "R2": 0.9153, "PCC": 0.9567, "Spearman": 0.9356},
    {"Stage": "Super-Ensemble (v5 + v6 Bi-Level EB)", "Protocol": "GDSC 10-fold CV (37,732 pairs)", "MAE": 0.2560, "MSE": 0.1207, "RMSE": 0.3475, "R2": 0.9167, "PCC": 0.9574, "Spearman": 0.9365},
    {"Stage": "Biovyra v7 · 5×10 CV 5-Paper Fusion", "Protocol": "GDSC 5×10-fold CV (37,732 pairs)", "MAE": 0.2521, "MSE": 0.1172, "RMSE": 0.3423, "R2": 0.9191, "PCC": 0.9587, "Spearman": 0.9384},
    {"Stage": "Biovyra v8 · Offline 5×10-Fold Ensemble", "Protocol": "GDSC 5×10-fold bagged CV + Aux9 + Matérn (37,732)", "MAE": 0.2515, "MSE": 0.1164, "RMSE": 0.3412, "R2": 0.9196, "PCC": 0.9590, "Spearman": 0.9385},
    {"Stage": "PathDSP Historical Reference (153 drugs)", "Protocol": "Published 5×10-fold CV (non-matched 153-drug cohort, ±0.02)", "MAE": 0.2400, "MSE": 0.1225, "RMSE": 0.3500, "R2": 0.9200, "PCC": 0.9600, "Spearman": None},
]


def benchmark_progression_chart(*, dark: bool = False) -> go.Figure:
    """Interactive progression chart showing RMSE & MAE improvement from v1 through Biovyra v8."""
    df = pd.DataFrame(RESEARCH_PROGRESSION[:-1])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Stage"],
            y=df["RMSE"],
            mode="lines+markers+text",
            name="RMSE (lower is better)",
            text=[f"{v:.4f}" for v in df["RMSE"]],
            textposition="top center",
            line=dict(color="#67f3ca" if dark else "#0b7b73", width=3),
            marker=dict(size=10, line=dict(width=1.5, color="#061420" if dark else "#ffffff")),
            hovertemplate="<b>%{x}</b><br>RMSE: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Stage"],
            y=df["MAE"],
            mode="lines+markers",
            name="MAE (lower is better)",
            line=dict(color="#70b7ff" if dark else "#2563ba", width=2.5, dash="dot"),
            marker=dict(size=8),
            hovertemplate="<b>%{x}</b><br>MAE: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=0.3500,
        line_dash="dash",
        line_color="#ffb580" if dark else "#c95b38",
        annotation_text="Historical PathDSP Published RMSE (0.35 ± 0.02, 153 drugs)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=0.2400,
        line_dash="dot",
        line_color="#b69cff" if dark else "#6d4fc2",
        annotation_text="Historical PathDSP Published MAE (0.24 ± 0.02, 153 drugs)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=420,
        title="Model Iteration Summary · Serving FNN → Biovyra v8 Offline Ensemble (Separate Protocols Labeled)",
        yaxis_title="Error on −log10(IC50) scale",
        xaxis_tickangle=-24,
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        plot_bgcolor="#0a1825" if dark else "#f7fbfd",
        font_color="#edf6fb" if dark else "#0f2a3b",
        margin=dict(l=45, r=25, t=65, b=125),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return fig


def top_drugs_diverging_chart(frame: pd.DataFrame, cell_label: str, *, dark: bool = False) -> go.Figure:
    """Side-by-side Predicted vs Measured sensitivity chart for top & bottom compounds on one cell line."""
    top_k = frame.head(8)
    bot_k = frame.tail(4) if len(frame) > 12 else pd.DataFrame()
    sub = pd.concat([top_k, bot_k], ignore_index=True).drop_duplicates(subset=["drug"])
    sub = sub.sort_values("predicted_neglog10_ic50", ascending=True)
    fig = go.Figure()
    bar_colors = [
        ("#2dd4a8" if dark else "#0b8a72") if z <= 0 else ("#f46b68" if dark else "#c93d3b")
        for z in pd.to_numeric(sub.get("predicted_ic50_zscore"), errors="coerce").fillna(0.0)
    ]
    fig.add_trace(
        go.Bar(
            x=sub["predicted_neglog10_ic50"],
            y=sub["drug"],
            orientation="h",
            name="Predicted −log10(IC50)",
            marker=dict(color=bar_colors, opacity=0.92),
            hovertemplate="<b>%{y}</b><br>Predicted −log10(IC50): %{x:+.3f}<extra></extra>",
        )
    )
    obs = sub.dropna(subset=["observed_neglog10_ic50"])
    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["observed_neglog10_ic50"],
                y=obs["drug"],
                mode="markers",
                name="Measured Lab Value",
                marker=dict(
                    symbol="diamond",
                    size=10,
                    color="#ffd166" if dark else "#1d4ed8",
                    line=dict(width=1.2, color="#061420" if dark else "#ffffff"),
                ),
                hovertemplate="<b>%{y}</b><br>Measured −log10(IC50): %{x:+.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=430,
        title=f"Top Sensitive vs. Resistant Compounds · {cell_label} (Predicted vs. Lab Measurement)",
        xaxis_title="−log10(IC50)  (Higher = lower IC50 / greater sensitivity)",
        yaxis_title="",
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        plot_bgcolor="#091724" if dark else "#f7fbfd",
        font_color="#edf6fb" if dark else "#0f2a3b",
        margin=dict(l=140, r=30, t=60, b=52),
        legend=dict(orientation="h", y=1.1, x=0),
    )
    return fig


def cancer_cohort_3d(frame: pd.DataFrame, drug_label: str, *, dark: bool = False) -> go.Figure:
    """Interactive 3D Tissue-Cohort Response Landscape for all screened cancer cell lines of a drug."""
    data = frame.copy()
    tissues = data.get("cancer_type", pd.Series(["Other"] * len(data))).fillna("Other").replace("", "Other").astype(str)
    top_tissues = tissues.value_counts().head(10).index.tolist()
    tissue_cat = tissues.where(tissues.isin(top_tissues), "Other Cancers")
    order = sorted(tissue_cat.unique().tolist())
    tissue_idx = tissue_cat.map({name: i for i, name in enumerate(order)}).to_numpy(float)
    pred_y = pd.to_numeric(data["predicted_neglog10_ic50"], errors="coerce").to_numpy(float)
    z_vals = -pd.to_numeric(data.get("predicted_ic50_zscore"), errors="coerce").fillna(0.0).to_numpy(float)
    cells = data["cell"].astype(str).tolist()
    names = data.get("cell_line_name", data["cell"]).fillna(data["cell"]).astype(str).tolist()
    ic50s = pd.to_numeric(data["predicted_ic50_uM_assuming_source_unit"], errors="coerce").to_numpy(float)

    fig = go.Figure(
        go.Scatter3d(
            x=tissue_idx,
            y=pred_y,
            z=z_vals,
            mode="markers",
            marker=dict(
                size=6.5,
                color=pred_y,
                colorscale=[
                    [0.0, "#f26b5e" if dark else "#c23b2b"],
                    [0.45, "#f0b95b" if dark else "#d97706"],
                    [0.75, "#59b6ff" if dark else "#2563ba"],
                    [1.0, "#10d9a7" if dark else "#067d6b"],
                ],
                opacity=0.88,
                line=dict(width=0.5, color="#061420" if dark else "#ffffff"),
                colorbar=dict(title="Predicted<br>−log10(IC50)"),
            ),
            customdata=np.column_stack([cells, names, tissue_cat.to_numpy(), ic50s]),
            hovertemplate=(
                "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
                "Cancer Type: %{customdata[2]}<br>"
                "Predicted −log10(IC50): %{y:+.3f}<br>"
                "Predicted IC50: %{customdata[3]:.4g} μM (assumed)<br>"
                "Sensitivity Z (−log10 IC50): %{z:+.3f}<extra></extra>"
            ),
        )
    )
    bg_plane = "#0a1f2e" if dark else "#f2f8fb"
    grid_col = "#24475b" if dark else "#c5dae5"
    axis = dict(backgroundcolor=bg_plane, gridcolor=grid_col, showbackground=True)
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=520,
        title=f"3D Cancer-Tissue Response Cohort · {drug_label} ({len(data)} cell lines)",
        scene=dict(
            xaxis=dict(axis, title="Cancer Lineage", tickvals=list(range(len(order))), ticktext=[t[:14] for t in order]),
            yaxis=dict(axis, title="Predicted −log10(IC50)"),
            zaxis=dict(axis, title="Sensitivity Z (+ = Sensitive)"),
            camera=dict(eye=dict(x=1.7, y=1.55, z=0.72)),
        ),
        paper_bgcolor="#0c1d2c" if dark else "#ffffff",
        font_color="#edf6fb" if dark else "#0f2a3b",
        margin=dict(l=0, r=0, t=58, b=0),
        uirevision="cancer-cohort-3d",
    )
    return add_3d_orbit_controls(fig, dark=dark, radius=2.0, elevation=0.74)
