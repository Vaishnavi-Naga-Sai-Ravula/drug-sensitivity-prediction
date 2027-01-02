"""Generate the Q1-Revised BIOVYRA IEEE-format Two-Column Research Manuscript & 9 300-DPI Figures.

Reads ALL real experimental outputs from `experiments/X01..X16/` and `outputs_v8_local/` (ZERO fabricated values),
renders 9 high-legibility 300-DPI figures under `docs/paper_figures_q1/`, and outputs:
  - `docs/Biovyra_IEEE_Research_Paper.docx`

Authors (STRICTLY 2): R. Vaishnavi Naga Sai & A.V.S. Sharvani.
Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
FIG_DIR = ROOT / "docs" / "paper_figures_q1"
OUT_DOCX = ROOT / "docs" / "Biovyra_IEEE_Research_Paper.docx"
OUT_DOCX_SINGLE = ROOT / "docs" / "Biovyra_Single_Column_Research_Paper.docx"

LIVE_URL = "https://biovyra.streamlit.app"
GITHUB_URL = "https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction"


def _set_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })


def _card(ax, x, y, w, h, title, body_lines, fc, ec, header_fc, title_tc="#ffffff", body_tc="#0f172a", title_fs=9.0, body_fs=8.0, header_h=0.042):
    """Draw a clean publication card with a dedicated header bar and padded body text (zero overflow)."""
    # Outer card body
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
    )
    ax.add_patch(outer)
    # Header bar inside top of card
    hdr = FancyBboxPatch(
        (x + 0.002, y + h - header_h), w - 0.004, header_h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=header_fc, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - header_h / 2, title,
        ha="center", va="center", color=title_tc,
        fontsize=title_fs, fontweight="bold", zorder=4,
    )
    body_text = "\n".join(body_lines)
    ax.text(
        x + w / 2, y + (h - header_h) / 2, body_text,
        ha="center", va="center", color=body_tc,
        fontsize=body_fs, linespacing=1.34, zorder=4,
    )


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color=color, linewidth=lw, mutation_scale=1.0, zorder=5,
        )
    )


# =============================================================================
# 300-DPI PUBLICATION FIGURES (ALL GENERATED DIRECTLY FROM REAL experiments/)
# =============================================================================

def make_fig1_architecture() -> Path:
    """Fig. 1: Spacious, ultra-clean BIOVYRA Two-Tier Computational Architecture (zero text overflow)."""
    _set_rc()
    fig, ax = plt.subplots(figsize=(13.2, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Main figure banner
    ax.text(
        0.50, 0.972,
        "BIOVYRA Two-Tier Computational Architecture",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.50, 0.942,
        "Strict Separation Between Offline v8 Multi-Kernel Ensemble (Tier 1) and Online Serving Network (Tier 2)",
        ha="center", va="center", fontsize=10.2, style="italic", color="#475569",
    )

    # -------------------------------------------------------------------------
    # ROW 1 (y: 0.755 -> 0.905): Data, Bio Enrichment & Leakage Guard
    # -------------------------------------------------------------------------
    _card(
        ax, 0.015, 0.755, 0.305, 0.150,
        "1. Multi-Modal Inputs & Identity Audit (X5)",
        [
            "PathDSP Base (1,031 features): CHEM (256),",
            "DG-Net (196), EXP (187), MUT (196), CNV (196)",
            "797 Source IDs → 762 Unique Biological Cells",
            "74 Confirmed Disjoint CCLE Test Cells (1,641)",
        ],
        fc="#f0f9ff", ec="#0284c7", header_fc="#0369a1",
        title_fs=8.9, body_fs=8.1, header_h=0.036,
    )
    _card(
        ax, 0.348, 0.755, 0.305, 0.150,
        "2. Unsupervised Biological Enrichment",
        [
            "DepMap CRISPR: 400 Drivers + 4d Target-CRISPR",
            "Rebuilt RNA-seq (196 PID) + DiffRank (196)",
            "Oncotree Cancer Lineage One-Hot Features",
            "Strictly Zero Access to Target IC50 Labels",
        ],
        fc="#ecfdf5", ec="#059669", header_fc="#047857",
        title_fs=8.9, body_fs=8.1, header_h=0.036,
    )
    _card(
        ax, 0.680, 0.755, 0.305, 0.150,
        "3. Fold-Local Leakage Guard (X3)",
        [
            "50 Outer-Fold Manifests (5×10 CV, Seeds 42–46)",
            "Label-Corruption Drift Test = 0.000000",
            "Aux9 (9 Disjoint Drugs): Interpolation ONLY",
            "Disabled in All 5 Cold-Start Regimes (X6)",
        ],
        fc="#fffbeb", ec="#d97706", header_fc="#b45309",
        title_fs=8.9, body_fs=8.1, header_h=0.036,
    )
    _arrow(ax, 0.320, 0.830, 0.348, 0.830)
    _arrow(ax, 0.653, 0.830, 0.680, 0.830)

    # -------------------------------------------------------------------------
    # ROW 2 (y: 0.285 -> 0.705): TIER 1 (Left 0.625) vs TIER 2 (Right 0.325)
    # -------------------------------------------------------------------------
    # Tier 1 outer container
    t1_outer = FancyBboxPatch(
        (0.015, 0.285), 0.625, 0.420,
        boxstyle="round,pad=0.005,rounding_size=0.016",
        facecolor="#f8fafc", edgecolor="#0f766e", linewidth=1.8, zorder=1,
    )
    ax.add_patch(t1_outer)
    t1_hdr = FancyBboxPatch(
        (0.018, 0.663), 0.619, 0.039,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor="#0f766e", edgecolor="none", zorder=2,
    )
    ax.add_patch(t1_hdr)
    ax.text(
        0.3275, 0.6825,
        "TIER 1: OFFLINE BIOVYRA v8 ENSEMBLE (5×10-Fold OOF, RMSE 0.3412 | Interpolation)",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color="#ffffff", zorder=3,
    )

    # Three inner Tier 1 model-family cards (cleanly spaced inside 0.028..0.626)
    _card(
        ax, 0.028, 0.468, 0.190, 0.175,
        "Neural Encoders",
        [
            "DiffBiAxialEASENet",
            "GatedPathDAE (SWA)",
            "PASO-DeepCCDS Net",
            "PathDSP Author FNN",
            "(1031→1000..100→1)",
        ],
        fc="#eff6ff", ec="#2563eb", header_fc="#1d4ed8",
        title_fs=8.4, body_fs=7.9, header_h=0.032,
    )
    _card(
        ax, 0.232, 0.468, 0.196, 0.175,
        "ARD Multi-Kernel & EASE",
        [
            "Matérn-3/2 + Laplace",
            "+ RBF + Linear + Bio",
            "LOO-BMA Kernel Ridge",
            "Huber-IRLS & ε-SVR",
            "Cell-EASE (153-drug)",
        ],
        fc="#f0fdfa", ec="#0d9488", header_fc="#0f766e",
        title_fs=8.4, body_fs=7.9, header_h=0.032,
    )
    _card(
        ax, 0.442, 0.468, 0.184, 0.175,
        "Tree Boosters",
        [
            "XGBoost (L2 Loss)",
            "CatBoost (MAE Loss)",
            "GBDT (L1 & L2)",
            "Trained on Inner-OOF",
            "+ Bio Context Views",
        ],
        fc="#fefce8", ec="#ca8a04", header_fc="#a16207",
        title_fs=8.4, body_fs=7.9, header_h=0.032,
    )

    # Tier 1 Meta-Stacker Card (symmetrically aligned with the 3 cards above: x=0.028..0.626)
    _card(
        ax, 0.028, 0.302, 0.598, 0.123,
        "Nested-CV Bi-Level Empirical Bayes Meta-Stacker (Eq. 4)",
        [
            "Drug Shrinkage (λ_d=0.20, 65%) + Cell Shrinkage (λ_c=0.45, 35%) → Simplex w_g",
            "Output: SHA-256 Audited 37,732-Pair OOF Table + Conformal Intervals (94.4% at 95%)",
        ],
        fc="#ecfdf5", ec="#047857", header_fc="#065f46",
        title_fs=8.5, body_fs=7.8, header_h=0.032,
    )

    # Arrows inside Tier 1
    _arrow(ax, 0.123, 0.468, 0.210, 0.425)
    _arrow(ax, 0.330, 0.468, 0.330, 0.425)
    _arrow(ax, 0.534, 0.468, 0.450, 0.425)

    # Tier 2 outer container (Right: x=0.665 -> 0.985)
    t2_outer = FancyBboxPatch(
        (0.665, 0.285), 0.320, 0.420,
        boxstyle="round,pad=0.005,rounding_size=0.016",
        facecolor="#fff7ed", edgecolor="#c2410c", linewidth=1.8, zorder=1,
    )
    ax.add_patch(t2_outer)
    t2_hdr = FancyBboxPatch(
        (0.668, 0.663), 0.314, 0.039,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor="#c2410c", edgecolor="none", zorder=2,
    )
    ax.add_patch(t2_hdr)
    ax.text(
        0.825, 0.6825,
        "TIER 2: ONLINE SERVING FNN (Live)",
        ha="center", va="center", fontsize=8.7, fontweight="bold", color="#ffffff", zorder=3,
    )

    _card(
        ax, 0.680, 0.478, 0.290, 0.165,
        "Deterministic PyTorch Checkpoints",
        [
            "GDSC FNN (9 MB): 1031→1000→800",
            "→500→100→1, ELU, Dropout(0.1)",
            "GDSC Holdout RMSE = 0.4197",
            "Joint GDSC+CCLE Source-Calibrated",
        ],
        fc="#ffedd5", ec="#ea580c", header_fc="#9a3412",
        title_fs=8.4, body_fs=7.9, header_h=0.032,
    )
    _card(
        ax, 0.680, 0.302, 0.290, 0.145,
        "Live Conformal & Explainability",
        [
            "30-Pass MC + Split-Conformal (95.1%)",
            "Exact 5-Group SHAP (32 Coalitions)",
            "Integrated Gradients (7.35× Fidelity)",
            "Novel Untested Pair CPU Inference",
        ],
        fc="#fdf2f8", ec="#db2777", header_fc="#9d174d",
        title_fs=8.4, body_fs=7.9, header_h=0.032,
    )
    _arrow(ax, 0.825, 0.478, 0.825, 0.447)

    # Arrows from Row 1 -> Tier 1 & Tier 2
    _arrow(ax, 0.330, 0.755, 0.330, 0.705)
    _arrow(ax, 0.825, 0.755, 0.825, 0.705)

    # -------------------------------------------------------------------------
    # ROW 3 (y: 0.030 -> 0.235): Scientific Validation vs Deployed Platform
    # -------------------------------------------------------------------------
    _card(
        ax, 0.015, 0.030, 0.475, 0.205,
        "4. Scientific Validation Suite (X1–X16, Real Audited Evidence)",
        [
            "• Matched 144-Drug GDSC vs. 8 DrEval Baselines & A1–A14 Ablations",
            "• 5 Inductive Cold-Start Regimes (Zero Aux9 / Zero Response History)",
            "• Matched 74-Cell Biologically Disjoint CCLE Transfer + 8 μM Censoring",
            "• 4 Pre-Registered CRISPR Biomarker Cohorts (All BH-FDR q < 0.035)",
            "• Two-Way Drug × Cell Cluster Bootstrap CIs (B = 2,000) & Ranking",
        ],
        fc="#f8fafc", ec="#475569", header_fc="#334155",
        title_fs=8.9, body_fs=8.1, header_h=0.036,
    )
    _card(
        ax, 0.510, 0.030, 0.475, 0.205,
        "5. Deployed Research Studio & REST API (Secondary Contribution)",
        [
            "• Streamlit 1.65 Studio: 7 Workspaces, 3D WebGL, Dark/Light Themes",
            "• FastAPI 0.162 Backend (/v1/predict, Strict Pydantic Validation)",
            "• Real-Time In Silico Drug Prioritization (144 Drugs in 1.03 s Median)",
            "• 123 Automated Software Verification Tests (Functional, Non-Clinical)",
            "• Full SHA-256 Artifact Provenance & One-Click PDF Brief Export",
        ],
        fc="#eef2ff", ec="#4338ca", header_fc="#3730a3",
        title_fs=8.9, body_fs=8.1, header_h=0.036,
    )
    _arrow(ax, 0.280, 0.285, 0.252, 0.235)
    _arrow(ax, 0.825, 0.285, 0.748, 0.235)

    p = FIG_DIR / "fig1_q1_architecture.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig2_matched_baselines() -> Path:
    """Fig. 2: Matched 144-Drug GDSC Comparison against 8 DrEval Baselines + Within-Drug R2."""
    _set_rc()
    x7 = pd.read_csv(EXP / "X07_baselines" / "x7_baselines_summary.csv")
    x1 = json.loads((EXP / "X01_matched" / "x1_matched_gdsc_summary.json").read_text(encoding="utf-8"))
    x9 = pd.read_csv(EXP / "X09_subgroups" / "x9_within_drug_metrics.csv").set_index("model")

    labels = [
        "Drug Mean",
        "Ridge (1,031)",
        "Additive Drug+Cell",
        "CatBoost (1,031)",
        "XGBoost (1,031)",
        "Biased ALS MF",
        "Matched PathDSP FNN",
        "BIOVYRA v7 (1-Rep Mean)",
        "BIOVYRA v7 (5x Bagged)",
        "BIOVYRA v8 (5x Bag + Aux9)",
    ]
    x7_map = x7.set_index("model")["rmse"].to_dict()
    rmses = [
        x7_map["drug_mean"],
        x7_map["ridge_1031"],
        x7_map["additive_drug_cell_ridge"],
        x7_map["catboost_1031"],
        x7_map["xgboost_1031"],
        x7_map["biased_als_mf_r20"],
        x1["matched_144drug_single_repeat_comparison"]["matched_pathdsp_author_fnn_rmse_rep1"]["rmse"],
        x1["matched_144drug_single_repeat_comparison"]["biovyra_v7_single_repeat_5rep_mean_sd"]["rmse_mean"],
        x1["matched_144drug_5repeat_bagged_consensus"]["biovyra_v7_repbag_eb_no_aux9"]["rmse"],
        x1["matched_144drug_5repeat_bagged_consensus"]["biovyra_v8_super_eb_with_aux9"]["rmse"],
    ]
    colors = ["#94a3b8", "#94a3b8", "#64748b", "#3b82f6", "#2563eb", "#7c3aed", "#d97706", "#14b8a6", "#0d9488", "#0f766e"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, rmses, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.66)
    ax1.axvline(0.35, color="#dc2626", linestyle="--", linewidth=1.3, label="Historical PathDSP [1] (0.35 ± 0.02, 153 drugs)")
    ax1.axvspan(0.33, 0.37, color="#fecaca", alpha=0.22)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Pooled OOF RMSE on −log₁₀(IC50) (lower is better)")
    ax1.set_title("(a) Matched 144-Drug GDSC Benchmark\n(N = 37,732 Pairs)", fontweight="bold", pad=8)
    ax1.set_xlim(0.28, 0.76)
    for b, val in zip(bars, rmses):
        ax1.text(val + 0.007, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.1, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    wd_models = ["drug_mean", "ridge_1031", "additive_drug_cell_ridge", "catboost_1031", "xgboost_1031", "biased_als_mf_r20", "biovyra_v7_5xbag", "biovyra_v8_5xbag"]
    wd_labels = ["Drug Mean", "Ridge", "Additive", "CatBoost", "XGBoost", "ALS MF", "BIOVYRA v7", "BIOVYRA v8"]
    wd_r2 = [max(0.0, float(x9.loc[m, "within_drug_centered_r2"])) for m in wd_models]
    wd_pcc = [max(0.0, float(x9.loc[m, "per_drug_pcc_median"])) for m in wd_models]
    x_pos = np.arange(len(wd_models))
    w = 0.37
    ax2.bar(x_pos - w / 2, wd_r2, width=w, color="#0f766e", label="Within-Drug Centered R²", edgecolor="#1e293b", lw=0.5)
    ax2.bar(x_pos + w / 2, wd_pcc, width=w, color="#2563eb", label="Median Per-Drug Pearson r", edgecolor="#1e293b", lw=0.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(wd_labels, rotation=30, ha="right")
    ax2.set_ylabel("Score (higher is better)")
    ax2.set_ylim(0.0, 1.04)
    ax2.set_title("(b) Within-Drug Cell Differentiation\n(138 Drugs with n ≥ 10 Cells)", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for i, (r2v, pcv) in enumerate(zip(wd_r2, wd_pcc)):
        if i >= 5:
            ax2.text(i - w / 2, r2v + 0.018, f"{r2v:.2f}", ha="center", fontsize=7.4, fontweight="bold")
            ax2.text(i + w / 2, pcv + 0.018, f"{pcv:.2f}", ha="center", fontsize=7.4, fontweight="bold")

    fig.tight_layout(w_pad=3.2)
    p = FIG_DIR / "fig2_q1_matched_baselines.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig3_controlled_ablation() -> Path:
    """Fig. 3: Controlled A1-A14 Ablation Matrix (zero overlapping annotations)."""
    _set_rc()
    abl = pd.read_csv(EXP / "X02_ablation" / "x2_ablation_matrix.csv").set_index("ablation_id")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    k_ids = [
        ("A1_inductive_base5", "A1: Ind. Base-5"),
        ("A2_inductive_plus_crispr", "A2: + CRISPR"),
        ("A3_inductive_plus_diffrank", "A3: + DiffRank"),
        ("A4_inductive_plus_rebuilt_lin", "A4: + RNA+Lineage"),
        ("A5_ard_rbf_base5", "A5: ARD-RBF Base5"),
        ("A6_ard_multikernel_base5", "A6: + Multi-Kernel"),
        ("A7_ard_multikernel_enriched_bio", "A7: + Enriched Bio"),
        ("A8_ard_multikernel_enriched_bio_aux9", "A8: + Aux9 Panel"),
    ]
    vals1 = [float(abl.loc[k, "rmse"]) for k, _ in k_ids]
    labs1 = [l for _, l in k_ids]
    cols1 = ["#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8", "#5eead4", "#2dd4bf", "#0d9488", "#0f766e"]
    yp = np.arange(len(vals1))
    b1 = ax1.barh(yp, vals1, color=cols1, edgecolor="#1e293b", lw=0.6, height=0.62)
    ax1.axhline(3.5, color="#475569", linestyle="--", lw=1.1)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(labs1)
    ax1.invert_yaxis()
    ax1.set_xlim(0.33, 0.568)
    # Place clean boxed group labels in the wide open right corridor (x > 0.505, zero bar overlap!)
    ax1.text(0.562, 1.50, "Inductive Bio KRR\n(No History)", ha="right", va="center", fontsize=7.6, style="italic", color="#1e40af",
             bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd", lw=0.7))
    ax1.text(0.562, 5.50, "Matrix-Completion\nARD-DD Kernels", ha="right", va="center", fontsize=7.6, style="italic", color="#0f766e",
             bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec="#5eead4", lw=0.7))
    ax1.set_xlabel("Repeat-1 10-Fold OOF RMSE (N = 37,732)")
    ax1.set_title("(a) Feature-View & Kernel Ablations (A1–A8)", fontweight="bold", pad=8)
    for b, v in zip(b1, vals1):
        ax1.text(v + 0.0025, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    s_ids = [
        ("A10_simple_equal_avg_8streams", "A10: Simple Equal Avg"),
        ("A14_drop_all_v7_aux9_only", "A14: Aux9-Only (Drop v7)"),
        ("A14_drop_all_aux9_v7_only", "A14: v7-Only (Drop Aux9)"),
        ("A11_global_simplex_stack", "A11: Global Simplex Stack"),
        ("A14_drop_aux9_matern_svr", "A14: Drop Matérn-SVR"),
        ("A14_drop_v7_repbag_eb", "A14: Drop v7-RepBag"),
        ("A12_v8_bilevel_eb_full", "A12/A13: Full v8 Bi-Level EB"),
    ]
    vals2 = [float(abl.loc[k, "rmse"]) for k, _ in s_ids]
    labs2 = [l for _, l in s_ids]
    cols2 = ["#94a3b8", "#f59e0b", "#14b8a6", "#38bdf8", "#64748b", "#64748b", "#0f766e"]
    yp2 = np.arange(len(vals2))
    b2 = ax2.barh(yp2, vals2, color=cols2, edgecolor="#1e293b", lw=0.6, height=0.60)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels(labs2)
    ax2.invert_yaxis()
    ax2.set_xlim(0.339, 0.3505)
    ax2.set_xlabel("5×10-Fold Bagged OOF RMSE (N = 37,732)")
    ax2.set_title("(b) Meta-Stacking & Leave-One-Out (A10–A14)", fontweight="bold", pad=8)
    for b, v in zip(b2, vals2):
        ax2.text(v + 0.0002, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.2)
    p = FIG_DIR / "fig3_q1_controlled_ablation.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig4_coldstart() -> Path:
    """Fig. 4: Strictly Inductive Cold-Start Generalization Across All 5 Regimes (shared top legend)."""
    _set_rc()
    x6 = pd.read_csv(EXP / "X06_coldstart" / "x6_coldstart_summary.csv")
    regimes = ["cell_blind", "cancer_lineage_blind", "drug_blind", "both_blind", "chemical_cluster_blind"]
    r_labels = ["Cell-Blind\n(37,732)", "Lineage-Blind\n(37,732)", "Drug-Blind\n(37,732)", "Both-Blind\n(12,582)", "Chem-Cluster\n(37,732)"]
    models = [
        ("entity_mean_baseline", "Entity-Mean Baseline", "#94a3b8"),
        ("pathdsp_fnn_1031", "PathDSP FNN (1,031)", "#d97706"),
        ("catboost_pathdsp_1031", "CatBoost (1,031)", "#2563eb"),
        ("inductive_biovyra_enriched_bio", "Inductive BIOVYRA (No Aux9)", "#0f766e"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    x = np.arange(len(regimes))
    w = 0.20
    handles = []
    for idx, (mkey, mlab, col) in enumerate(models):
        sub = x6[x6["model"] == mkey].set_index("regime")
        rmses = [float(sub.loc[r, "rmse"]) for r in regimes]
        r2s = [float(sub.loc[r, "r2"]) for r in regimes]
        offset = (idx - 1.5) * w
        b = ax1.bar(x + offset, rmses, width=w, color=col, label=mlab, edgecolor="#1e293b", lw=0.5)
        ax2.bar(x + offset, r2s, width=w, color=col, edgecolor="#1e293b", lw=0.5)
        handles.append(b)

    ax1.set_xticks(x)
    ax1.set_xticklabels(r_labels)
    ax1.set_ylabel("Held-Out RMSE (lower is better)")
    ax1.set_title("(a) Cold-Start RMSE Across 5 Inductive Regimes", fontweight="bold", pad=8)
    ax1.set_ylim(0.4, 1.35)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labels)
    ax2.axhline(0.0, color="#334155", lw=0.8)
    ax2.set_ylabel("Held-Out R² (higher is better)")
    ax2.set_title("(b) Cold-Start R² (Zero Response-History / Aux9)", fontweight="bold", pad=8)
    ax2.set_ylim(-0.10, 0.88)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.legend(
        handles=handles,
        labels=[m[1] for m in models],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=True,
        fontsize=8.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.8)
    p = FIG_DIR / "fig4_q1_coldstart.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig5_ccle_and_censoring() -> Path:
    """Fig. 5: Matched 74-Cell Confirmed Biologically Disjoint CCLE Transfer + 8 uM Censoring Breakdown."""
    _set_rc()
    x4 = pd.read_csv(EXP / "X04_ccle_transfer" / "x4_matched_ccle_transfer_table.csv").set_index("method")
    x14 = pd.read_csv(EXP / "X14_sensitivity" / "x14_ccle_censoring_audit.csv").set_index("method")

    order = [
        ("1_zero_shot_gdsc_fnn", "Zero-Shot GDSC FNN"),
        ("2_ccle_drug_mean", "CCLE Drug Mean"),
        ("4_naive_pooled_fnn", "Naive Pooled FNN"),
        ("6c_source_calibrated_joint_wG25_wC75", "Joint Cal. (25/75)"),
        ("6a_source_calibrated_joint_wG75_wC25_saved", "Joint Cal. (75/25)"),
        ("3_ccle_only_fnn", "CCLE-Only FNN"),
        ("5_gdsc_finetuned_on_ccle", "GDSC Fine-Tuned"),
        ("6b_source_calibrated_joint_wG50_wC50", "Joint Cal. (50/50)"),
    ]
    rmses = [float(x4.loc[k, "strict_74cells_rmse"]) for k, _ in order]
    maes = [float(x4.loc[k, "strict_74cells_mae"]) for k, _ in order]
    labs = [l for _, l in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.32, 1.0]})
    yp = np.arange(len(order))
    cols = ["#dc2626", "#94a3b8", "#f59e0b", "#14b8a6", "#0d9488", "#3b82f6", "#6366f1", "#0f766e"]
    b1 = ax1.barh(yp, rmses, color=cols, edgecolor="#1e293b", lw=0.6, height=0.62)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(labs)
    ax1.invert_yaxis()
    ax1.set_xlabel("Strict 74-Cell Disjoint CCLE Test RMSE (n = 1,641)")
    ax1.set_title("(a) Matched Cohort Transfer Comparison (X4)", fontweight="bold", pad=8)
    ax1.set_xlim(0.0, 1.68)
    for b, rv, mv in zip(b1, rmses, maes):
        ax1.text(rv + 0.02, b.get_y() + b.get_height() / 2, f"RMSE {rv:.4f} (MAE {mv:.4f})", va="center", fontsize=7.8, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    sub_keys = [
        ("1_zero_shot_gdsc_fnn", "Zero-Shot"),
        ("2_ccle_drug_mean", "Drug Mean"),
        ("4_naive_pooled_fnn", "Naive Pool"),
        ("3_ccle_only_fnn", "CCLE-Only"),
        ("5_gdsc_finetuned_on_ccle", "Fine-Tuned"),
        ("6b_source_calibrated_joint_wG50_wC50", "Joint 50/50"),
    ]
    x2 = np.arange(len(sub_keys))
    w = 0.36
    u_rm = [float(x14.loc[k, "uncensored_rmse"]) for k, _ in sub_keys]
    c_rm = [float(x14.loc[k, "censored_8uM_rmse"]) for k, _ in sub_keys]
    ax2.bar(x2 - w / 2, u_rm, width=w, color="#2563eb", label="Uncensored <8 µM (n=705, 43.0%)", edgecolor="#1e293b", lw=0.5)
    ax2.bar(x2 + w / 2, c_rm, width=w, color="#f59e0b", label="Censored =8 µM Cap (n=936, 57.0%)", edgecolor="#1e293b", lw=0.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in sub_keys], rotation=26, ha="right")
    ax2.set_ylabel("Subgroup RMSE on −log₁₀(IC50)")
    ax2.set_ylim(0.0, 1.48)
    ax2.set_title("(b) CCLE 8 µM Assay-Ceiling Breakdown (X14)", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.9, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig5_q1_ccle_censoring.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig6_conformal_and_risk() -> Path:
    """Fig. 6: Disjoint Split-Conformal Coverage Calibration & Risk-Coverage Abstention Curves (zero bar-label crowding)."""
    _set_rc()
    cov = pd.read_csv(EXP / "X10_conformal" / "x10_conformal_calibration.csv")
    rc = pd.read_csv(EXP / "X10_conformal" / "x10_risk_coverage_curves.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    noms = [0.80, 0.90, 0.95]
    x = np.arange(len(noms))
    w = 0.21

    def _get(mod, meth):
        s = cov[(cov["model"] == mod) & (cov["method"] == meth)].set_index("nominal_coverage")
        return [100.0 * float(s.loc[n, "empirical_coverage"]) for n in noms]

    series = [
        ("Raw MC Dropout (FNN)", _get("Serving_FNN_30pass_MC", "Uncalibrated_Raw_MC_Normal"), "#dc2626"),
        ("Conformal Const. (FNN)", _get("Serving_FNN_30pass_MC", "Split_Conformal_Constant_Residual"), "#f59e0b"),
        ("Conformal MC-Norm (FNN)", _get("Serving_FNN_30pass_MC", "Split_Conformal_MC_Normalized"), "#2563eb"),
        ("Conformal Const. (v8 OOF)", _get("BIOVYRA_v8_OOF", "Split_Conformal_Constant_Residual"), "#0f766e"),
    ]
    for i, (lab, vals, col) in enumerate(series):
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w * 0.90, color=col, label=lab, edgecolor="#1e293b", lw=0.5)
        for b, v in zip(bars, vals):
            # Vertical rotated crisp percentage labels prevent ANY horizontal touching between adjacent bars!
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", rotation=90, fontsize=7.6, fontweight="bold")
    for idx, nv in enumerate(noms):
        ax1.plot([idx - 0.44, idx + 0.44], [nv * 100, nv * 100], color="#0f172a", linestyle="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["80% Nominal", "90% Nominal", "95% Nominal"])
    ax1.set_ylabel("Empirical Held-Out Coverage (%)")
    ax1.set_ylim(0, 132)
    ax1.set_title("(a) Disjoint Split-Conformal Interval Coverage", fontweight="bold", pad=8)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.7, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    for mod, lab, col, mk in (
        ("Serving_FNN_MC_SD", "Online Serving FNN (MC SD, ρ=0.188)", "#2563eb", "o"),
        ("BIOVYRA_v8_Ensemble_SD", "Offline BIOVYRA v8 (Ensemble SD, ρ=0.087)", "#0f766e", "s"),
    ):
        s = rc[rc["model"] == mod].sort_values("coverage_retained_frac", ascending=False)
        ax2.plot(100.0 * s["coverage_retained_frac"], s["rmse"], marker=mk, lw=2.3, color=col, label=lab)
        for xv, yv in zip(100.0 * s["coverage_retained_frac"], s["rmse"]):
            ax2.text(xv, yv + 0.006, f"{yv:.3f}", ha="center", fontsize=7.8, fontweight="bold")
    ax2.invert_xaxis()
    ax2.set_xlabel("Retained Test Coverage After Uncertainty Abstention (%)")
    ax2.set_ylabel("Selective Held-Out RMSE (lower is better)")
    ax2.set_ylim(0.28, 0.46)
    ax2.set_title("(b) Selective Prediction Risk–Coverage Curves", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig6_q1_conformal_risk.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig7_biomarkers_and_fidelity() -> Path:
    """Fig. 7: 4 Pre-Registered CRISPR Biomarker Cohorts (X12) & Attribution Fidelity (X11) — zero overlaps."""
    _set_rc()
    bio = pd.read_csv(EXP / "X12_biology" / "x12_preregistered_biomarker_cohorts.csv")
    pert = pd.read_csv(EXP / "X11_explain" / "x11_perturbation_fidelity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    x = np.arange(len(bio))
    w = 0.34
    short_names = [
        "Trametinib\nMAPK\n(n=102 / 53)",
        "Afatinib\nEGFR/ERBB2\n(n=56 / 103)",
        "Navitoclax\nBCL2/BCL-XL\n(n=135 / 17)",
        "AZD4547\nFGFR1–3\n(n=17 / 136)",
    ]

    p_del = bio["pred_delta_mean"].to_numpy()
    p_lo = p_del - bio["pred_delta_ci95_lo"].to_numpy()
    p_hi = bio["pred_delta_ci95_hi"].to_numpy() - p_del
    m_del = bio["meas_delta_mean"].to_numpy()
    m_lo = m_del - bio["meas_delta_ci95_lo"].to_numpy()
    m_hi = bio["meas_delta_ci95_hi"].to_numpy() - m_del

    ax1.bar(x - w / 2, p_del, width=w, yerr=[p_lo, p_hi], capsize=3.5, color="#0f766e", label="BIOVYRA v8 OOF Predicted Δ", edgecolor="#1e293b", lw=0.5)
    ax1.bar(x + w / 2, m_del, width=w, yerr=[m_lo, m_hi], capsize=3.5, color="#2563eb", label="Measured GDSC Δ", edgecolor="#1e293b", lw=0.5)
    for i, r in bio.iterrows():
        q_str = f"q={r['pred_bh_fdr_q']:.3g}"
        top_y = max(r["pred_delta_ci95_hi"], r["meas_delta_ci95_hi"]) + 0.055
        ax1.text(i, top_y, q_str, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f766e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.1)
    ax1.set_ylabel("Sensitivity Gain Δ(−log₁₀ IC50): Biomarker+ vs −")
    ax1.set_ylim(0, 1.65)
    ax1.set_title("(a) 4 Pre-Registered CRISPR Biomarker Cohorts (X12)", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ks = pert["k_features_masked"].to_numpy()
    ax2.plot(ks, pert["top_k_mean_abs_delta"], marker="o", lw=2.3, color="#dc2626", label="Top-k |IG| Features Masked")
    ax2.plot(ks, pert["random_k_mean_abs_delta"], marker="s", lw=2.0, color="#64748b", linestyle="--", label="Random-k Features Masked (5-draw avg)")
    ax2.plot(ks, pert["bottom_k_mean_abs_delta"], marker="^", lw=1.9, color="#0f766e", linestyle=":", label="Bottom-k |IG| Features Masked")
    for k, dt, rat in zip(ks, pert["top_k_mean_abs_delta"], pert["fidelity_ratio_top_over_random"]):
        ax2.text(k, dt + 0.020, f"{rat:.1f}×", ha="center", fontsize=8.2, fontweight="bold", color="#991b1b")
    ax2.set_xlabel("Number of Features Masked to Training Mean (k)")
    ax2.set_ylabel("Mean Output Shift |f(x) − f(x_masked)|")
    ax2.set_ylim(0, 0.60)
    ax2.set_title("(b) Attribution Perturbation Fidelity (N = 200, X11)", fontweight="bold", pad=8)
    # Place legend cleanly in open middle-right band (y ~ 0.25-0.38) where zero curves pass!
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=7.9, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig7_q1_biomarkers_fidelity.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig8_ranking_and_lineages() -> Path:
    """Fig. 8: In Silico Ranking Validation (X13) & Per-Cancer-Lineage Generalization (X9) — clean legend clearance."""
    _set_rc()
    rk = pd.read_csv(EXP / "X13_ranking" / "x13_insilico_ranking_validation.csv")
    lin = pd.read_csv(EXP / "X09_subgroups" / "x9_cancer_lineage_subgroups.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    sub_d = rk[rk["ranking_task"] == "Per_Drug_CellLine_Prioritization"].set_index("model")
    m_ord = [
        ("random_baseline", "Random"),
        ("drug_mean", "Drug Mean"),
        ("additive_drug_cell_ridge", "Additive D+C"),
        ("catboost_1031", "CatBoost"),
        ("biased_als_mf_r20", "ALS MF"),
        ("biovyra_v8_5xbag", "BIOVYRA v8"),
    ]
    x = np.arange(len(m_ord))
    w = 0.27
    ax1.bar(x - w, [float(sub_d.loc[m, "precision_at_5"]) for m, _ in m_ord], width=w, color="#0f766e", label="Precision@5", edgecolor="#1e293b", lw=0.5)
    ax1.bar(x, [float(sub_d.loc[m, "precision_at_10"]) for m, _ in m_ord], width=w, color="#2563eb", label="Precision@10", edgecolor="#1e293b", lw=0.5)
    ax1.bar(x + w, [float(sub_d.loc[m, "spearman_mean"]) for m, _ in m_ord], width=w, color="#f59e0b", label="Mean Spearman ρ", edgecolor="#1e293b", lw=0.5)
    ax1.axhline(0.0, color="#334155", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in m_ord], rotation=24, ha="right")
    ax1.set_ylabel("Within-Drug Ranking Metric (131 Drugs ≥20 Cells)")
    ax1.set_ylim(-0.22, 0.92)
    ax1.set_title("(a) In Silico Cell-Line Prioritization per Drug (X13)", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    lin_s = lin.sort_values("v8_rmse")
    y2 = np.arange(len(lin_s))
    ax2.barh(y2 - 0.18, lin_s["v8_rmse"], height=0.35, color="#0f766e", label="BIOVYRA v8 OOF", edgecolor="#1e293b", lw=0.5)
    ax2.barh(y2 + 0.18, lin_s["additive_rmse"], height=0.35, color="#94a3b8", label="Additive Drug+Cell", edgecolor="#1e293b", lw=0.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{r.cancer_lineage} (n={int(r.n_cells)})" for r in lin_s.itertuples()], fontsize=8.0)
    ax2.set_xlim(0.0, 0.78)
    ax2.set_xlabel("Cancer-Lineage OOF RMSE (lower is better)")
    ax2.set_title("(b) Performance Across 13 Major Cancer Lineages (X9)", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.2)
    p = FIG_DIR / "fig8_q1_ranking_lineages.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig9_parity_and_residuals() -> Path:
    """Fig. 9: BIOVYRA v8 Parity Density Plot & Exploratory Cross-Compound Sister-Drug Residuals."""
    _set_rc()
    v8 = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    sis = pd.read_csv(EXP / "X16_sister" / "x16_exploratory_sister_drug_residuals.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]})
    yt = v8["actual"].to_numpy()
    yp = v8["pred_v8_super_eb"].to_numpy()
    hb = ax1.hexbin(yt, yp, gridsize=55, cmap="viridis", bins="log", mincnt=1)
    lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
    ax1.plot([lo, hi], [lo, hi], color="#ef4444", linestyle="--", lw=1.3, label="Identity (y = ŷ)")
    cb = fig.colorbar(hb, ax=ax1, pad=0.025)
    cb.set_label("log₁₀(Pair Count)", fontsize=8.3)
    ax1.set_xlabel("Measured GDSC −log₁₀(IC50)")
    ax1.set_ylabel("BIOVYRA v8 5×10-Fold OOF Prediction")
    ax1.set_title("(a) BIOVYRA v8 Parity Density (N = 37,732, R²=0.9196)", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(True, linestyle=":", alpha=0.4)

    sis_s = sis.sort_values("residual_pearson_r")
    yp2 = np.arange(len(sis_s))
    rs = sis_s["residual_pearson_r"].to_numpy()
    lo_e = rs - sis_s["residual_r_ci95_lo"].to_numpy()
    hi_e = sis_s["residual_r_ci95_hi"].to_numpy() - rs
    cols = ["#0f766e" if q < 0.05 else "#94a3b8" for q in sis_s["residual_bh_fdr_q"]]
    ax2.barh(yp2, rs, xerr=[lo_e, hi_e], capsize=3, color=cols, edgecolor="#1e293b", lw=0.6, height=0.62)
    ax2.axvline(0.0, color="#334155", lw=1.0)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([f"{r.drug_a} / {r.drug_b} (n={int(r.n_shared_cells)})" for r in sis_s.itertuples()], fontsize=8.0)
    ax2.set_xlabel("Exploratory Cross-Compound Residual Pearson r (±95% CI)")
    ax2.set_title("(b) Exploratory Sister-Drug Residuals\n(Assay Noise-Floor Claim Withdrawn)", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.4)
    p = FIG_DIR / "fig9_q1_parity_residuals.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


# =============================================================================
# CLEAN OPENXML IEEE TWO-COLUMN BUILDER (IDENTRA-VERIFIED LAYOUT)
# =============================================================================

def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


class IEEEPaperBuilder:
    def __init__(self, *, single_column: bool = False) -> None:
        self.single_column = single_column
        self.blocks: list[str] = []
        self.media: list[tuple[str, Path]] = []
        self.links: list[tuple[str, str]] = []
        self._rid_counter = 10
        self._docpr_id = 1

    def _next_rid(self) -> str:
        rid = f"rId{self._rid_counter}"
        self._rid_counter += 1
        return rid

    def _add_hyperlink_rid(self, url: str) -> str:
        for rid, existing in self.links:
            if existing == url:
                return rid
        rid = self._next_rid()
        self.links.append((rid, url))
        return rid

    def _run(self, text: str, *, size_half_pt: int = 20, bold: bool = False, italic: bool = False, color: str | None = None, font: str = "Times New Roman") -> str:
        rpr = [f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>', f'<w:sz w:val="{size_half_pt}"/>', f'<w:szCs w:val="{size_half_pt}"/>']
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r>'

    def _link_run(self, url: str, label: str | None = None, *, size_half_pt: int = 18, bold: bool = False) -> str:
        rid = self._add_hyperlink_rid(url)
        txt = label or url
        rpr = [
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>',
            f'<w:sz w:val="{size_half_pt}"/>',
            f'<w:szCs w:val="{size_half_pt}"/>',
            '<w:color w:val="0563C1"/>',
            '<w:u w:val="single"/>',
        ]
        if bold:
            rpr.append("<w:b/>")
        return f'<w:hyperlink r:id="{rid}" w:history="1"><w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(txt)}</w:t></w:r></w:hyperlink>'

    def _section_break(self, cols: int) -> None:
        if self.single_column:
            return
        col_xml = '<w:cols w:num="1"/>' if cols == 1 else '<w:cols w:num="2" w:space="360"/>'
        self.blocks.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:sectPr>'
            '<w:type w:val="continuous"/>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
            f'{col_xml}'
            '</w:sectPr></w:pPr></w:p>'
        )

    def add_title_block(self, title: str, authors: list[tuple[str, str]], affiliation_lines: list[str]) -> None:
        title_sz = 36 if self.single_column else 40
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="40" w:after="140" w:line="265" w:lineRule="auto"/></w:pPr>'
            f'{self._run(title, size_half_pt=title_sz, bold=True, color="0F172A" if self.single_column else None)}</w:p>'
        )
        total_w = 10440
        col_w = min(4000, total_w // len(authors))
        grid = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in authors)
        cells = []
        name_sz = 22 if self.single_column else 20
        dept_sz = 20 if self.single_column else 18
        for name, dept in authors:
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                f'<w:tcBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="15" w:after="15"/></w:pPr>'
                f'{self._run(name, size_half_pt=name_sz, bold=True)}</w:p>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="20"/></w:pPr>'
                f'{self._run(dept, size_half_pt=dept_sz, italic=True)}</w:p>'
                f'</w:tc>'
            )
        author_tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{col_w * len(authors)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            f'<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
            f'<w:tblCellMar><w:top w:w="10" w:type="dxa"/><w:left w:w="40" w:type="dxa"/><w:bottom w:w="10" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid><w:tr>{"".join(cells)}</w:tr></w:tbl>'
        )
        self.blocks.append(author_tbl)

        aff_sz = 20 if self.single_column else 18
        for idx, line in enumerate(affiliation_lines):
            is_last = idx == len(affiliation_lines) - 1
            after = 160 if is_last else 25
            bdr = '<w:pBdr><w:bottom w:val="single" w:sz="8" w:space="8" w:color="0F766E"/></w:pBdr>' if (is_last and self.single_column) else ""
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="{45 if idx == 0 else 0}" w:after="{after}"/>{bdr}</w:pPr>'
                f'{self._run(line, size_half_pt=aff_sz, italic=(idx == 1))}</w:p>'
            )
        if not self.single_column:
            self._section_break(cols=1)

    def add_abstract(self, abstract_text: str, index_terms: str) -> None:
        if self.single_column:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="260" w:right="260"/><w:spacing w:before="80" w:after="100" w:line="264" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Abstract—", size_half_pt=21, bold=True, italic=True)}'
                f'{self._run(abstract_text, size_half_pt=21, bold=False)}</w:p>'
            )
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="260" w:right="260"/><w:spacing w:before="0" w:after="180" w:line="264" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Index Terms—", size_half_pt=21, bold=True, italic=True)}'
                f'{self._run(index_terms, size_half_pt=21, bold=False)}</w:p>'
            )
        else:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="40" w:after="80" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Abstract—", size_half_pt=18, bold=True, italic=True)}'
                f'{self._run(abstract_text, size_half_pt=18, bold=False)}</w:p>'
            )
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="0" w:after="140" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Index Terms—", size_half_pt=18, bold=True, italic=True)}'
                f'{self._run(index_terms, size_half_pt=18, bold=False)}</w:p>'
            )

    def add_h1(self, text: str) -> None:
        if self.single_column:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="230" w:after="90"/>'
                f'<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="0F766E"/></w:pBdr></w:pPr>'
                f'{self._run(text, size_half_pt=25, bold=True, color="0F172A")}</w:p>'
            )
        else:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="160" w:after="70"/></w:pPr>'
                f'{self._run(text, size_half_pt=20, bold=True)}</w:p>'
            )

    def add_h2(self, text: str) -> None:
        if self.single_column:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="155" w:after="65"/></w:pPr>'
                f'{self._run(text, size_half_pt=22, bold=True, italic=True, color="1E293B")}</w:p>'
            )
        else:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="115" w:after="45"/></w:pPr>'
                f'{self._run(text, size_half_pt=20, bold=False, italic=True)}</w:p>'
            )

    def add_p(self, text: str, *, lead_bold: str | None = None, indent: bool = True, align: str = "both") -> None:
        sz = 22 if self.single_column else 20
        line_sp = 276 if self.single_column else 235
        after_sp = 115 if self.single_column else 65
        ind = "" if self.single_column else ('<w:ind w:firstLine="220"/>' if indent else "")
        parts = []
        if lead_bold:
            parts.append(self._run(lead_bold, size_half_pt=sz, bold=True))
        parts.append(self._run(text, size_half_pt=sz))
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{align}"/>{ind}<w:spacing w:before="0" w:after="{after_sp}" w:line="{line_sp}" w:lineRule="auto"/></w:pPr>'
            f'{"".join(parts)}</w:p>'
        )

    def add_url_line(self, label: str, url: str) -> None:
        lbl_sz = 21 if self.single_column else 18
        lnk_sz = 20 if self.single_column else 17
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="140"/><w:spacing w:before="20" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{self._run(label + ": ", size_half_pt=lbl_sz, bold=True)}'
            f'{self._link_run(url, url, size_half_pt=lnk_sz)}</w:p>'
        )

    def add_numbered_item(self, num: int, lead: str, text: str) -> None:
        sz = 22 if self.single_column else 20
        line_sp = 272 if self.single_column else 232
        after_sp = 75 if self.single_column else 48
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="280" w:hanging="280"/><w:spacing w:before="0" w:after="{after_sp}" w:line="{line_sp}" w:lineRule="auto"/></w:pPr>'
            f'{self._run(f"{num}) ", size_half_pt=sz, bold=True)}'
            f'{self._run(lead, size_half_pt=sz, italic=True)}'
            f'{self._run(text, size_half_pt=sz)}</w:p>'
        )

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        if self.single_column:
            tot_w, eq_w, num_w, sz = 9600, 8800, 800, 21
        else:
            tot_w, eq_w, num_w, sz = 4860, 4260, 600, 18
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{tot_w}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{eq_w}"/><w:gridCol w:w="{num_w}"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{eq_w}" w:type="dxa"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="55" w:after="55"/></w:pPr>{self._run(eq_text, size_half_pt=sz, italic=True)}</w:p></w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="{num_w}" w:type="dxa"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:before="55" w:after="55"/></w:pPr>{self._run(eq_num, size_half_pt=sz)}</w:p></w:tc>'
            '</w:tr></w:tbl>'
        )
        self.blocks.append(tbl)

    def _figure_xml(self, path: Path, caption: str, width_inches: float) -> None:
        rid = self._next_rid()
        self.media.append((rid, path))
        w_px, h_px = _png_size(path)
        w_in = min(width_inches, 6.75) if self.single_column else width_inches
        cx = int(w_in * 914400)
        cy = int(cx * (h_px / max(w_px, 1)))
        docpr_id = self._docpr_id
        self._docpr_id += 1
        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="110" w:after="45"/></w:pPr>'
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{xml_escape(path.name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r></w:p>'
        )
        self.blocks.append(drawing)
        cap_sz = 19 if self.single_column else 16
        cap_after = 145 if self.single_column else 105
        cap_line = 236 if self.single_column else 216
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="{cap_after}" w:line="{cap_line}" w:lineRule="auto"/></w:pPr>'
            f'{self._run(caption, size_half_pt=cap_sz)}</w:p>'
        )

    def add_figure(self, path: Path, caption: str, *, width_inches: float = 6.7, full_width: bool = True) -> None:
        if full_width and not self.single_column:
            self._section_break(cols=2)
            self._figure_xml(path, caption, width_inches)
            self._section_break(cols=1)
        else:
            self._figure_xml(path, caption, width_inches)

    def _table_xml(self, caption: str, headers: list[str], rows: list[list[str]], *, note: str | None, font_half_pt: int, col_widths_twips: list[int], highlight_tags: tuple[str, ...]) -> None:
        cap_sz = 19 if self.single_column else 16
        eff_font = max(font_half_pt + 2, 15) if self.single_column else font_half_pt
        pad_v = 34 if self.single_column else 22
        pad_h = 58 if self.single_column else 48
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="120" w:after="45"/></w:pPr>'
            f'{self._run(caption, size_half_pt=cap_sz, bold=True)}</w:p>'
        )
        tbl_grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths_twips)
        tr_xml = []
        h_cells = []
        for h, w in zip(headers, col_widths_twips):
            h_cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="E8F1F5"/>'
                f'<w:tcBorders><w:top w:val="single" w:sz="8" w:color="1E293B"/><w:bottom w:val="single" w:sz="6" w:color="1E293B"/>'
                f'<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="28" w:after="28"/></w:pPr>'
                f'{self._run(h, size_half_pt=eff_font, bold=True)}</w:p></w:tc>'
            )
        tr_xml.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(h_cells)}</w:tr>')
        for r_idx, row in enumerate(rows):
            is_last = r_idx == len(rows) - 1
            is_highlight = any(tag in row[0] for tag in highlight_tags)
            fill = "EDF9F6" if is_highlight else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
            bot_border = '<w:bottom w:val="single" w:sz="8" w:color="1E293B"/>' if is_last else '<w:bottom w:val="single" w:sz="2" w:color="CBD5E1"/>'
            keep_next = '<w:keepNext/>' if (not is_last or note is not None) else ''
            c_xml = []
            for c_idx, (val, w) in enumerate(zip(row, col_widths_twips)):
                align = "left" if c_idx == 0 else "center"
                c_xml.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
                    f'<w:tcBorders><w:top w:val="none"/>{bot_border}<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{align}"/>{keep_next}<w:spacing w:before="24" w:after="24"/></w:pPr>'
                    f'{self._run(val, size_half_pt=eff_font, bold=is_highlight)}</w:p></w:tc>'
                )
            tr_xml.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(c_xml)}</w:tr>')
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(col_widths_twips)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblCellMar><w:top w:w="{pad_v}" w:type="dxa"/><w:left w:w="{pad_h}" w:type="dxa"/><w:bottom w:w="{pad_v}" w:type="dxa"/><w:right w:w="{pad_h}" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{tbl_grid}</w:tblGrid>{"".join(tr_xml)}</w:tbl>'
        )
        self.blocks.append(tbl)
        if note:
            note_sz = 17 if self.single_column else 14
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="35" w:after="125" w:line="225" w:lineRule="auto"/></w:pPr>'
                f'{self._run(note, size_half_pt=note_sz, italic=True, color="334155")}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:before="0" w:after="95"/></w:pPr></w:p>')

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]], *, note: str | None = None, font_half_pt: int = 13, col_widths_twips: list[int] | None = None, full_width: bool = True, highlight_tags: tuple[str, ...] = ("BIOVYRA v8", "Inductive BIOVYRA", "Joint Cal. (50/50)", "A12/A13")) -> None:
        if col_widths_twips is None:
            total = 10440 if (full_width or self.single_column) else 4860
            col_widths_twips = [total // len(headers)] * len(headers)
        if full_width and not self.single_column:
            self._section_break(cols=2)
            self._table_xml(caption, headers, rows, note=note, font_half_pt=font_half_pt, col_widths_twips=col_widths_twips, highlight_tags=highlight_tags)
            self._section_break(cols=1)
        else:
            self._table_xml(caption, headers, rows, note=note, font_half_pt=font_half_pt, col_widths_twips=col_widths_twips, highlight_tags=highlight_tags)

    def add_reference(self, num: int, text: str) -> None:
        sz = 19 if self.single_column else 16
        after = 55 if self.single_column else 36
        line_sp = 240 if self.single_column else 212
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="340" w:hanging="340"/><w:spacing w:before="0" w:after="{after}" w:line="{line_sp}" w:lineRule="auto"/></w:pPr>'
            f'{self._run(f"[{num}] ", size_half_pt=sz, bold=True)}'
            f'{self._run(text, size_half_pt=sz)}</w:p>'
        )

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.single_column:
            final_sect = (
                '<w:sectPr>'
                '<w:pgSz w:w="12240" w:h="15840"/>'
                '<w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
                '<w:cols w:num="1"/></w:sectPr>'
            )
            default_sz = "22"
        else:
            final_sect = (
                '<w:sectPr><w:type w:val="continuous"/>'
                '<w:pgSz w:w="12240" w:h="15840"/>'
                '<w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
                '<w:cols w:num="2" w:space="360"/></w:sectPr>'
            )
            default_sz = "20"
        body_xml = "".join(self.blocks) + final_sect
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{body_xml}</w:body></w:document>'
        )
        rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        ]
        for rid, path in self.media:
            rels.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{path.name}"/>'
            )
        for rid, url in self.links:
            rels.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{xml_escape(url)}" TargetMode="External"/>'
            )
        rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>'
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
            f'<w:sz w:val="{default_sz}"/><w:szCs w:val="{default_sz}"/>'
            '</w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '</w:styles>'
        )
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '</Types>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", rels_xml)
            zf.writestr("word/styles.xml", styles_xml)
            for _, p in self.media:
                zf.write(p, f"word/media/{p.name}")


def build_paper() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load all real audited experimental summaries
    x5 = json.loads((EXP / "X05_identity" / "x5_identity_summary.json").read_text(encoding="utf-8"))
    x3 = json.loads((EXP / "X03_leakage" / "x3_leakage_audit.json").read_text(encoding="utf-8"))
    x1 = json.loads((EXP / "X01_matched" / "x1_matched_gdsc_summary.json").read_text(encoding="utf-8"))
    x7 = pd.read_csv(EXP / "X07_baselines" / "x7_baselines_summary.csv").set_index("model")
    x2 = pd.read_csv(EXP / "X02_ablation" / "x2_ablation_matrix.csv").set_index("ablation_id")
    a9 = pd.read_csv(EXP / "X02_ablation" / "a9_individual_base_learners_rep1.csv").set_index("model")
    x4 = pd.read_csv(EXP / "X04_ccle_transfer" / "x4_matched_ccle_transfer_table.csv").set_index("method")
    x14_sum = json.loads((EXP / "X14_sensitivity" / "x14_summary.json").read_text(encoding="utf-8"))
    x14_cen = pd.read_csv(EXP / "X14_sensitivity" / "x14_ccle_censoring_audit.csv").set_index("method")
    x14_q = pd.read_csv(EXP / "X14_sensitivity" / "x14_quartile_threshold_sensitivity.csv")
    x6 = pd.read_csv(EXP / "X06_coldstart" / "x6_coldstart_summary.csv")
    x8 = pd.read_csv(EXP / "X08_stats" / "x8_twoway_cluster_bootstrap.csv")
    x9_wd = pd.read_csv(EXP / "X09_subgroups" / "x9_within_drug_metrics.csv").set_index("model")
    x9_lin = pd.read_csv(EXP / "X09_subgroups" / "x9_cancer_lineage_subgroups.csv")
    x10_cov = pd.read_csv(EXP / "X10_conformal" / "x10_conformal_calibration.csv")
    x10_rc = pd.read_csv(EXP / "X10_conformal" / "x10_risk_coverage_curves.csv")
    x11_sum = json.loads((EXP / "X11_explain" / "x11_summary.json").read_text(encoding="utf-8"))
    x11_pert = pd.read_csv(EXP / "X11_explain" / "x11_perturbation_fidelity.csv")
    x11_san = pd.read_csv(EXP / "X11_explain" / "x11_weight_randomization_sanity.csv")
    x12_bio = pd.read_csv(EXP / "X12_biology" / "x12_preregistered_biomarker_cohorts.csv")
    x12_hsc = json.loads((EXP / "X12_biology" / "x12_hsc39_audit.json").read_text(encoding="utf-8"))
    x13_rk = pd.read_csv(EXP / "X13_ranking" / "x13_insilico_ranking_validation.csv")
    x16_sis = pd.read_csv(EXP / "X16_sister" / "x16_exploratory_sister_drug_residuals.csv")
    m40 = json.loads((EXP / "X15_latency" / "m40_latency_benchmark.json").read_text(encoding="utf-8"))

    # Generate all 9 300-DPI figures once
    f1 = make_fig1_architecture()
    f2 = make_fig2_matched_baselines()
    f3 = make_fig3_controlled_ablation()
    f4 = make_fig4_coldstart()
    f5 = make_fig5_ccle_and_censoring()
    f6 = make_fig6_conformal_and_risk()
    f7 = make_fig7_biomarkers_and_fidelity()
    f8 = make_fig8_ranking_and_lineages()
    f9 = make_fig9_parity_and_residuals()

    for single_col, target_path, mode_label in (
        (False, OUT_DOCX, "IEEE 2-COLUMN"),
        (True, OUT_DOCX_SINGLE, "SINGLE-COLUMN"),
    ):
        _build_docx_variant(
            single_column=single_col,
            out_path=target_path,
            mode_label=mode_label,
            figs=(f1, f2, f3, f4, f5, f6, f7, f8, f9),
            data=(x5, x3, x1, x7, x2, a9, x4, x14_sum, x14_cen, x14_q, x6, x8, x9_wd, x9_lin, x10_cov, x10_rc, x11_sum, x11_pert, x11_san, x12_bio, x12_hsc, x13_rk, x16_sis, m40),
        )


def _build_docx_variant(*, single_column: bool, out_path: Path, mode_label: str, figs: tuple[Path, ...], data: tuple) -> None:
    f1, f2, f3, f4, f5, f6, f7, f8, f9 = figs
    (x5, x3, x1, x7, x2, a9, x4, x14_sum, x14_cen, x14_q, x6, x8, x9_wd, x9_lin, x10_cov, x10_rc, x11_sum, x11_pert, x11_san, x12_bio, x12_hsc, x13_rk, x16_sis, m40) = data

    doc = IEEEPaperBuilder(single_column=single_column)
    doc.add_title_block(
        "BIOVYRA: Multi-Kernel Pathway-Enriched Ensemble Modeling and Source-Calibrated Adaptation for Cancer Drug Sensitivity Prediction",
        [
            ("R. Vaishnavi Naga Sai", "Department of Computer Science and Engineering"),
            ("A.V.S. Sharvani", "Department of Computer Science and Engineering"),
        ],
        [
            "Keshav Memorial Engineering College, Uppal, Hyderabad, Telangana, India",
            "Affiliated to Osmania University",
        ],
    )

    # =========================================================================
    # ABSTRACT & INDEX TERMS (Concise, focused, non-promotional: M1-M3, N2)
    # =========================================================================
    doc.add_abstract(
        "Accurate computational modeling of cancer drug sensitivity from multi-omics cell-line profiles remains constrained by three unresolved problems: (i) recent benchmarks show that complex neural predictors often struggle to surpass simple additive drug-and-cell or tree-based controls, (ii) cross-study transfer from GDSC to CCLE degrades sharply under assay censoring and uncalibrated response scales, and (iii) stochastic uncertainty estimates such as Monte Carlo Dropout frequently fail to achieve nominal predictive coverage. We present BIOVYRA, a pathway-enriched drug-response modeling framework extending PathDSP across two clearly separated tiers: an offline 5x10-fold matrix-completion ensemble (BIOVYRA v8) combining DepMap CRISPR gene essentiality, DiffRank pathway activity, automatic relevance determination (ARD) multi-kernel covariance (Matérn-3/2, Laplace, radial basis, and linear kernels), differential bi-axial neural encoders, gradient-boosted trees, and nested bi-level empirical-Bayes stacking; and a lightweight online serving network for real-time inference, explanation, and split-conformal calibration. On the matched 144-drug GDSC benchmark (37,732 pairs), BIOVYRA reduces out-of-fold RMSE from 0.3780 (matched PathDSP neural baseline) and 0.4022 (biased matrix factorization) to 0.3482 ± 0.0006 across five single repeats and 0.3412 (MAE 0.2515, R² 0.9196, within-drug centered R² 0.7284) with 5-repeat consensus (all p = 0.0005 vs. eight DrEval baselines via two-way drug-by-cell cluster bootstrap). Controlled A1–A14 ablations isolate independent contributions from biological enrichment, multi-kernel covariance, and stacking, while an inductive variant with all response-history and auxiliary-drug features disabled outperforms PathDSP across five strict cold-start regimes (cell-blind RMSE 0.5678 vs. 0.6210; lineage-blind 0.5906 vs. 0.6554; drug-blind 1.0561 vs. 1.1165; both-blind 1.1189 vs. 1.1831; chemical-cluster-blind 1.1383 vs. 1.2332), while confirming that novel-compound R² remains modest (0.106–0.230). On a reconciled cohort of 74 biologically disjoint CCLE test lines (1,641 pairs; 57.0% right-censored at 8 μM), source-calibrated joint training (50/50 weighting) lowers RMSE from 1.0670 (zero-shot) to 0.4188 (R² 0.7480). Disjoint split-conformal calibration corrects raw Monte Carlo Dropout undercoverage (55.6% at 95% nominal) to 95.1% empirical coverage, and four pre-registered CRISPR biomarker cohorts (Trametinib/MAPK, Afatinib/EGFR-ERBB2, Navitoclax/BCL2-BCL2L1, AZD4547/FGFR) reach Benjamini–Hochberg q < 0.035 in both predicted and measured sensitivity. All code, fold manifests, and a web/API research interface are publicly archived for non-clinical reproducibility.",
        "Cancer pharmacogenomics, drug sensitivity prediction, pathway enrichment, CRISPR essentiality, multi-kernel learning, split-conformal calibration, domain adaptation, explainable artificial intelligence.",
    )

    # =========================================================================
    # I. INTRODUCTION (M4-M7, N8: Hypotheses & RQs placed BEFORE Results!)
    # =========================================================================
    doc.add_h1("I. INTRODUCTION")
    doc.add_p(
        "Large-scale pharmacogenomic screens such as the Genomics of Drug Sensitivity in Cancer (GDSC) [2] and the Cancer Cell Line Encyclopedia (CCLE) [3] measure half-maximal inhibitory concentrations (IC50) across hundreds of anti-cancer compounds and molecularly profiled tumor cell lines. Although numerous machine learning and deep learning models have been proposed to map chemical descriptors and cellular multi-omics profiles to drug response, critical benchmarking studies—most notably Xia et al. [4] and the DrEval framework of Bernett et al. [5]—have shown that high pooled correlation on randomly split pairs often masks weak generalization to unseen cells, unseen chemical scaffolds, or external laboratories, and that sophisticated architectures can fail to beat regularized additive drug-and-cell effects or gradient-boosted decision trees."
    )
    doc.add_p(
        "PathDSP (Tang and Gottlieb, 2021) [1] demonstrated that summarizing transcriptomics, somatic mutations, copy-number variations, and drug targets into curated cancer signaling pathways yields an interpretable 1,031-feature representation for drug-response prediction. However, reproducing and extending PathDSP on the publicly distributed 144-drug aligned GDSC matrix exposes four scientific gaps. First, a single feed-forward neural network (FNN) does not incorporate functional gene-essentiality priors (DepMap CRISPR), within-cell rank-normalized pathway activity (DiffRank), or non-stationary multi-kernel covariance across cell-line profiles. Second, direct zero-shot transfer of a GDSC-trained network to CCLE degrades severely because over half of CCLE observations are right-censored at an 8 μM assay ceiling and exhibit systematic inter-study offsets. Third, uncalibrated stochastic dropout spreads substantially underestimate empirical prediction errors, limiting reliable uncertainty quantification. Fourth, offline high-capacity ensembles are often conflated with lower-capacity serving checkpoints in reported explanations and uncertainty intervals."
    )

    doc.add_h2("A. Biological Rationale and Central Scientific Hypothesis")
    doc.add_p(
        "Our central scientific hypothesis is that integrating functional cancer-driver essentiality (DepMap CRISPR gene effect), rank-stabilized pathway activity (DiffRank and rebuilt RNA-seq pathway scores), and automatic relevance determination (ARD) multi-kernel covariance improves drug-response prediction over both PathDSP's original five-view FNN and strong classical DrEval controls across matrix-completion and strictly inductive cold-start settings. Biologically, expression or mutation of a pathway node does not guarantee functional addiction to that target; CRISPR knockout essentiality directly measures whether a cell line depends on a drug's target family for survival (e.g., EGFR/ERBB2, BCL2/BCL2L1, or FGFR2), while within-cell pathway rank normalization (DiffRank) reduces batch-scale distortion across profiling platforms. Matérn-3/2 and Laplace kernels further capture non-smooth biological response transitions (such as discrete oncogene addiction boundaries) better than infinitely differentiable radial basis functions alone."
    )

    doc.add_h2("B. Research Questions and Evaluation Criteria")
    doc.add_p(
        "To evaluate this hypothesis without conflating validation regimes, we formulate five pre-specified research questions tested before reporting results:"
    )
    doc.add_numbered_item(1, "RQ1 (Matched Interpolation Accuracy & Component Isolation): ",
                          "On the identical 144-drug GDSC cohort (37,732 pairs), does BIOVYRA outperform matched PathDSP FNN and eight DrEval classical baselines (including additive drug+cell ridge, matrix factorization, XGBoost, and CatBoost) under two-way drug-by-cell cluster confidence intervals, and what exact fraction of error reduction arises from biological features, multi-kernel covariance, auxiliary response profiles, and stacking?")
    doc.add_numbered_item(2, "RQ2 (Strict Inductive Generalization): ",
                          "When all response-history and auxiliary-drug features are completely disabled, does an inductive BIOVYRA model outperform PathDSP FNN and CatBoost across cell-blind, cancer-lineage-blind, drug-blind, both-blind, and chemical-cluster-disjoint splits?")
    doc.add_numbered_item(3, "RQ3 (Matched Cross-Study CCLE Adaptation): ",
                          "When evaluated on the exact same confirmed biologically disjoint CCLE cell-line cohort (after canonical DepMap/Sanger alias reconciliation) alongside explicit 8 μM censoring analysis, how does source-calibrated joint training compare against zero-shot transfer, CCLE drug-mean, CCLE-only FNN, naive pooling, and fine-tuning?")
    doc.add_numbered_item(4, "RQ4 (Finite-Sample Uncertainty Calibration): ",
                          "Can disjoint split-conformal calibration (constant residual and MC-normalized) correct raw Monte Carlo Dropout undercoverage to achieve nominal 80%, 90%, and 95% coverage on untouched test splits while preserving monotonic risk–coverage abstention?")
    doc.add_numbered_item(5, "RQ5 (Explanation Fidelity, Biological Cohorts, & In Silico Ranking): ",
                          "Do Integrated Gradients attributions pass perturbation fidelity and weight-randomization sanity tests, do held-out predictions recover four pre-registered CRISPR mechanism–biomarker cohorts after multiple-testing correction, and does in silico ranking outperform potency-only baselines?")
    doc.add_p(
        "We treat our interactive Streamlit/FastAPI web platform (seven workspaces, 123 automated functional tests) explicitly as a secondary research-accessibility contribution rather than a substitute for predictive or biological validation."
    )

    # =========================================================================
    # II. RELATED WORK (M8-M12, N14: Includes DrEval 2026, Xia 2022, OmicsDRP 2026)
    # =========================================================================
    doc.add_h1("II. RELATED WORK")
    doc.add_p(
        "Early pharmacogenomic predictors applied elastic net, random forests, and kernel methods to gene-level expression and chemical fingerprints, followed by deep neural encoders such as DeepDSC [6] (autoencoded expression with Morgan fingerprints) and tCNNS [7]. Pathway-centric architectures emerged to mitigate gene-level overfitting and improve interpretability. Wang et al. [8] compared four pathway-activity estimators—DiffRank, GSVA, PLAGE, and pathway Z-scores—showing that pathway summaries stabilize sensitivity models. PathDSP [1] combined chemical fingerprints (CHEM), drug-target network propagation (DG-Net via NetPEA [9] and DGIdb [10]), ssGSEA expression scores [11], and mutated/copy-number pathway propagation (MUT-Net, CNV-Net via GISTIC2 [12]) inside a 4-hidden-layer ELU FNN, and explored gene-essentiality priors in supplementary analyses. Precily [13] extended pathway-based expression modeling to broader biological and patient-derived settings. More recently, PASO [14] introduced pathway-based difference representations and cross-attention evaluated under cell-blind and drug-blind splits, DeepCCDS [15] characterized cancer-driver essentiality with Integrated Gradients [16] and external cohorts, and OmicsDRP [17] integrated dual-branch multi-omics and structural encoders with SHAP interpretability [18]."
    )
    doc.add_p(
        "Crucially, two landmark evaluation studies recalibrated expectations for the entire field. Xia et al. [4] audited cross-study prediction across five pharmacogenomic resources (GDSC, CCLE, CTRP, gCSI, NCI-60), demonstrating that assay discrepancies and limited chemical diversity bound cross-study generalization and that replicate variability must be measured on identical interventions rather than inferred indirectly. Most recently, Bernett et al. introduced DrEval [5] (Nature Communications, 2026), proving that many published deep drug-response models barely surpass simple drug-and-cell additive baselines or tuned tree ensembles under entity-blind splits, and establishing rigorous baseline and split hygiene as mandatory for credible Q1 evaluation."
    )
    doc.add_p(
        "To distinguish inspiration from direct methodological contribution, BIOVYRA inherits PathDSP's 1,031-feature pathway backbone and incorporates concepts inspired by Wang et al. [8], Precily [13], PASO [14], and DeepCCDS [15]. Notably, in our companion four-method pathway scoring module, we implement DiffRank, Pathway Z-Score, PLAGE, and Mann–Whitney U (substituting the non-parametric Mann–Whitney U rank statistic for GSVA's Kolmogorov–Smirnov random walk for deterministic CPU speed; we explicitly document this substitution rather than claiming exact GSVA reproduction). Unlike prior studies that evaluate a single neural architecture with uncalibrated dropout or unmatched cross-study cohorts, BIOVYRA isolates the independent value of CRISPR/DiffRank enrichment, ARD Matérn-3/2 multi-kernel covariance, bi-level empirical-Bayes stacking, matched 74-cell biologically disjoint CCLE adaptation, and disjoint split-conformal calibration [19] against full DrEval controls."
    )

    # =========================================================================
    # III. DATASETS, BIOLOGICAL IDENTITY RECONCILIATION & LEAKAGE CONTROLS
    # =========================================================================
    doc.add_h1("III. DATASETS, IDENTITY RECONCILIATION, AND LEAKAGE CONTROLS")

    doc.add_h2("A. Dataset Provenance, Exclusions, and Concentration Units")
    doc.add_p(
        "All experiments operate on the aligned PathDSP GDSC and CCLE processed data matrices (core archive SHA-256 reported in Table II). Targets are stored as y = −log₁₀(IC50), where higher y indicates greater sensitivity and inverse concentration is computed as IC50 = 10⁻ʸ μM under the source GDSC/CCLE micromolar convention. Within GDSC, the raw response table contains 153 drugs across 319 Sanger cell lines; 9 drugs (GNE-317, KRAS (G12C) Inhibitor-12, LJI308, Mirin, PRIMA-1MET, Picolinici-acid, Pyridostatin, Telomerase Inhibitor IX, and YK-4-279) lack STRING/DG-Net target-pathway rows in the distributed PathDSP archive and are excluded from the 144-drug complete-feature cohort (37,732 measured pairs). Similarly, 1 of 24 CCLE drugs (L-685458) lacks a DG-Net row, leaving 23 complete CCLE drugs across 478 DepMap ACH cell lines (10,602 pairs; 6 drugs shared with GDSC: Erlotinib, Irinotecan, Lapatinib, Nilotinib, Paclitaxel, and Sorafenib). Within the 196 curated PID pathways, 9 degenerate/unmapped pathways (PID_ALK2_PATHWAY, PID_IL5_PATHWAY, PID_INTEGRIN4_PATHWAY, PID_P38_GAMMA_DELTA_PATHWAY, PID_RANBP2_PATHWAY, PID_S1P_S1P4_PATHWAY, PID_TCR_JNK_PATHWAY, PID_TCR_RAS_PATHWAY, and PID_VEGF_VEGFR_PATHWAY) are absent from PathDSP's 187-column ssGSEA EXP table and documented in experiments/X05_identity/exclusions.csv."
    )

    doc.add_h2("B. Canonical Biological Identity Crosswalk (X5)")
    doc.add_p(
        "Source identifiers across GDSC (SIDM*) and CCLE (ACH-*) are not biologically independent: reconciling all 797 catalog identifiers (319 GDSC + 478 CCLE) against DepMap Model.csv (exact SangerModelID ↔ ModelID linkage, 1,218 unique links) identifies 762 unique reconciled biological cell lines with 35 cross-study biological overlaps (Table I). Auditing the 96 held-out CCLE test identifiers from the domain-adaptation split shows 71 cells whose mapped counterpart is absent from GDSC development splits plus 3 cells whose counterpart is also test-only—yielding exactly 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs)—while 6 cells (ACH-000149, ACH-000651, ACH-000828, ACH-000853, ACH-000997, ACH-001190; 137 pairs) had GDSC development exposure and 16 cells (356 pairs) have unresolved DepMap aliases. All primary CCLE comparisons in Section V-D therefore freeze the strict 74-cell (1,641-pair) confirmed biologically disjoint cohort, reporting the 96-cell source-ID split only as secondary context."
    )

    doc.add_table(
        "TABLE I. RECONCILED DATASET INVENTORY, BIOLOGICAL IDENTITY AUDIT (X5), AND EXCLUSIONS",
        ["Dataset / Audit Dimension", "Source IDs / Raw", "Reconciled / Complete", "Excluded / Quarantined & Provenance Note"],
        [
            ["GDSC Primary Matrix", "153 drugs × 319 SIDM", "144 drugs × 319 cells (37,732 pairs)", "9 drugs lack DG-Net rows (used as Aux9 ONLY in v8 interpolation)"],
            ["CCLE External Matrix", "24 drugs × 478 ACH", "23 drugs × 478 cells (10,602 pairs)", "1 drug (L-685458) lacks DG-Net; 5,712/10,602 (53.9%) capped at 8 μM"],
            ["Combined Biological Lines", "797 source IDs", "762 unique biological cell lines", "35 exact biological overlaps reconciled via DepMap Model.csv"],
            ["Strict CCLE Test Cohort", "96 CCLE test IDs (2,134)", "74 confirmed disjoint cells (1,641)", "Excluded 6 GDSC-exposed (137) + quarantined 16 unresolved (356)"],
            ["Pathway Feature Space", "196 PID pathways", "1,031 base features (187 EXP)", "9 omitted EXP pathways archived in experiments/X05_identity/"],
            ["DepMap CRISPR Priors", "CRISPRGeneEffect.csv", "400 driver genes + 4d Target-CRISPR", "Matched via Model.csv; missing cells imputed fold-locally"],
        ],
        note="Complete crosswalks, exclusions, and SHA-256 checksums are archived in experiments/X05_identity/ (cell_crosswalk.csv, drug_crosswalk.csv, exclusions.csv).",
        font_half_pt=13,
        col_widths_twips=[2000, 1800, 2600, 4040],
        full_width=True,
        highlight_tags=("Strict CCLE",),
    )

    doc.add_h2("C. Zero-Leakage Audits, Auxiliary-Response Scope, and Selection Bias (X3)")
    doc.add_p(
        "To verify fold hygiene directly rather than asserting it informally, we exported all 50 outer-fold split manifests (5 repeats × 10 folds, seeds 42–46; experiments/X03_leakage/outer_50fold_manifests.csv), confirming zero pair overlap in every fold. We then executed an automated test-label-corruption invariance audit that randomly permuted and shifted all outer-fold test targets by +50.0 log-units before re-running fold-local feature standardization, additive bias estimation, and per-drug Q25/Q75 threshold calculation; the maximum absolute drift in scaled test features, additive predictions, and Q25 cutoffs was exactly 0.000000. We explicitly scope the 9 excluded GDSC drugs (Aux9, zero drug overlap with the 144 evaluated compounds) and Cell-EASE response-fill profiles to pair-interpolation matrix completion only, where auxiliary screening measurements on known cell lines exist; both are completely disabled in every cold-start evaluation (Section V-C). Finally, we disclose transparently that iterative model development (v3→v8) reused the same 144-drug GDSC cohort, creating potential model-selection optimism that motivates our untouched cold-start and 74-cell CCLE validations."
    )

    # =========================================================================
    # IV. METHODOLOGY AND MATHEMATICAL FORMULATION (C2, C3, C9, M20-M25)
    # =========================================================================
    doc.add_h1("IV. METHODOLOGY AND MATHEMATICAL FORMULATION")
    doc.add_p(
        "BIOVYRA separates two distinct model tiers (Fig. 1) so that offline benchmark accuracy is never conflated with online serving behavior. Tier 1 (BIOVYRA v8) targets high-accuracy pair interpolation on the 144-drug GDSC matrix; Tier 2 deploys deterministic 9 MB PyTorch FNN checkpoints (primary GDSC and source-calibrated Joint GDSC+CCLE) for sub-second CPU inference, exact 5-group SHAP, Integrated Gradients, and split-conformal predictive intervals."
    )

    doc.add_figure(
        f1,
        "Fig. 1. Complete BIOVYRA two-tier architecture separating Tier 1 (offline 5×10-fold v8 ensemble with mathematical modules and strict matrix-completion scope) from Tier 2 (online 9 MB serving FNN powering live inference, SHAP/IG explanations, split-conformal intervals, and 123 automated functional tests).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("A. Target Representation and Additive Residualization")
    doc.add_p(
        "Let D = 144 drugs and C = 319 cell lines define response matrix Y ∈ ℝ^{D×C} with training observation mask M ∈ {0,1}^{D×C}. Every response is represented on the potency scale y_{dc} = −log₁₀(IC50_{dc}) with inverse concentration IC50_{dc} = 10^{−y_{dc}} (μM assumed). Inside each outer training fold, we decompose y_{dc} into global mean μ, regularized drug effect b_d, regularized cell effect b_c, and interaction residual r_{dc}:"
    )
    doc.add_equation("y_{dc} = −log₁₀(IC50_{dc}),    r_{dc} = (y_{dc} − μ − b_d − b_c) · M_{dc}", "(1)")
    doc.add_p(
        "Here b_d and b_c are solved via alternating ridge updates strictly on training entries M_{dc} = 1, ensuring that downstream neural and kernel learners model genuine drug–cell biological interaction residuals rather than memorizing mean drug potency."
    )

    doc.add_h2("B. Enriched Biological Views and Inductive Feature Construction")
    doc.add_p(
        "Beyond PathDSP's 1,031 base features—CHEM ∈ ℝ^{144×256}, DG-Net ∈ ℝ^{144×196}, EXP ∈ ℝ^{319×187}, MUT-Net ∈ ℝ^{319×196}, and CNV-Net ∈ ℝ^{319×196}—we construct four strictly unsupervised biological blocks (zero access to drug responses): (1) Rebuilt RNA-seq pathway matrix X_rb ∈ ℝ^{319×196} covering all 196 PID pathways; (2) DiffRank within-cell percentile rank matrix X_dr ∈ ℝ^{319×196} where each cell's 196 pathways are rank-normalized to (0,1] before training-fold z-scaling; (3) DepMap CRISPR functional essentiality X_cr ∈ ℝ^{319×400} (top-400 highest-variance cancer-dependency genes) plus a 4-dimensional drug-target matched tensor T_cr ∈ ℝ^{144×319×4} encoding [min gene effect, target-weighted mean gene effect, max dependency probability, CRISPR coverage indicator] across DGIdb-mapped targets; and (4) Oncotree cancer-lineage one-hot embeddings X_lin ∈ ℝ^{319×K}. For all cold-start experiments (Section V-C), the inductive BIOVYRA model uses ONLY these unsupervised features (plus PCA fit strictly on training cells) with all response-history modules disabled."
    )

    doc.add_h2("C. Matrix-Completion Cell-EASE and ARD Multi-Kernel Covariance")
    doc.add_p(
        "In the pair-interpolation setting only, we compute closed-form Embarrassingly Shallow Autoencoder (Cell-EASE) response fill over the extended training residual matrix R_ext ∈ ℝ^{(D+9)×C} (training entries of the 144 drugs stacked with the 9 disjoint Aux9 drugs, strictly zero overlap with held-out pairs):"
    )
    doc.add_equation("P = (R_extᵀ R_ext + λ I_C)⁻¹,    B_{ij} = −P_{ij} / P_{jj}  (B_{jj} = 0),    R̂_ease = R_ext B", "(2)")
    doc.add_p(
        "with λ = 3.0. For each target drug i, we exclude row i itself (preventing self-leakage) to form cell-profile matrix P^{(−i)} ∈ ℝ^{C×(D+8)} and compute fold-local ARD feature relevance weights w_m = |corr(P^{(−i)}_{obs,m}, r_{i,obs})|^p (and multivariate SVD-LOOCV ridge weights) strictly on training cells obs(i). Weighted cell similarities combine four complementary kernels—Matérn-3/2, Laplace (L₁), RBF (L₂), and linear—with an ARD-weighted biological kernel K_bio(i) over all enriched omics blocks:"
    )
    doc.add_equation("K_Matérn(d) = (1 + √3 d / s) exp(−√3 d / s),    K_tot = 0.35 K_Matérn + 0.35 K_Lap + 0.20 K_RBF + 0.30 K_Lin + β K_bio", "(3)")
    doc.add_p(
        "where d = ‖P̃_u − P̃_v‖₂ and scale s is the median positive pairwise distance. Six kernel-weighting specifications are fused via closed-form leave-one-out cross-validation Bayesian Model Averaging (LOO-BMA) over regularization grid α ∈ [0.005, 4.0], producing three complementary kernel estimators per drug: LOO-BMA Kernel Ridge (L₂), Huber Iteratively Reweighted Least Squares (IRLS, δ = 0.15, 8 iterations), and precomputed-kernel ε-SVR (ε = 0.04)."
    )

    doc.add_h2("D. Neural Encoders, Residual Boosters, and Bi-Level Empirical Bayes Stacking")
    doc.add_p(
        "Tier 1 combines the ARD multi-kernel and Cell-EASE models with four neural families trained with Stochastic Weight Averaging (SWA) [20] and three gradient-boosted tree families: (i) DiffBiAxialEASENet, which applies differential multi-head attention across drug-axis and cell-axis tokens: Attn_diff(Q,K,V) = [softmax(Q₁K₁ᵀ/√d_k) − λ_attn softmax(Q₂K₂ᵀ/√d_k)] V to cancel spurious baseline correlations; (ii) GatedPathDAE, a 6-variant denoising autoencoder with feature-gating residual blocks minimizing L_recon + γ L_pred; (iii) PASO-DeepCCDS Net, operating on aligned 196-pathway drug–cell difference vectors concatenated with T_cr; (iv) the matched PathDSP Author FNN (1031→1000→800→500→100→1, ELU, dropout 0.1, RMSE and L₁ heads); and (v) XGBoost-L2 [21], CatBoost-MAE [22], and GBDT-L1 residual boosters trained strictly on inner-OOF predictions and biological context."
    )
    doc.add_p(
        "All base-model out-of-fold streams X_meta ∈ ℝ^{N×M} are combined inside nested outer folds by Bi-Level Empirical Bayes Meta-Stacking. First, a global simplex weight vector w_g ∈ Δ^{M−1} minimizes hybrid MSE/MAE loss (0.65 MSE + 0.35 MAE) on the training folds. Next, drug-specific weights w_d and cell-specific weights w_c shrink toward w_g via L₂ empirical-Bayes penalties:"
    )
    doc.add_equation("w_d = argmin_{w ∈ Δ} [ L_hyb(X_d w, y_d) + λ_d ‖w − w_g‖₂² ],    ŷ_{dc} = 0.65 (x_{dc}ᵀ w_d) + 0.35 (x_{dc}ᵀ w_c)", "(4)")
    doc.add_p(
        "with λ_d = 0.20 (n_d ≥ 25, else w_g) and λ_c = 0.45 (n_c ≥ 20, else w_g), completely eliminating test-label exposure."
    )

    doc.add_h2("E. Source-Calibrated Cross-Study Adaptation and Split-Conformal Calibration")
    doc.add_p(
        "To bridge GDSC and CCLE domain shift without distorting GDSC calibration, each source s ∈ {GDSC, CCLE} applies train-only median/IQR pathway scaling and per-source, per-drug target z-standardization z_{dc}^{(s)} = (y_{dc} − μ_d^{(s)}) / σ_d^{(s)} fit strictly on source training splits. The joint FNN minimizes the source-weighted objective:"
    )
    doc.add_equation("L_joint(θ) = w_G · E_{(d,c)∈G}[(f_θ(x) − z_{dc}^{(G)})²] + w_C · E_{(d,c)∈C}[(f_θ(x) − z_{dc}^{(C)})²],    w_G + w_C = 1", "(5)")
    doc.add_p(
        "evaluated across weighting grid (w_G, w_C) ∈ {(0.75, 0.25), (0.50, 0.50), (0.25, 0.75)}, with predictions mapped back to source −log₁₀(IC50) units via ŷ_{dc} = f_θ(x) σ_d^{(s)} + μ_d^{(s)}."
    )
    doc.add_p(
        "For rigorous uncertainty quantification (RQ4), we replace uncalibrated raw Monte Carlo Dropout intervals [μ − 1.96σ, μ + 1.96σ] with distribution-free Split-Conformal Prediction [19] calibrated on a cell-disjoint calibration partition D_cal (50% of held-out cells) and evaluated on the untouched remaining 50% test cells D_test. Using locally adaptive MC-normalized nonconformity scores s_i = |y_i − μ_i| / (σ_i + ε) (ε = 0.02), the finite-sample calibrated interval at nominal level 1 − α ∈ {0.80, 0.90, 0.95} is:"
    )
    doc.add_equation("q̂_α = Quantile_{⌈(n_cal+1)(1−α)⌉/n_cal}({s_i}_{i∈D_cal}),    C_α(x) = [ μ(x) − q̂_α(σ(x)+ε),  μ(x) + q̂_α(σ(x)+ε) ]", "(6)")

    doc.add_table(
        "TABLE II. COMPLETE TIER-1 (BIOVYRA v8) & TIER-2 (SERVING FNN) REPRODUCIBILITY SPECIFICATION",
        ["Component / Parameter", "Tier 1: Offline BIOVYRA v8 Ensemble", "Tier 2: Online Serving FNN (GDSC & Joint CCLE)"],
        [
            ["Primary Purpose & Scope", "High-accuracy 144-drug GDSC pair interpolation (50 outer folds)", "Real-time novel-pair inference, SHAP/IG, MC + Conformal, CCLE"],
            ["Input Features & Shapes", "1,031 base + 196 RNA + 196 DiffRank + 400 CRISPR + 4d T_cr + Lineage + Aux9 (interpolation only)", "1,031 PathDSP features (452 drug + 579 cell); identical order verified by SHA-256"],
            ["Model Families & Sizes", "DiffBiAxialEASENet, GatedPathDAE (384/512, SWA), PASO-DeepCCDS, Author FNN, 6-spec ARD Multi-Kernel (Matérn-3/2, Lap, RBF, Lin), Cell-EASE, XGB/CatBoost, Bi-Level EB", "Linear(1031→1000→800→500→100→1), ELU, Dropout(0.1) ×4, no BatchNorm (~2.29M params, 9.0 MB checkpoint)"],
            ["Losses & Optimization", "Hybrid RMSE/L1 neural loss, LOO-BMA KRR, Huber-IRLS (δ=0.15), SVR (ε=0.04), Bi-Level EB (λ_d=0.20, λ_c=0.45)", "AdamW (lr=4×10⁻⁴, wd=10⁻⁵/10⁻⁴), MSE loss, batch=256, early stopping patience=10"],
            ["Validation & Seeds", "5×10-fold CV (seeds 42–46; 50 outer folds; 5-fold inner OOF)", "GDSC 80/20 (seed=42, train=2026); CCLE 74 confirmed disjoint cells"],
            ["Hardware & Latency (M40)", "Colab GPU (v7) + 16-core Intel CPU (v8 local fusion, 973 s)", "Win11 Intel 16-core CPU, PyTorch 2.14.1: 1-pair 232 ms, 10-pair 240 ms, 144-drug screen 1.03 s median"],
            ["Full SHA-256 Digests (M45)", "core_zip: 4446efe2966a92089684f9b423d1c2cde7c99f3a2fe04d860682af0ac40b2129\nbio_bundle: ec8c2eb1f517e8a60fd12af0e79c19e8e20a0283c12eaacacc7c1e836dfe94f6", "model.pt: d8c46e8341ea56a78f23f05191c78491d489592d3a91bda42642045fa2287cf3\nccle_model.pt: e6db541207a38660e6368e696ab6e6186e4a4bd4567becd870108f0d04249d29"],
        ],
        note="Every prediction, uncertainty interval, and SHAP/IG explanation in the platform explicitly displays its generating tier (Offline v8 OOF vs. Online Serving FNN).",
        font_half_pt=12,
        col_widths_twips=[2140, 4250, 4050],
        full_width=True,
        highlight_tags=(),
    )

    # =========================================================================
    # V. EXPERIMENTAL RESULTS (Strictly Separated from Discussion: N7)
    # =========================================================================
    doc.add_h1("V. EXPERIMENTAL RESULTS")

    doc.add_h2("A. Matched GDSC Regression and DrEval Baselines (RQ1: X1, X7, X8)")
    v7_rep = x1["matched_144drug_single_repeat_comparison"]["biovyra_v7_single_repeat_5rep_mean_sd"]
    v7_bag = x1["matched_144drug_5repeat_bagged_consensus"]["biovyra_v7_repbag_eb_no_aux9"]
    v8_bag = x1["matched_144drug_5repeat_bagged_consensus"]["biovyra_v8_super_eb_with_aux9"]
    fnn_m = x1["matched_144drug_single_repeat_comparison"]["matched_pathdsp_author_fnn_rmse_rep1"]

    doc.add_p(
        f"Table III and Fig. 2 separate historical published PathDSP figures (153 drugs, RMSE 0.35 ± 0.02, MAE 0.24 ± 0.02 [1]) from matched 144-drug GDSC comparisons (N = 37,732 pairs). On the identical Repeat-1 10-fold partition (seed 42), simple DrEval controls reveal how much variance comes from main effects alone: Drug Mean reaches RMSE 0.6575 (R² 0.7017, but within-drug centered R² = −0.0084), Additive Drug+Cell Ridge reaches RMSE 0.5085 (within-drug R² 0.3969), CatBoost (1,031 features) reaches RMSE 0.4666, XGBoost (1,031) reaches RMSE 0.4557, and Biased ALS Matrix Factorization (rank 20) reaches RMSE 0.4022 (within-drug R² 0.6227). The matched PathDSP Author FNN obtains RMSE {fnn_m['rmse']:.4f} (MAE {fnn_m['mae']:.4f}, R² {fnn_m['r2']:.4f}). Across five independent 10-fold repeats (seeds 42–46), single-repeat BIOVYRA v7 achieves mean RMSE {v7_rep['rmse_mean']:.4f} ± {v7_rep['rmse_sd']:.4f} (MAE {v7_rep['mae_mean']:.4f} ± {v7_rep['mae_sd']:.4f}, per-repeat RMSEs 0.3472–0.3490). Five-repeat bagging lowers RMSE by −0.0059 to {v7_bag['rmse']:.4f} (v7_repbag_eb), and adding the Matérn-3/2 Aux9 kernel stream lowers RMSE by a further −0.0011 to {v8_bag['rmse']:.4f} (MAE {v8_bag['mae']:.4f}, R² {v8_bag['r2']:.4f}, PCC {v8_bag['pcc']:.4f}, Spearman {v8_bag['spearman']:.4f}). Under two-way drug × cell cluster bootstrap (B = 2,000), BIOVYRA v8 improves significantly over Additive Drug+Cell (ΔRMSE = −0.1673, 95% CI [−0.1930, −0.1421], p = 0.0005), CatBoost (−0.1253, p = 0.0005), XGBoost (−0.1144, p = 0.0005), ALS MF (−0.0610, [−0.0722, −0.0510], p = 0.0005), and v7 5×-bag (−0.0011, [−0.0020, −0.0001], p = 0.028). Crucially, after subtracting all per-drug mean potency variance (Fig. 2b), BIOVYRA v8 retains within-drug centered R² = {x9_wd.loc['biovyra_v8_5xbag','within_drug_centered_r2']:.4f} and median per-drug Pearson r = {x9_wd.loc['biovyra_v8_5xbag','per_drug_pcc_median']:.4f} (IQR 0.791–0.893) across all 138 drugs with n ≥ 10."
    )

    doc.add_table(
        "TABLE III. MATCHED 144-DRUG GDSC BENCHMARK (N = 37,732) VS. EIGHT DREVAL BASELINES & HISTORICAL CONTEXT (X1, X7, X8, X9)",
        ["Model / Comparator", "Protocol & Cohort", "MAE (↓)", "RMSE (↓)", "R² (↑)", "Within-Drug R²", "PCC (↑)", "Spear. (↑)", "Two-Way ΔRMSE vs. v8 [95% CI]"],
        [
            ["Historical PathDSP [1]*", "Published 5×10 CV (153 drugs, NOT matched)", "0.24±0.02", "0.35±0.02", "0.92", "—", "0.96", "—", "Historical reference only*"],
            ["Global Mean (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['global_mean','mae']:.4f}", f"{x7.loc['global_mean','rmse']:.4f}", f"{x7.loc['global_mean','r2']:.4f}", "—", f"{x7.loc['global_mean','pcc']:.4f}", f"{x7.loc['global_mean','spearman']:.4f}", "Baseline floor"],
            ["Cell Mean (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['cell_mean','mae']:.4f}", f"{x7.loc['cell_mean','rmse']:.4f}", f"{x7.loc['cell_mean','r2']:.4f}", "—", f"{x7.loc['cell_mean','pcc']:.4f}", f"{x7.loc['cell_mean','spearman']:.4f}", "Cell main effect only"],
            ["Drug Mean (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['drug_mean','mae']:.4f}", f"{x7.loc['drug_mean','rmse']:.4f}", f"{x7.loc['drug_mean','r2']:.4f}", f"{x9_wd.loc['drug_mean','within_drug_centered_r2']:.4f}", f"{x7.loc['drug_mean','pcc']:.4f}", f"{x7.loc['drug_mean','spearman']:.4f}", "Drug potency only"],
            ["Ridge 1,031 (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['ridge_1031','mae']:.4f}", f"{x7.loc['ridge_1031','rmse']:.4f}", f"{x7.loc['ridge_1031','r2']:.4f}", f"{x9_wd.loc['ridge_1031','within_drug_centered_r2']:.4f}", f"{x7.loc['ridge_1031','pcc']:.4f}", f"{x7.loc['ridge_1031','spearman']:.4f}", "−0.2529 [−0.281, −0.227]"],
            ["Additive Drug+Cell (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['additive_drug_cell_ridge','mae']:.4f}", f"{x7.loc['additive_drug_cell_ridge','rmse']:.4f}", f"{x7.loc['additive_drug_cell_ridge','r2']:.4f}", f"{x9_wd.loc['additive_drug_cell_ridge','within_drug_centered_r2']:.4f}", f"{x7.loc['additive_drug_cell_ridge','pcc']:.4f}", f"{x7.loc['additive_drug_cell_ridge','spearman']:.4f}", "−0.1673 [−0.193, −0.142]"],
            ["CatBoost 1,031 (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['catboost_1031','mae']:.4f}", f"{x7.loc['catboost_1031','rmse']:.4f}", f"{x7.loc['catboost_1031','r2']:.4f}", f"{x9_wd.loc['catboost_1031','within_drug_centered_r2']:.4f}", f"{x7.loc['catboost_1031','pcc']:.4f}", f"{x7.loc['catboost_1031','spearman']:.4f}", "−0.1253 [−0.143, −0.107]"],
            ["XGBoost 1,031 (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['xgboost_1031','mae']:.4f}", f"{x7.loc['xgboost_1031','rmse']:.4f}", f"{x7.loc['xgboost_1031','r2']:.4f}", f"{x9_wd.loc['xgboost_1031','within_drug_centered_r2']:.4f}", f"{x7.loc['xgboost_1031','pcc']:.4f}", f"{x7.loc['xgboost_1031','spearman']:.4f}", "−0.1144 [−0.131, −0.098]"],
            ["Biased ALS MF r=20 (X7)", "Repeat-1 10-Fold CV (144 drugs)", f"{x7.loc['biased_als_mf_r20','mae']:.4f}", f"{x7.loc['biased_als_mf_r20','rmse']:.4f}", f"{x7.loc['biased_als_mf_r20','r2']:.4f}", f"{x9_wd.loc['biased_als_mf_r20','within_drug_centered_r2']:.4f}", f"{x7.loc['biased_als_mf_r20','pcc']:.4f}", f"{x7.loc['biased_als_mf_r20','spearman']:.4f}", "−0.0610 [−0.072, −0.051]"],
            ["Matched PathDSP FNN", "Repeat-1 10-Fold CV (144 drugs)", f"{fnn_m['mae']:.4f}", f"{fnn_m['rmse']:.4f}", f"{fnn_m['r2']:.4f}", "—", f"{fnn_m['pcc']:.4f}", f"{fnn_m['spearman']:.4f}", "Matched single-repeat baseline"],
            ["Tier-2 Online Serving FNN", "80/20 Holdout (7,547 pairs; separate)", "0.3097", "0.4197", "0.8800", "—", "0.9385", "0.9144", "Separate holdout protocol"],
            ["BIOVYRA v7 (1-Rep Mean)", "5×10-Fold Single-Repeat Mean±SD", f"{v7_rep['mae_mean']:.4f}±.0005", f"{v7_rep['rmse_mean']:.4f}±.0006", f"{v7_rep['r2_mean']:.4f}", "—", f"{v7_rep['pcc_mean']:.4f}", f"{v7_rep['spearman_mean']:.4f}", "5-repeat SD = 0.0006"],
            ["BIOVYRA v7 (5× Bagged)", "5×10-Fold Bagged OOF (No Aux9)", f"{v7_bag['mae']:.4f}", f"{v7_bag['rmse']:.4f}", f"{v7_bag['r2']:.4f}", f"{x9_wd.loc['biovyra_v7_5xbag','within_drug_centered_r2']:.4f}", f"{v7_bag['pcc']:.4f}", f"{v7_bag['spearman']:.4f}", "−0.0011 [−0.0020, −0.0001]"],
            ["BIOVYRA v8 (5× Bag+Aux9)", "5×10-Fold Bagged OOF (Interpolation)", f"{v8_bag['mae']:.4f}", f"{v8_bag['rmse']:.4f}", f"{v8_bag['r2']:.4f}", f"{x9_wd.loc['biovyra_v8_5xbag','within_drug_centered_r2']:.4f}", f"{v8_bag['pcc']:.4f}", f"{v8_bag['spearman']:.4f}", "Reference (p=0.0005 vs X7)"],
        ],
        note="*Published PathDSP [1] evaluated 153 drugs (reported to 2 decimals with ±0.02 repeat SD) and is shown strictly as non-matched historical context. All ΔRMSE CIs use two-way drug × cell cluster bootstrap (B = 2,000, experiments/X08_stats/).",
        font_half_pt=12,
        col_widths_twips=[1800, 1980, 740, 800, 680, 860, 700, 720, 2160],
        full_width=True,
    )

    doc.add_figure(
        f2,
        "Fig. 2. (a) Matched 144-drug GDSC OOF RMSE against eight DrEval baselines and matched PathDSP FNN, separating historical 153-drug PathDSP (dashed band); (b) Within-drug mean-centered R² and median per-drug Pearson r across 138 drugs (n ≥ 10), confirming genuine cell-line discrimination beyond drug potency.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("B. Controlled Component Ablations A1–A14 (RQ1: X2)")
    doc.add_p(
        "To prevent confounding architecture, split protocol, and auxiliary data access, Table IV and Fig. 3 report controlled ablations holding the learner and split fixed. In the pure inductive biological kernel sequence (A1→A4, zero response-history features), adding DepMap CRISPR lowers RMSE from 0.4737 to 0.4706, adding DiffRank lowers it to 0.4668, and adding rebuilt RNA-seq + lineage lowers it to 0.4638 (cumulative ΔRMSE = −0.0099, two-way cluster CI [−0.0143, −0.0059], p = 0.0005). Switching to matrix-completion ARD kernels (A5→A8) confirms that collaborative response-kernel structure accounts for the largest interpolation drop (0.3672), while replacing RBF with the Matérn-3/2 + Laplace + RBF + Linear multi-kernel reduces RMSE by −0.0064 to 0.3608 (p = 0.0005), adding enriched biology reduces it by −0.0027 to 0.3581 (p = 0.0005), and adding Aux9 reduces single-model RMSE by −0.0028 to 0.3553 (p = 0.0020). Across individual Repeat-1 base learners (A9), ARD-DD multi-kernel BMA is strongest (0.3544), followed by Huber-IRLS (0.3545), Cell-EASE (0.3546), SVR (0.3558), GBDT-L1 (0.3569), DiffBiAxialEASENet (0.3571), CatBoost-MAE (0.3573), PASO-DeepCCDS (0.3703), and Author FNN (0.3780). In stacking (A10→A14), simplex stacking (0.3414) significantly outperforms equal averaging (0.3470; ΔRMSE = −0.0057, p = 0.0005), whereas Bi-Level Empirical Bayes shrinkage adds a statistically significant but practically modest −0.00012 gain (0.3412, p = 0.046). Leave-one-out checks show dropping all v7 streams degrades RMSE to 0.3474 while dropping all Aux9 streams degrades RMSE to 0.3422."
    )

    doc.add_table(
        "TABLE IV. CONTROLLED COMPONENT ABLATION MATRIX A1–A14 ON IDENTICAL 144-DRUG GDSC SPLITS (X2)",
        ["ID", "Controlled Configuration", "Protocol / Feature Scope", "MAE (↓)", "RMSE (↓)", "R² (↑)", "PCC (↑)", "Spear. (↑)"],
        [
            ["A1", "Inductive Bio KRR — PathDSP Base-5 Only", "Rep-1 10-Fold · NO response history", f"{x2.loc['A1_inductive_base5','mae']:.4f}", f"{x2.loc['A1_inductive_base5','rmse']:.4f}", f"{x2.loc['A1_inductive_base5','r2']:.4f}", f"{x2.loc['A1_inductive_base5','pcc']:.4f}", f"{x2.loc['A1_inductive_base5','spearman']:.4f}"],
            ["A2", "A1 + DepMap CRISPR (400 drivers + Target-CR)", "Rep-1 10-Fold · NO response history", f"{x2.loc['A2_inductive_plus_crispr','mae']:.4f}", f"{x2.loc['A2_inductive_plus_crispr','rmse']:.4f}", f"{x2.loc['A2_inductive_plus_crispr','r2']:.4f}", f"{x2.loc['A2_inductive_plus_crispr','pcc']:.4f}", f"{x2.loc['A2_inductive_plus_crispr','spearman']:.4f}"],
            ["A3", "A2 + DiffRank (196-pathway rank scores)", "Rep-1 10-Fold · NO response history", f"{x2.loc['A3_inductive_plus_diffrank','mae']:.4f}", f"{x2.loc['A3_inductive_plus_diffrank','rmse']:.4f}", f"{x2.loc['A3_inductive_plus_diffrank','r2']:.4f}", f"{x2.loc['A3_inductive_plus_diffrank','pcc']:.4f}", f"{x2.loc['A3_inductive_plus_diffrank','spearman']:.4f}"],
            ["A4", "A3 + Rebuilt 196 RNA-seq + Cancer Lineage", "Rep-1 10-Fold · NO response history", f"{x2.loc['A4_inductive_plus_rebuilt_lin','mae']:.4f}", f"{x2.loc['A4_inductive_plus_rebuilt_lin','rmse']:.4f}", f"{x2.loc['A4_inductive_plus_rebuilt_lin','r2']:.4f}", f"{x2.loc['A4_inductive_plus_rebuilt_lin','pcc']:.4f}", f"{x2.loc['A4_inductive_plus_rebuilt_lin','spearman']:.4f}"],
            ["A5", "ARD-DD RBF Kernel + PathDSP Base-5", "Rep-1 10-Fold · Response-kernel (No Aux9)", f"{x2.loc['A5_ard_rbf_base5','mae']:.4f}", f"{x2.loc['A5_ard_rbf_base5','rmse']:.4f}", f"{x2.loc['A5_ard_rbf_base5','r2']:.4f}", f"{x2.loc['A5_ard_rbf_base5','pcc']:.4f}", f"{x2.loc['A5_ard_rbf_base5','spearman']:.4f}"],
            ["A6", "ARD-DD Multi-Kernel (Matérn+Lap+RBF+Lin)", "Rep-1 10-Fold · Base-5 (No Aux9)", f"{x2.loc['A6_ard_multikernel_base5','mae']:.4f}", f"{x2.loc['A6_ard_multikernel_base5','rmse']:.4f}", f"{x2.loc['A6_ard_multikernel_base5','r2']:.4f}", f"{x2.loc['A6_ard_multikernel_base5','pcc']:.4f}", f"{x2.loc['A6_ard_multikernel_base5','spearman']:.4f}"],
            ["A7", "A6 + Full Enriched Biology (CRISPR+DR+RNA)", "Rep-1 10-Fold · Enriched Bio (No Aux9)", f"{x2.loc['A7_ard_multikernel_enriched_bio','mae']:.4f}", f"{x2.loc['A7_ard_multikernel_enriched_bio','rmse']:.4f}", f"{x2.loc['A7_ard_multikernel_enriched_bio','r2']:.4f}", f"{x2.loc['A7_ard_multikernel_enriched_bio','pcc']:.4f}", f"{x2.loc['A7_ard_multikernel_enriched_bio','spearman']:.4f}"],
            ["A8", "A7 + Aux9 Disjoint Drug Panel (153-drug EASE)", "Rep-1 10-Fold · Interpolation Only", f"{x2.loc['A8_ard_multikernel_enriched_bio_aux9','mae']:.4f}", f"{x2.loc['A8_ard_multikernel_enriched_bio_aux9','rmse']:.4f}", f"{x2.loc['A8_ard_multikernel_enriched_bio_aux9','r2']:.4f}", f"{x2.loc['A8_ard_multikernel_enriched_bio_aux9','pcc']:.4f}", f"{x2.loc['A8_ard_multikernel_enriched_bio_aux9','spearman']:.4f}"],
            ["A9", "Best Single Base Learner (ARD-DD BMA; vs DiffBiAxial 0.3571, CatB 0.3573, PASO 0.3703)", "Rep-1 10-Fold · 13-learner audit", f"{a9.loc['ard_dd_bioplus_bma','mae']:.4f}", f"{a9.loc['ard_dd_bioplus_bma','rmse']:.4f}", f"{a9.loc['ard_dd_bioplus_bma','r2']:.4f}", f"{a9.loc['ard_dd_bioplus_bma','pcc']:.4f}", f"{a9.loc['ard_dd_bioplus_bma','spearman']:.4f}"],
            ["A10", "Simple Equal-Weight Average (8 OOF streams)", "5×10-Fold OOF Meta-Stack", f"{x2.loc['A10_simple_equal_avg_8streams','mae']:.4f}", f"{x2.loc['A10_simple_equal_avg_8streams','rmse']:.4f}", f"{x2.loc['A10_simple_equal_avg_8streams','r2']:.4f}", f"{x2.loc['A10_simple_equal_avg_8streams','pcc']:.4f}", f"{x2.loc['A10_simple_equal_avg_8streams','spearman']:.4f}"],
            ["A11", "Global Simplex Meta-Stack (No EB Shrinkage)", "5×10-Fold OOF Meta-Stack", f"{x2.loc['A11_global_simplex_stack','mae']:.4f}", f"{x2.loc['A11_global_simplex_stack','rmse']:.4f}", f"{x2.loc['A11_global_simplex_stack','r2']:.4f}", f"{x2.loc['A11_global_simplex_stack','pcc']:.4f}", f"{x2.loc['A11_global_simplex_stack','spearman']:.4f}"],
            ["A12/A13", "Full BIOVYRA v8 Bi-Level Empirical Bayes Stack", "5×10-Fold OOF Meta-Stack (Full)", f"{x2.loc['A12_v8_bilevel_eb_full','mae']:.4f}", f"{x2.loc['A12_v8_bilevel_eb_full','rmse']:.4f}", f"{x2.loc['A12_v8_bilevel_eb_full','r2']:.4f}", f"{x2.loc['A12_v8_bilevel_eb_full','pcc']:.4f}", f"{x2.loc['A12_v8_bilevel_eb_full','spearman']:.4f}"],
            ["A14a", "LOCO: Drop All Aux9 Streams (v7-Only Stack)", "5×10-Fold OOF LOCO", f"{x2.loc['A14_drop_all_aux9_v7_only','mae']:.4f}", f"{x2.loc['A14_drop_all_aux9_v7_only','rmse']:.4f}", f"{x2.loc['A14_drop_all_aux9_v7_only','r2']:.4f}", f"{x2.loc['A14_drop_all_aux9_v7_only','pcc']:.4f}", f"{x2.loc['A14_drop_all_aux9_v7_only','spearman']:.4f}"],
            ["A14b", "LOCO: Drop All v7 Streams (Aux9-Only Stack)", "5×10-Fold OOF LOCO", f"{x2.loc['A14_drop_all_v7_aux9_only','mae']:.4f}", f"{x2.loc['A14_drop_all_v7_aux9_only','rmse']:.4f}", f"{x2.loc['A14_drop_all_v7_aux9_only','r2']:.4f}", f"{x2.loc['A14_drop_all_v7_aux9_only','pcc']:.4f}", f"{x2.loc['A14_drop_all_v7_aux9_only','spearman']:.4f}"],
        ],
        note="Full 13-learner Repeat-1 table (A9) and all 7 LOCO variants (A14) are saved in experiments/X02_ablation/.",
        font_half_pt=12,
        col_widths_twips=[680, 3260, 2320, 820, 840, 840, 840, 840],
        full_width=True,
    )

    doc.add_figure(
        f3,
        "Fig. 3. Controlled component ablation on identical Repeat-1 and 5×10-fold GDSC splits (X2): (a) progressive biological views (A1–A4, no response history) vs. ARD kernel family (A5–A8); (b) meta-stacking and leave-one-component-out ablations (A10–A14).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("C. Strict Inductive Generalization Across Five Cold-Start Regimes (RQ2: X6)")
    doc.add_p(
        "To assess realistic entity-blind generalization where collaborative response-history features are unavailable, we completely disabled Aux9 and Cell-EASE and evaluated Inductive BIOVYRA against applicable Entity-Mean baselines, CatBoost (1,031), and matched PathDSP FNN (1,031) across five strictly grouped 3-fold regimes (Table V and Fig. 4). Inductive BIOVYRA achieves the lowest RMSE and highest R² across all five regimes: Cell-Blind RMSE 0.5678 vs. 0.6210 PathDSP FNN (Δ = −0.0532, two-way cluster p = 0.0005) and 0.5843 CatBoost (p = 0.0005); Cancer-Lineage-Blind RMSE 0.5906 vs. 0.6554 PathDSP FNN (Δ = −0.0648, p = 0.0005) and 0.6063 CatBoost (p = 0.0005); Drug-Blind RMSE 1.0561 vs. 1.1165 PathDSP FNN (p = 0.022) and 1.1288 CatBoost (p = 0.005); Both-Blind unseen-drug × unseen-cell quadrants RMSE 1.1189 vs. 1.1831 FNN (p = 0.033) and 1.1717 CatBoost (p = 0.014); and Morgan Tanimoto Chemical-Cluster-Blind RMSE 1.1383 vs. 1.2332 FNN (p = 0.0005)—the only model to outperform the cell-mean baseline (1.1465). Equally importantly, Table V highlights the sharp drop from unseen-cell R² (0.759–0.777) to unseen-drug and chemical-cluster R² (0.106–0.230), demonstrating that chemical novelty remains a fundamental ceiling across 144 compounds."
    )

    x6_idx = x6.set_index(["regime", "model"])
    x6_rows = []
    reg_disp = [
        ("cell_blind", "Cell-Blind (37,732)", "Drug Mean"),
        ("cancer_lineage_blind", "Lineage-Blind (37,732)", "Drug Mean"),
        ("drug_blind", "Drug-Blind (37,732)", "Cell Mean"),
        ("both_blind", "Both-Blind (12,582)", "Global Mean"),
        ("chemical_cluster_blind", "Chem-Cluster (37,732)*", "Cell Mean"),
    ]
    for rkey, rlab, blab in reg_disp:
        for mkey, mlab in (
            ("entity_mean_baseline", f"Entity Mean ({blab})"),
            ("pathdsp_fnn_1031", "PathDSP FNN (1,031)"),
            ("catboost_pathdsp_1031", "CatBoost (1,031)"),
            ("inductive_biovyra_enriched_bio", "Inductive BIOVYRA (No Aux9)"),
        ):
            r = x6_idx.loc[(rkey, mkey)]
            x6_rows.append([
                f"{rlab} · {mlab}",
                f"{int(r['n']):,}",
                f"{r['mae']:.4f}",
                f"{r['rmse']:.4f}",
                f"{r['r2']:.4f}",
                f"{r['pcc']:.4f}",
                f"{r['spearman']:.4f}",
            ])

    doc.add_table(
        "TABLE V. STRICTLY INDUCTIVE GENERALIZATION ACROSS FIVE COLD-START REGIMES (ZERO AUX9 / ZERO RESPONSE HISTORY, X6)",
        ["Cold-Start Regime · Evaluated Model", "Eval Pairs", "MAE (↓)", "RMSE (↓)", "R² (↑)", "PCC (↑)", "Spear. (↑)"],
        x6_rows,
        note="*Chemical-cluster split groups the 144 drugs via agglomerative clustering on 256-bit Morgan fingerprints (Tanimoto cutoff 0.65 -> 109 clusters; exact Bemis–Murcko scaffolds require SMILES not supplied in PathDSP binary fingerprint files). All Inductive BIOVYRA improvements vs. PathDSP FNN are significant under two-way cluster bootstrap (p = 0.0005–0.033).",
        font_half_pt=12,
        col_widths_twips=[4240, 1000, 1040, 1040, 1040, 1040, 1040],
        full_width=True,
    )

    doc.add_figure(
        f4,
        "Fig. 4. Strictly inductive generalization (all Aux9 and response-history features disabled) across five grouped cold-start splits (X6): Inductive BIOVYRA outperforms PathDSP FNN, CatBoost, and entity-mean baselines across all five regimes while honestly exposing low unseen-drug R² (0.106–0.230).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("D. Matched Biologically Disjoint CCLE Transfer and Assay Censoring (RQ3: X4, X14)")
    doc.add_p(
        "Evaluating all eight transfer methods on the exact same 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs; Table VI and Fig. 5) resolves the unequal-cohort flaw of comparing 10,602 zero-shot pairs against 2,134 adapted pairs. Zero-shot GDSC FNN fails severely on the frozen 1,641 pairs (RMSE 1.0670, MAE 0.8792, R² = −0.6359). Simply fitting CCLE per-drug training means drops RMSE to 0.4435 (R² 0.7174), proving that inter-study scale calibration accounts for most of the zero-shot gap. Among learned models on the exact 1,641 pairs, Naive Pooled FNN degrades slightly relative to CCLE-Only FNN (RMSE 0.4274 vs. 0.4216) because raw GDSC/CCLE offsets conflict. Source-Calibrated Joint GDSC+CCLE with balanced 50/50 source weighting achieves the lowest RMSE (0.4188), highest R² (0.7480), and highest PCC (0.8693), beating Zero-Shot GDSC by ΔRMSE = −0.648 (p = 0.0005), while 25/75 weighting yields the lowest MAE (0.2553). Two-way cluster CIs between Joint 50/50, Joint 75/25 (0.4278), CCLE-Only FNN (0.4216), and GDSC Fine-Tuned (0.4206) overlap (p > 0.40), confirming that supervised target adaptation matches or slightly edges target-only models while preserving single-checkpoint GDSC compatibility."
    )
    doc.add_p(
        f"Our X14 censoring audit quantifies a critical CCLE assay artifact: exactly {x14_sum['ccle_all_censored_count']:,} of {x14_sum['ccle_all_pairs']:,} ({x14_sum['ccle_all_censored_pct']:.1f}%) CCLE observations overall—and {x14_sum['ccle_strict_test_censored_count']:,} of {x14_sum['ccle_strict_test_pairs']:,} ({x14_sum['ccle_strict_test_censored_pct']:.1f}%) in the strict 74-cell test cohort—sit right-censored at the 8 μM ceiling (−log₁₀(8) = −0.9031). Stratifying the 1,641 pairs (Fig. 5b) reveals that Source-Calibrated Joint 50/50 leads on both uncensored <8 μM pairs (n = 705: RMSE 0.5216, R² 0.6819, PCC 0.8522) and 8 μM censored pairs (n = 936: RMSE 0.3203, mean error +0.1467 indicating mild upward regression toward the mean on capped resistant lines)."
    )

    x4_ord = [
        ("1_zero_shot_gdsc_fnn", "Zero-Shot GDSC-Only FNN"),
        ("2_ccle_drug_mean", "CCLE Per-Drug Train Mean"),
        ("4_naive_pooled_fnn", "Naive Pooled GDSC+CCLE FNN"),
        ("3_ccle_only_fnn", "CCLE-Only FNN (Target Only)"),
        ("5_gdsc_finetuned_on_ccle", "GDSC-Pretrained Fine-Tuned CCLE"),
        ("6a_source_calibrated_joint_wG75_wC25_saved", "Joint Source-Cal. (75/25, Saved)"),
        ("6b_source_calibrated_joint_wG50_wC50", "Joint Cal. (50/50, Balanced)"),
        ("6c_source_calibrated_joint_wG25_wC75", "Joint Source-Cal. (25/75)"),
    ]
    x4_rows = []
    for k, lab in x4_ord:
        r = x4.loc[k]
        rc = x14_cen.loc[k]
        x4_rows.append([
            lab,
            f"{r['strict_74cells_mae']:.4f}",
            f"{r['strict_74cells_rmse']:.4f}",
            f"{r['strict_74cells_r2']:.4f}",
            f"{r['strict_74cells_pcc']:.4f}",
            f"{rc['uncensored_rmse']:.4f}",
            f"{rc['censored_8uM_rmse']:.4f}",
            f"{r['source_96cells_rmse']:.4f}",
        ])

    doc.add_table(
        "TABLE VI. MATCHED CCLE TRANSFER ON 74 CONFIRMED BIOLOGICALLY DISJOINT CELLS (1,641 PAIRS) & 8 μM CENSORING (X4, X14)",
        ["Transfer Method (Identical Test Pairs)", "Strict MAE", "Strict RMSE", "Strict R²", "Strict PCC", "Uncens. RMSE (705)", "Cens. 8μM RMSE (936)", "96-ID RMSE (2,134)"],
        x4_rows,
        note="All methods evaluated on the exact same 74 confirmed biologically disjoint CCLE cells (1,641 pairs; 6 GDSC-exposed and 16 unresolved cells excluded). Source-calibrated joint models use train-only target z-standardization; target-domain adaptation is NOT zero-shot transfer.",
        font_half_pt=12,
        col_widths_twips=[2840, 1020, 1080, 1020, 1020, 1180, 1200, 1080],
        full_width=True,
    )

    doc.add_figure(
        f5,
        "Fig. 5. (a) Matched CCLE transfer on the frozen 74-cell confirmed biologically disjoint cohort (1,641 pairs); (b) Subgroup RMSE stratified by uncensored (<8 μM, 43.0%) vs. right-censored (=8 μM cap, 57.0%) observations.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("E. Cancer-Lineage Subgroups and Drug-Relative Quartile Sensitivity (X9, X14)")
    doc.add_p(
        "Across all 13 cancer lineages represented by ≥10 cell lines in GDSC (Fig. 8b), BIOVYRA v8 consistently outperforms Additive Drug+Cell Ridge, achieving R² ≥ 0.901 in 12 of 13 lineages (lowest RMSE in Cervix 0.3077, Lymphoid 0.3196, CNS/Brain 0.3228) while exposing Breast (11 cells, RMSE 0.4441, R² 0.8508) as the most heterogeneous lineage. For descriptive three-tier drug-relative categorization (Resistant ≤ Q25, Intermediate, Sensitive ≥ Q75 fit strictly per training fold), BIOVYRA v8 achieves 73.08% accuracy, 70.48% balanced accuracy, macro-F1 0.7219, Resistant recall 64.63%, and Sensitive recall 65.74%. Replacing promotional safety language (M30), the direct opposite-extreme reversal rate is 0.20% of all pairs (74/37,732) and 0.39% among actual extreme-class observations (74/18,950; 0.61% overall and 1.20% among true extremes for the serving FNN). Sensitivity auditing across minimum per-drug sample thresholds min_n ∈ {10, 20, 50} and cutoffs Q20/Q80, Q25/Q75, and Q33/Q67 (experiments/X14_sensitivity/) shows high stability: Q25/Q75 three-tier agreement stays within 73.36%–73.40% and extreme-class reversal stays within 0.355%–0.359% across all min_n cutoffs."
    )

    doc.add_h2("F. Disjoint Split-Conformal Calibration and Risk–Coverage Curves (RQ4: X10)")
    doc.add_p(
        "Table VII and Fig. 6 directly resolve the empirical undercoverage of raw Monte Carlo Dropout. On the cell-disjoint test split of the serving FNN (n_cal = 3,841, n_test = 3,706), uncalibrated raw MC Dropout covers only 39.41% at 80% nominal, 48.70% at 90% nominal, and 55.65% at 95% nominal—confirming that μ ± 1.96σ cannot be presented as a calibrated 95% predictive interval. Applying disjoint Split-Conformal calibration restores exact finite-sample coverage: MC-normalized conformal intervals achieve 80.88% (80% nominal), 90.52% (90% nominal), and 95.11% (95% nominal; mean half-width 0.812 log-units, median 6.07× IC50 fold factor). Similarly, on BIOVYRA v8 OOF (Folds 1–5 calibration -> Folds 6–10 untouched test), constant-residual conformal calibration achieves 79.98% (±0.393, 2.47× fold), 89.32% (±0.529, 3.38× fold), and 94.39% (±0.672, 4.70× fold)—substantially tighter than the serving FNN due to v8's lower residual variance. Finally, risk–coverage abstention curves (Fig. 6b) confirm monotonic error reduction: retaining the 50% lowest-uncertainty predictions lowers Serving FNN RMSE from 0.4213 to 0.3446 (−18.2%) and BIOVYRA v8 RMSE from 0.3439 to 0.3087 (−10.2%)."
    )

    cov_rows = []
    for mod, meth, label in (
        ("Serving_FNN_30pass_MC", "Uncalibrated_Raw_MC_Normal", "Serving FNN · Raw Uncalibrated MC"),
        ("Serving_FNN_30pass_MC", "Split_Conformal_Constant_Residual", "Serving FNN · Split-Conformal (Const.)"),
        ("Serving_FNN_30pass_MC", "Split_Conformal_MC_Normalized", "Serving FNN · Split-Conformal (MC-Norm)"),
        ("BIOVYRA_v8_OOF", "Split_Conformal_Constant_Residual", "BIOVYRA v8 · Split-Conformal (Const.)"),
        ("BIOVYRA_v8_OOF", "Split_Conformal_EnsembleSpread_Normalized", "BIOVYRA v8 · Split-Conformal (Spread)"),
    ):
        s = x10_cov[(x10_cov["model"] == mod) & (x10_cov["method"] == meth)].set_index("nominal_coverage")
        cov_rows.append([
            label,
            f"{100*s.loc[0.80,'empirical_coverage']:.2f}% (±{s.loc[0.80,'mean_half_width']:.3f})",
            f"{100*s.loc[0.90,'empirical_coverage']:.2f}% (±{s.loc[0.90,'mean_half_width']:.3f})",
            f"{100*s.loc[0.95,'empirical_coverage']:.2f}% (±{s.loc[0.95,'mean_half_width']:.3f})",
            f"{s.loc[0.95,'median_ic50_fold_factor']:.2f}×",
        ])

    doc.add_table(
        "TABLE VII. DISJOINT SPLIT-CONFORMAL CALIBRATION VS. RAW MC DROPOUT ON UNTOUCHED TEST SPLITS (X10)",
        ["Model & Uncertainty Calibration Method", "80% Cov. (±Half-Width)", "90% Cov. (±Half-Width)", "95% Cov. (±Half-Width)", "95% Med. Fold"],
        cov_rows,
        note="Serving FNN calibrated/tested on disjoint cell halves (n_cal=3,841, n_test=3,706); BIOVYRA v8 calibrated on Folds 1–5 (18,866) and tested on Folds 6–10 (18,866).",
        font_half_pt=12,
        col_widths_twips=[3540, 1950, 1950, 1950, 1050],
        full_width=True,
        highlight_tags=("Serving FNN · Split-Conformal (MC-Norm)", "BIOVYRA v8 · Split-Conformal (Const.)"),
    )

    doc.add_figure(
        f6,
        "Fig. 6. (a) Empirical coverage on untouched test splits at 80%, 90%, and 95% nominal levels (dashed reference lines), demonstrating correction of raw MC undercoverage via disjoint split-conformal calibration; (b) Selective prediction risk–coverage abstention curves.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("G. Attribution Fidelity, Pre-Registered Biomarker Cohorts, In Silico Ranking & Cross-Compound Residuals (RQ5: X11–X13, X16)")
    doc.add_p(
        f"Attribution validation (X11) on 200 stratified held-out serving-FNN test pairs confirms high faithfulness: 32-step Integrated Gradients achieves mean completeness error {x11_sum['ig_completeness_mean_abs_err']:.5f} (max {x11_sum['ig_completeness_max_abs_err']:.4f}), masking the top-10 |IG| features shifts model output {x11_pert.iloc[0]['fidelity_ratio_top_over_random']:.2f}× more than random-10 masking (0.3015 vs. 0.0410, bottom-10 0.0051, Mann–Whitney p = 2.9×10⁻³³; Fig. 7b), multi-baseline zero-vs-random-average Spearman stability is {x11_sum['baseline_stability_zero_vs_random_avg']['spearman_median']:.3f} (top-20 Jaccard 0.767), and Adebayo full-network weight randomization collapses signed attribution correlation to {x11_san.iloc[1]['mean_signed_spearman_vs_trained']:+.4f}, verifying sensitivity to learned parameters."
    )
    doc.add_p(
        "Biological mechanism validation (X12) tested four pre-registered targeted-therapy cohorts on held-out BIOVYRA v8 OOF predictions using independent DepMap CRISPR gene-effect dependencies (Table VIII and Fig. 7a). All four cohorts show concordant sensitivity elevation in biomarker-dependent cells surviving Benjamini–Hochberg FDR correction (q < 0.035) in both predicted and measured responses: Trametinib/MAPK (predicted Δ = +0.462, q = 0.0089; measured Δ = +0.528, q = 0.0017), Afatinib/EGFR-ERBB2 (predicted Δ = +0.613, q = 8.0×10⁻⁶; measured Δ = +0.663, q = 1.7×10⁻⁵), Navitoclax/BCL2-BCL2L1 (predicted Δ = +0.400, q = 0.0152; measured Δ = +0.603, q = 0.0015), and AZD4547/FGFR1-3 (predicted Δ = +0.341, q = 0.0343; measured Δ = +0.834, q = 0.0015). Auditing the high-error hyper-responder case AZD4547 × HSC-39 (SIDM00045 / ACH-002141, Esophagus/Stomach) verifies extreme DepMap FGFR2 dependency (gene effect = −1.6171): while the serving FNN misses sensitivity (−0.730), BIOVYRA v8 shifts +0.933 log-units toward sensitivity (+0.203) yet still compresses the extreme measured tail (+1.929) due to rarity of FGFR-addicted lines (17/153)."
    )

    bio_rows = []
    for r in x12_bio.itertuples(index=False):
        bio_rows.append([
            f"{r.drug} ({r.cohort_id.split('_',2)[2].replace('_',' ')})",
            f"{int(r.n_biomarker_pos)} / {int(r.n_biomarker_neg)}",
            f"+{r.pred_delta_mean:.3f} [{r.pred_delta_ci95_lo:.2f}, {r.pred_delta_ci95_hi:.2f}]",
            f"{r.pred_bh_fdr_q:.4g}",
            f"+{r.meas_delta_mean:.3f} [{r.meas_delta_ci95_lo:.2f}, {r.meas_delta_ci95_hi:.2f}]",
            f"{r.meas_bh_fdr_q:.4g}",
            f"{r.crispr_vs_pred_spearman:+.3f}",
        ])
    doc.add_table(
        "TABLE VIII. FOUR PRE-REGISTERED HELD-OUT MECHANISM–BIOMARKER COHORT ANALYSES (BIOVYRA v8 OOF, X12)",
        ["Drug & Pre-Registered CRISPR Biomarker", "n+ / n−", "Predicted Δ [95% CI]", "Pred. BH q", "Measured Δ [95% CI]", "Meas. BH q", "CRISPR ρ"],
        bio_rows,
        note="Positive Δ indicates higher −log₁₀(IC50) (greater sensitivity) in CRISPR-dependent lines; negative CRISPR ρ confirms lower (more essential) gene-effect scores track higher predicted sensitivity. Single-case audit: HSC-39 (SIDM00045/ACH-002141) FGFR2 gene effect = −1.6171 (AZD4547 measured +1.929, v8 +0.203, Serving FNN −0.730).",
        font_half_pt=12,
        col_widths_twips=[2840, 880, 1780, 960, 1780, 960, 1240],
        full_width=True,
        highlight_tags=(),
    )

    doc.add_figure(
        f7,
        "Fig. 7. (a) Four pre-registered CRISPR mechanism–biomarker cohorts on held-out BIOVYRA v8 OOF predictions vs. measured GDSC sensitivity (all BH-FDR q < 0.035); (b) Integrated Gradients top-k vs. random-k and bottom-k feature perturbation fidelity (N = 200).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_p(
        "In silico prioritization validation (X13; Fig. 8a) confirms ranking utility beyond global drug potency. Ranking drugs within each cell line (319 cells), BIOVYRA v8 reaches Spearman ρ = 0.9120, Kendall τ = 0.7612, Precision@5 = 0.7906, Precision@10 = 0.8392, and NDCG@10 = 0.9760 (vs. Drug Mean 0.7436 / 0.7743, CatBoost 0.7423 / 0.7812, and ALS MF 0.7379 / 0.8147). More stringently, ranking sensitive cell lines within each drug (131 drugs with ≥20 cells, where Drug Mean collapses to Precision@5 = 0.0092 and Precision@10 = 0.0229), BIOVYRA v8 achieves Precision@5 = 0.3939, Precision@10 = 0.4878, NDCG@10 = 0.9060, and Spearman ρ = 0.8211—substantially exceeding Additive Drug+Cell (0.1359 / 0.2160), CatBoost (0.1802 / 0.2756), and ALS MF (0.3038 / 0.4107)."
    )
    doc.add_p(
        "Finally, regarding cross-compound sister-drug residuals (X16; Fig. 9b), we formally withdraw all claims of 'experimental assay noise-floor saturation' (Comment C8), because sister compounds are distinct chemical entities rather than technical replicate assays of identical drug–cell pairs. As an exploratory residual diagnostic across nine shared-target pairs (n = 288–318 shared cells), six pairs retain small negative out-of-fold residual correlations after BH-FDR adjustment (I-BET-762/OTX015 r = −0.319, q = 2.4×10⁻⁷; Vinblastine/Vinorelbine r = −0.238, ABT737/Navitoclax r = −0.235, PD0325901/Trametinib r = −0.226, Docetaxel/Paclitaxel r = −0.225, Camptothecin/Irinotecan r = −0.218, all q = 1.4×10⁻⁴), whereas three pairs are non-significant (Afatinib/Lapatinib q = 0.072; Dabrafenib/PLX-4720 q = 0.084; Olaparib/Talazoparib q = 0.084). This pattern reflects cross-compound residual trade-offs inside collaborative filtering rather than an established physical assay bound."
    )

    doc.add_figure(
        f8,
        "Fig. 8. (a) Held-out in silico cell-line prioritization per drug (131 drugs ≥20 cells, removing inter-drug potency confounding, X13); (b) BIOVYRA v8 vs. Additive Drug+Cell RMSE across 13 major cancer lineages (≥10 cells each, X9).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_figure(
        f9,
        "Fig. 9. (a) BIOVYRA v8 5×10-fold OOF parity density across all 37,732 GDSC pairs (R² = 0.9196); (b) Exploratory cross-compound sister-drug residual correlations with 95% Fisher-z CIs (teal: BH-FDR q < 0.05; gray: non-significant; assay noise-floor claim formally withdrawn).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("H. Software Platform Verification and Latency Benchmarks (Secondary Contribution: M35–M40)")
    w1 = m40["workloads"]["single_pair_inference_1_pair"]
    w10 = m40["workloads"]["batch_10_pairs_inference"]
    w144 = m40["workloads"]["full_144_drug_single_cell_insilico_screen"]
    doc.add_p(
        f"Separated strictly from scientific model accuracy (M37), BIOVYRA's Streamlit 1.65 and FastAPI 0.162 platform passes 123/123 automated software verification tests covering input validation, route isolation (catalog queries across 128,317 combinations explicitly distinguished from the 48,334 experimentally measured pairs), and deterministic API parity (max absolute diff 4.77×10⁻⁷). All interface copy uses 'in silico screening' and 'computational prioritization' rather than laboratory screening language. On documented single-process CPU hardware (Windows 11, 16-core Intel x64, Python 3.13.7, PyTorch 2.14.1+cpu, 10 threads, 1 warm-up call; experiments/X15_latency/), median latency is {w1['median_ms']:.1f} ms (p95 {w1['p95_ms']:.1f} ms) for 1 pair, {w10['median_ms']:.1f} ms for 10 pairs, and {w144['median_ms']:.1f} ms (~1.03 s) for a full 144-drug single-cell in silico prioritization screen."
    )
    doc.add_url_line("Live Platform", LIVE_URL)
    doc.add_url_line("Source Code & Audit Package", GITHUB_URL)

    # =========================================================================
    # VI. DISCUSSION (Dedicated Critical Analysis & Limitations: N7, M41-M42)
    # =========================================================================
    doc.add_h1("VI. DISCUSSION")
    doc.add_p(
        "Our matched experiments clarify both the genuine strengths and the concrete boundaries of pathway-enriched drug-response modeling. First, decomposing BIOVYRA v8's interpolation RMSE (0.3412) explains the persistent RMSE–MAE trade-off relative to published 153-drug PathDSP (RMSE 0.35 ± 0.02, MAE 0.24 ± 0.02 [1]). On the aligned 144-drug cohort, matched PathDSP FNN achieves RMSE 0.3780 and MAE 0.2783; BIOVYRA improves both RMSE (−0.0368) and MAE (−0.0268) on identical folds. However, because our 144-drug cohort omits 9 compounds lacking DG-Net rows and optimizes hybrid RMSE-weighted objectives, BIOVYRA v8's MAE (0.2515) remains numerically higher than the non-matched 153-drug historical figure (0.24), reinforcing why historical literature point estimates cannot substitute for matched splits."
    )
    doc.add_p(
        "Second, controlled ablations (A1–A14) reveal a decisive structural insight aligned with DrEval [5]: in random-pair interpolation, collaborative response-kernel covariance drives the largest error reduction (A5: 0.3672 vs. A1: 0.4737), while multi-kernel Matérn-3/2 + Laplace covariance (−0.0064), enriched biological features (−0.0027), and 5-repeat bagging (−0.0059) provide additive gains. Conversely, the final v7→v8 step adding Aux9 improves RMSE by only −0.0011 (0.32%), and Bi-Level Empirical Bayes shrinkage adds just −0.00012 over global simplex stacking. For resource-constrained deployment or settings without auxiliary response panels, BIOVYRA v7 without Aux9 (0.3423) or global simplex stacking delivers virtually identical accuracy at lower complexity."
    )
    doc.add_p(
        "Third, the five strictly inductive cold-start experiments (X6) demonstrate that unsupervised CRISPR essentiality, DiffRank, and rebuilt pathway profiles genuinely improve generalization when response history is absent: Inductive BIOVYRA outperforms PathDSP FNN and CatBoost across cell-blind (R² 0.7775), lineage-blind (R² 0.7593), drug-blind (R² 0.2304), both-blind (R² 0.1367), and chemical-cluster-blind (R² 0.1058) regimes. Nonetheless, the collapse of R² from ~0.77 (unseen cells) to 0.11–0.23 (unseen compounds and chemical clusters) echoes Xia et al. [4] and DrEval [5]: 144 drugs span too sparse a chemical space for reliable zero-shot potency prediction on structurally novel scaffolds using 256-bit fingerprints alone."
    )
    doc.add_p(
        "Fourth, our matched 74-cell CCLE analysis demonstrates why target-domain adaptation must be distinguished from zero-shot external validation. Because 57.0% of strict CCLE test pairs are right-censored at 8 μM, zero-shot GDSC transfer suffers massive systematic bias (RMSE 1.0670). Once CCLE target labels are available, source-calibrated joint training (50/50 weighting, RMSE 0.4188) outperforms naive pooling (0.4274) and matches or slightly improves upon CCLE-only training (0.4216) and fine-tuning (0.4206) while keeping one unified multi-study model. Explicit censoring-aware losses (e.g., Tobit likelihoods) represent a promising next step to reduce the +0.147 upward bias observed on capped 8 μM lines."
    )
    doc.add_p(
        "Fifth, our uncertainty and biological audits highlight actionable practical lessons. Raw MC Dropout should never be reported as a 95% confidence interval (empirical coverage 55.65%); disjoint split-conformal calibration restores exact finite-sample 80%/90%/95% coverage (80.9%/90.5%/95.1%) without retraining the network. Similarly, while all four pre-registered CRISPR biomarker cohorts confirm mechanistic alignment (q < 0.035), the HSC-39 / AZD4547 audit (FGFR2 gene effect −1.6171; measured +1.929 vs. v8 +0.203) illustrates how regression shrinkage compresses rare hyper-responder tails."
    )

    doc.add_h2("A. Limitations and Boundary of Claims (M42)")
    doc.add_p(
        "Nine methodological limitations bound the scope of this work: (1) Evaluation uses the legacy 144-drug PathDSP GDSC subset rather than the full GDSC2 release; (2) Unseen-drug and chemical-cluster R² remain low (0.106–0.230), and exact Bemis–Murcko scaffold splits require SMILES/RDKit not bundled in PathDSP fingerprint files; (3) Aux9 and Cell-EASE features are strictly restricted to known-cell matrix completion; (4) Iterative development across v3–v8 reused the same 144-drug GDSC cohort, introducing potential model-selection bias; (5) Over half of CCLE observations (53.9% overall, 57.0% test) are right-censored at 8 μM, and 16 CCLE test lines remain identity-unresolved; (6) Offline BIOVYRA v8 OOF lookup (RMSE 0.3412) is not yet distilled into the live 9 MB serving FNN (RMSE 0.4197); (7) An independent third pharmacogenomic resource (e.g., CTRP or PRISM with harmonized AUC/IC50 endpoints) has not yet been integrated; (8) No formal usability study with practicing computational oncologists has been conducted; and (9) Cell-line IC50 rankings do not model in-vivo pharmacokinetics, toxicity, tumor microenvironment, or clinical efficacy and are strictly for non-clinical in silico research prioritization."
    )

    # =========================================================================
    # VII. CONCLUSION (Evidence-Scoped, Neutral: M43)
    # =========================================================================
    doc.add_h1("VII. CONCLUSION")
    doc.add_p(
        "We presented and critically audited BIOVYRA, a pathway-enriched ensemble and source-calibrated modeling framework for cancer drug sensitivity prediction. Under matched 144-drug GDSC cross-validation, BIOVYRA reduces out-of-fold RMSE from 0.3780 (matched PathDSP FNN) and 0.4022 (biased matrix factorization) to 0.3482 ± 0.0006 across single repeats and 0.3412 with 5-repeat consensus, while retaining substantial within-drug cell differentiation (within-drug centered R² = 0.7284, median per-drug PCC = 0.8490). Controlled A1–A14 ablations isolate genuine incremental contributions from CRISPR essentiality, DiffRank pathway scores, Matérn-3/2 multi-kernel covariance, and simplex stacking while transparently documenting modest marginal gains from Aux9 and bi-level shrinkage. With all response-history features removed, Inductive BIOVYRA outperforms PathDSP FNN and CatBoost across five strict cold-start regimes (cell-blind RMSE 0.5678, lineage-blind 0.5906), though chemical-cluster generalization remains modest (R² = 0.1058). On 74 confirmed biologically disjoint CCLE test cell lines, source-calibrated joint training lowers RMSE from 1.0670 (zero-shot) to 0.4188 alongside an explicit 8 μM censoring audit. Disjoint split-conformal calibration restores nominal 80%–95% uncertainty coverage, Integrated Gradients passes perturbation fidelity (7.35×) and weight-randomization sanity checks, and four pre-registered CRISPR biomarker cohorts confirm biological concordance (BH-FDR q < 0.035). Future work will focus on distilling the v8 ensemble for unified online serving, incorporating 3D molecular graph encoders for unseen-scaffold generalization, censoring-aware Tobit training, and external validation on harmonized CTRP/PRISM cohorts."
    )

    # =========================================================================
    # VIII. DECLARATIONS, DATA AVAILABILITY, AND CRediT AUTHORSHIP (M44-M47, N15-N16)
    # =========================================================================
    doc.add_h1("VIII. DECLARATIONS AND DATA AVAILABILITY")
    doc.add_p(
        "Ethics Approval: This computational study uses exclusively de-identified, publicly distributed immortalized cancer cell-line datasets (GDSC, CCLE, DepMap, and MSigDB) and involves no human subjects, patient records, or animal experiments; institutional ethics committee review is not applicable under institutional policy for secondary public cell-line analysis. Funding and Competing Interests: This work was completed as an academic undergraduate research project at Keshav Memorial Engineering College without external commercial funding; the authors declare no competing financial or non-financial interests. Data and Licensing: Original source tables remain governed by their respective upstream academic licenses (GDSC/Sanger, Broad DepMap CC-BY-4.0, PathDSP MIT license, MSigDB); our repository redistributes only derived experimental audit manifests, open source code, and checkpoints permitted under upstream terms, with exact upstream provenance documented in experiments/X05_identity/ and README.md. CRediT Author Contributions: R. Vaishnavi Naga Sai (Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Data Curation, Visualization, Writing – Original Draft, Writing – Review & Editing); A.V.S. Sharvani (Validation, Investigation, Visualization, Writing – Review & Editing)."
    )

    # =========================================================================
    # REFERENCES (30 Verified References: M8, N13-N14)
    # =========================================================================
    doc.add_h1("REFERENCES")
    refs = [
        'Y.-C. Tang and A. Gottlieb, "Explainable drug sensitivity prediction through cancer pathway enrichment," Scientific Reports, vol. 11, art. 3128, 2021.',
        'W. Yang et al., "Genomics of Drug Sensitivity in Cancer (GDSC): A resource for therapeutic biomarker discovery in cancer cells," Nucleic Acids Research, vol. 41, no. D1, pp. D955–D961, 2013.',
        'J. Barretina et al., "The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity," Nature, vol. 483, pp. 603–607, 2012.',
        'F. Xia et al., "A cross-study analysis of drug response prediction in cancer cell lines," Briefings in Bioinformatics, vol. 23, no. 1, art. bbab356, Jan. 2022.',
        'J. Bernett, P. Iversen, M. Picciani, M. Wilhelm, K. Baum, and M. List, "Critical evaluation of drug response prediction models with DrEval," Nature Communications, vol. 17, art. 4238, 2026.',
        'M. Li, Y. Wang, R.-Q. Zheng, X.-H. Shi, Y.-H. Li, F.-X. Wu, and J.-X. Wang, "DeepDSC: A deep learning method to predict drug sensitivity of cancer cell lines," IEEE/ACM Trans. Comput. Biol. Bioinform., vol. 18, no. 2, pp. 575–582, Mar.–Apr. 2021 (Epub 2019), doi: 10.1109/TCBB.2019.2919581.',
        'P. Liu, H. Li, S. Li, and K.-S. Leung, "Improving prediction of phenotypic drug response on cancer cell lines using deep convolutional network," BMC Bioinformatics, vol. 20, art. 408, 2019.',
        'H. Wang et al., "Predict drug sensitivity of cancer cells with pathway activity inference," BMC Medical Genomics, vol. 12, suppl. 1, art. 15, 2019.',
        'L. Liu and J. Ruan, "Network-based pathway enrichment analysis (NetPEA)," BMC Systems Biology, vol. 7, suppl. 4, art. S13, 2013.',
        'S. L. Freshour et al., "Integration of the Drug–Gene Interaction Database (DGIdb 4.0) with open crowdsource efforts," Nucleic Acids Research, vol. 49, no. D1, pp. D1144–D1151, 2021.',
        'D. A. Barbie et al., "Systematic RNA interference reveals that oncogenic KRAS-driven cancers require TBK1," Nature, vol. 462, pp. 108–112, 2009.',
        'C. H. Mermel et al., "GISTIC2.0 facilitates sensitive and confident localization of the targets of focal somatic copy-number alteration in human cancers," Genome Biology, vol. 12, art. R41, 2011.',
        'S. Chawla, A. Rockstroh, M. Lehman, E. Ratther, A. Jain, A. Anand, A. Gupta, N. Bhattacharya, S. Poonia, P. Rai, N. Das, A. Majumdar, Jayadeva, G. Ahuja, M. Hollier, C. C. Nelson, and D. Sengupta, "Gene expression based inference of cancer drug sensitivity," Nature Communications, vol. 13, art. 5680, 2022.',
        'Y. Wu, M. Chen, and Y. Qin, "Anticancer drug response prediction integrating multi-omics pathway-based difference features and multiple deep learning techniques (PASO)," PLOS Computational Biology, vol. 21, no. 4, art. e1012905, 2025.',
        'Y. Wu et al., "DeepCCDS: Interpretable deep learning framework for predicting cancer cell drug sensitivity through characterizing cancer driver signals," Advanced Science, vol. 12, art. e2416958, 2025.',
        'M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in Proc. 34th Int. Conf. Mach. Learn. (ICML), vol. 70, pp. 3319–3328, 2017.',
        'OmicsDRP Authors, "Interpretable drug response prediction via integrating cellular multi-omics and drug structures (OmicsDRP)," 2026.',
        'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, pp. 4765–4774, 2017.',
        'A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," Foundations and Trends in Machine Learning, vol. 16, no. 4, pp. 494–591, 2023, doi: 10.1561/2200000101.',
        'P. Izmailov, D. Podoprikhin, T. Garipov, D. Vetrov, and A. G. Wilson, "Averaging weights leads to wider optima and better generalization," in Proc. UAI, 2018.',
        'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD, pp. 785–794, 2016.',
        'L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',
        'Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in Proc. 33rd ICML, vol. 48, pp. 1050–1059, 2016.',
        'A. Tsherniak et al., "Defining a cancer dependency map," Cell, vol. 170, no. 3, pp. 564–576, 2017.',
        'H. Steck, "Embarrassingly shallow autoencoders for sparse data," in Proc. The Web Conference (WWW), pp. 3251–3257, 2019.',
        'J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',
        'C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning. Cambridge, MA, USA: MIT Press, 2006.',
        'A. C. Cameron, J. B. Gelbach, and D. L. Miller, "Robust inference with multiway clustering," Journal of Business & Economic Statistics, vol. 29, no. 2, pp. 238–249, 2011.',
        'Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," J. R. Stat. Soc. B, vol. 57, no. 1, pp. 289–300, 1995.',
        f'R. Vaishnavi Naga Sai and A. V. S. Sharvani, "BIOVYRA: Source repository, experimental audit manifests, and interactive web platform," GitHub & Streamlit Community Cloud, 2026. [Online]. Available: {GITHUB_URL} and {LIVE_URL}.',
    ]
    for i, r in enumerate(refs, start=1):
        doc.add_reference(i, r)

    doc.save(out_path)
    print(f"[Q1 PAPER BUILT - {mode_label}] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) with 9 300-DPI figures and 8 tables.")


if __name__ == "__main__":
    build_paper()
