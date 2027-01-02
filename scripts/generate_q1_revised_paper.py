"""Generate Final Q1-Submission-Ready BIOVYRA Manuscripts (2-Column IEEE & 1-Column Journal) + 9 Visually Verified 300-DPI Figures.

100% grounded in executed, version-locked experiments E1-E8 & Section C reanalysis:
  - experiments/E01_leakage/          (End-to-end leakage audit: 13/13 checks, 0.00e+00 final pred drift)
  - experiments/E02_repeated_baselines/ (Fair 5x10-fold repeated CV across 12 comparators + Holm CIs)
  - experiments/E03_sparsity/         (Random & block matrix thinning 100%->25%, Aux9 ON vs OFF)
  - experiments/E04_controlled_ablation/ (Leave-one-block-out, single-kernel, & Std vs Diff Attention)
  - experiments/E05_coldstart_repeated/  (Repeated cold-start, full 3x3 both-blind grid, cluster sensitivity)
  - experiments/E06_conformal_clean/  (Clean cell-disjoint Train/Cal/Test conformal + random-retention control)
  - experiments/E07_ccle_tobit/       (Left-censored Gaussian Tobit vs MSE on 74 disjoint CCLE cells)
  - experiments/E08_biomarker_ranking/ (No-CRISPR refit, lineage-adjusted, negative controls, tie-aware ranking)
  - experiments/X05_identity/, X11_explain/, X15_latency/

Produces:
  - docs/Biovyra_IEEE_Research_Paper.docx           (Two-Column IEEE Format)
  - docs/Biovyra_Single_Column_Research_Paper.docx  (One-Column Journal Format)
  - docs/paper_figures_q1/fig1..fig9.png            (300 DPI, zero internal codes)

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
FIG_DIR = ROOT / "docs" / "paper_figures_q1"
OUT_DOCX_IEEE = ROOT / "docs" / "Biovyra_IEEE_Research_Paper.docx"
OUT_DOCX_SINGLE = ROOT / "docs" / "Biovyra_Single_Column_Research_Paper.docx"

GITHUB_URL = "https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction"
LIVE_URL = "https://biovyra.streamlit.app"


def _set_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.9,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
    })


def _card(ax, x, y, w, h, title, body_lines, *, fc, ec, header_fc, title_fs=8.5, body_fs=7.9, header_h=0.036):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.014", facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 0.002, y + h - header_h), w - 0.004, header_h, boxstyle="round,pad=0.002,rounding_size=0.010", facecolor=header_fc, edgecolor="none", zorder=3))
    ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", color="#ffffff", fontsize=title_fs, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + (h - header_h) / 2, "\n".join(body_lines), ha="center", va="center", color="#0f172a", fontsize=body_fs, linespacing=1.35, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.5,head_width=3.8", color=color, linewidth=lw, mutation_scale=1.0, zorder=5))


# =============================================================================
# 9 PUBLICATION-GRADE 300-DPI FIGURES (ZERO INTERNAL CODES, ZERO OVERLAPS)
# =============================================================================

def make_fig1_architecture() -> Path:
    """Fig. 1: Simplified BIOVYRA Three-Protocol Architecture (strict tier & history separation)."""
    _set_rc()
    fig, ax = plt.subplots(figsize=(13.2, 7.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.968, "BIOVYRA Computational Modeling Architecture", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#0f172a")
    ax.text(0.50, 0.935, "Explicit Separation of Pair-Interpolation Ensemble (Tier 1), Inductive Cold-Start Model, and Online Serving Network (Tier 2)", ha="center", va="center", fontsize=9.8, style="italic", color="#475569")

    # Top row: Shared Inputs & Leakage Guard
    _card(ax, 0.020, 0.745, 0.455, 0.155,
          "Multi-Modal Inputs & Fold-Local Biological Enrichment",
          [
              "PathDSP Base-5 (1,031): CHEM (256), DG-Net (196), EXP (187), MUT/CNV (392)",
              "Unsupervised Enrichment: DepMap CRISPR (400 Drivers + 4d Target Tensor),",
              "DiffRank (196 Pathways), Rebuilt RNA-seq (196), Oncotree Lineage One-Hot",
              "All Scaling, CRISPR Variance Selection, & PCA Fit Inside Training Folds",
          ],
          fc="#f0f9ff", ec="#0284c7", header_fc="#0369a1", title_fs=8.8, body_fs=7.3, header_h=0.038)

    _card(ax, 0.525, 0.745, 0.455, 0.155,
          "Protocol Hygiene & Information-Access Boundary",
          [
              "DepMap Reconciliation: 797 Source IDs → 762 Unique Biological Lines",
              "End-to-End Label-Corruption Audit: 0.00e+00 Prediction Drift (13/13)",
              "Response History & Disjoint 9-Drug Panel (Aux9): Interpolation ONLY",
              "Cold-Start & Cross-Study Regimes: Zero History / Zero Target Leakage",
          ],
          fc="#fffbeb", ec="#d97706", header_fc="#b45309", title_fs=8.8, body_fs=7.3, header_h=0.038)
    _arrow(ax, 0.475, 0.822, 0.525, 0.822)

    # Middle row: 3 cleanly separated model tiers side-by-side!
    _card(ax, 0.020, 0.255, 0.340, 0.435,
          "Tier 1: Offline Interpolation Ensemble",
          [
              "Scope: Known-Entity Matrix Completion",
              "(5×10-Fold GDSC OOF; RMSE 0.3412)",
              "",
              "• Additive Residualization (Eq. 1)",
              "• Cell-EASE Response Fill (Eq. 2)",
              "• ARD Multi-Kernel Covariance (Eq. 3):",
              "  Matérn-3/2 + Laplace + RBF + Linear + Bio",
              "• Neural & Tree Streams (DAE, Bi-Axial,",
              "  PASO-DeepCCDS, FNN, XGB, CatBoost)",
              "• Nested Inner-OOF L₂-Shrinkage Stack",
              "  (Eq. 4; Global Simplex + Drug/Cell)",
          ],
          fc="#f0fdfa", ec="#0f766e", header_fc="#0f766e", title_fs=8.8, body_fs=7.9, header_h=0.042)

    _card(ax, 0.380, 0.255, 0.295, 0.435,
          "Inductive Cold-Start Model",
          [
              "Scope: Unseen Cells, Lineages,",
              "Drugs, Both-Blind, & Clusters",
              "",
              "• Zero Cell-EASE / Zero Aux9",
              "• Zero Response History Access",
              "• Fold-Local PCA (48d Bio) +",
              "  4d Target-CRISPR Tensor",
              "• Enriched Ensemble:",
              "  CatBoost + XGBoost + BioMLP",
              "  + Regularized Ridge",
              "• Cell-Blind RMSE: 0.5767 ± 0.0014",
          ],
          fc="#eff6ff", ec="#2563eb", header_fc="#1d4ed8", title_fs=8.8, body_fs=7.9, header_h=0.042)

    _card(ax, 0.695, 0.255, 0.285, 0.435,
          "Tier 2: Online Serving & CCLE",
          [
              "Scope: Real-Time Inference &",
              "GDSC→CCLE Adaptation",
              "",
              "• Deterministic 9 MB PyTorch FNN",
              "  (1031→1000→800→500→100→1)",
              "• Source-Calibrated Joint Loss &",
              "  Left-Censored Tobit NLL (Eq. 5)",
              "• Cell-Disjoint Split-Conformal",
              "  Intervals (Eq. 6; 80/90/95%)",
              "• Exact 5-Group SHAP & IG",
              "  (7.35× Perturbation Fidelity)",
          ],
          fc="#fff7ed", ec="#c2410c", header_fc="#c2410c", title_fs=8.8, body_fs=7.9, header_h=0.042)

    _arrow(ax, 0.190, 0.745, 0.190, 0.690)
    _arrow(ax, 0.525, 0.745, 0.527, 0.690)
    _arrow(ax, 0.835, 0.745, 0.837, 0.690)

    # Bottom row: Evaluation & Software Accessibility (secondary)
    _card(ax, 0.020, 0.035, 0.575, 0.170,
          "Statistical & Mechanistic Audit Outputs",
          [
              "• Matched 5×10-Fold Baselines (12 Models) + Two-Way Drug × Cell Cluster CIs (B = 2,000, Holm)",
              "• Sparsity Stress Tests (73.9% → 18.5% Density) + Leave-One-Block-Out & Single-Kernel Ablations",
              "• Retrospective Biomarker Controls (Full vs. No-CRISPR Refit, Lineage OLS, Negative Controls)",
              "• Tie-Aware In Silico Prioritization (Non-Negative NDCG@10, P@10, Expected Tie-Break Spearman)",
          ],
          fc="#f8fafc", ec="#475569", header_fc="#334155", title_fs=8.8, body_fs=7.9, header_h=0.038)

    _card(ax, 0.615, 0.035, 0.365, 0.170,
          "Research Web Studio & API (Secondary)",
          [
              "• Streamlit Studio + FastAPI /v1/predict",
              "• Median CPU Latency: 232 ms / pair,",
              "  1.03 s / 144-drug single-cell screen",
              "• 123 Functional Software Tests (Non-Clinical)",
          ],
          fc="#eef2ff", ec="#4338ca", header_fc="#3730a3", title_fs=8.8, body_fs=7.9, header_h=0.038)

    _arrow(ax, 0.190, 0.255, 0.220, 0.205)
    _arrow(ax, 0.527, 0.255, 0.430, 0.205)
    _arrow(ax, 0.837, 0.255, 0.800, 0.205)

    p = FIG_DIR / "fig1_architecture.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig2_dataset_and_splits() -> Path:
    """Fig. 2: Dataset Inclusion/Exclusion Flow & Validation Split Protocol Diagram."""
    _set_rc()
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.962, "Dataset Provenance, Biological Identity Reconciliation, and Validation Split Protocols", ha="center", va="center", fontsize=13.2, fontweight="bold", color="#0f172a")

    # Left half: Dataset flow (x: 0.015 -> 0.485)
    ax.text(0.250, 0.905, "(a) Cohort Filtering & DepMap Identity Crosswalk", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f766e")

    _card(ax, 0.018, 0.705, 0.215, 0.165,
          "Raw GDSC Archive",
          ["153 Drugs × 319 SIDM Lines", "Target: y = −log₁₀(IC50 in μM)", "− 9 Drugs lacking DG-Net", "  (Aux9: Interp. ONLY)"],
          fc="#f0f9ff", ec="#0284c7", header_fc="#0369a1", title_fs=8.4, body_fs=7.6, header_h=0.038)

    _card(ax, 0.262, 0.705, 0.215, 0.165,
          "Raw CCLE Archive",
          ["24 Drugs × 478 ACH Lines", "8 μM Ceiling → y ≤ −0.9031", "− 1 Drug (L-685458) no DG-Net", "5,712/10,602 (53.9%) Capped"],
          fc="#fff7ed", ec="#ea580c", header_fc="#c2410c", title_fs=8.4, body_fs=7.6, header_h=0.038)

    _card(ax, 0.018, 0.468, 0.459, 0.180,
          "Canonical Biological Reconciliation (DepMap Model.csv)",
          [
              "797 Source IDs (319 SIDM + 478 ACH) → 762 Unique Lines (35 Overlaps)",
              "144 Complete GDSC Drugs (37,732 Pairs) · 23 CCLE Drugs (10,602 Pairs)",
              "6 Shared Drugs Across Cohorts · 196 PID Pathways (187 ssGSEA EXP,",
              "9 Degenerate Omitted) + 196 Rebuilt RNA-seq & DiffRank Pathways",
          ],
          fc="#ecfdf5", ec="#059669", header_fc="#047857", title_fs=8.3, body_fs=6.8, header_h=0.038)

    _card(ax, 0.018, 0.250, 0.215, 0.160,
          "Primary GDSC Benchmark",
          ["144 Drugs × 319 Cells", "37,732 Observed Pairs", "(73.9% Matrix Density)", "Used for 5×10 & Cold-Start"],
          fc="#f0fdfa", ec="#0f766e", header_fc="#0f766e", title_fs=8.3, body_fs=7.6, header_h=0.038)

    _card(ax, 0.262, 0.250, 0.215, 0.160,
          "Frozen CCLE Test Cohort",
          ["96 Source-ID Test Lines", "− 6 GDSC-Exposed (137)", "− 16 Unresolved (356)", "= 74 Disjoint Cells (1,641)"],
          fc="#fefce8", ec="#ca8a04", header_fc="#a16207", title_fs=8.3, body_fs=7.6, header_h=0.038)

    _card(ax, 0.262, 0.045, 0.215, 0.145,
          "CCLE Censoring Split",
          ["705 Uncensored (43.0%, <8 μM)", "936 Left-Censored (57.0%,", "y ≤ −0.9031 at 8 μM cap)", "Evaluated Separately (Tobit)"],
          fc="#fef2f2", ec="#dc2626", header_fc="#b91c1c", title_fs=8.3, body_fs=7.6, header_h=0.038)

    _card(ax, 0.018, 0.045, 0.215, 0.145,
          "Conformal Disjoint Split",
          ["191 Train Cells (60%)", "64 Calibration Cells (20%)", "64 Test Cells (20%, 7,813)", "Zero Cell Overlap Across 3"],
          fc="#eef2ff", ec="#4338ca", header_fc="#3730a3", title_fs=8.3, body_fs=7.6, header_h=0.038)

    _arrow(ax, 0.125, 0.705, 0.170, 0.645)
    _arrow(ax, 0.370, 0.705, 0.325, 0.645)
    _arrow(ax, 0.170, 0.470, 0.125, 0.410)
    _arrow(ax, 0.325, 0.470, 0.370, 0.410)
    _arrow(ax, 0.125, 0.250, 0.125, 0.190)
    _arrow(ax, 0.370, 0.250, 0.370, 0.190)

    # Vertical divider
    ax.plot([0.502, 0.502], [0.035, 0.915], color="#cbd5e1", linestyle="--", lw=1.2)

    # Right half: Visual 2x2 Matrix Split Schematics (x: 0.525 -> 0.985)
    ax.text(0.755, 0.905, "(b) Drug × Cell Evaluation Regimes & Information Access", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1d4ed8")

    def _draw_matrix_panel(ox, oy, pw, ph, title, subtitle, mode):
        ax.add_patch(FancyBboxPatch((ox, oy), pw, ph, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor="#ffffff", edgecolor="#94a3b8", lw=1.1, zorder=2))
        ax.text(ox + pw / 2, oy + ph - 0.028, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0f172a", zorder=3)
        ax.text(ox + pw / 2, oy + 0.026, subtitle, ha="center", va="center", fontsize=7.4, style="italic", color="#475569", zorder=3)
        gx0, gy0, gw, gh = ox + 0.035, oy + 0.062, pw - 0.055, ph - 0.115
        nr, nc = 6, 9
        cw, ch = gw / nc, gh / nr
        rng = np.random.default_rng(7)
        for r in range(nr):
            for c in range(nc):
                if mode == "pair":
                    col = "#ef4444" if rng.random() < 0.16 else "#0f766e"
                elif mode == "cell":
                    col = "#ef4444" if c >= 6 else "#2563eb"
                elif mode == "drug":
                    col = "#ef4444" if r >= 4 else "#2563eb"
                else:  # both 3x3
                    if r >= 4 and c >= 6:
                        col = "#ef4444"
                    elif r >= 4 or c >= 6:
                        col = "#e2e8f0"
                    else:
                        col = "#2563eb"
                ax.add_patch(FancyBboxPatch((gx0 + c * cw + 0.001, gy0 + r * ch + 0.001), cw - 0.002, ch - 0.002, boxstyle="square,pad=0", facecolor=col, edgecolor="#ffffff", lw=0.6, zorder=3))
        ax.text(gx0 - 0.016, gy0 + gh / 2, "Drugs", rotation=90, ha="center", va="center", fontsize=7.2, color="#334155", zorder=3)
        ax.text(gx0 + gw / 2, gy0 - 0.013, "Cells", ha="center", va="center", fontsize=7.2, color="#334155", zorder=3)

    _draw_matrix_panel(0.525, 0.505, 0.215, 0.355, "1. Pair Interpolation", "5×10 CV · History Allowed", "pair")
    _draw_matrix_panel(0.760, 0.505, 0.215, 0.355, "2. Cell / Lineage Blind", "3-Rep Group CV · No History", "cell")
    _draw_matrix_panel(0.525, 0.115, 0.215, 0.355, "3. Drug / Cluster Blind", "3-Rep Group CV · No History", "drug")
    _draw_matrix_panel(0.760, 0.115, 0.215, 0.355, "4. Both-Blind (3×3 Grid)", "All 9 Intersections · No History", "both")

    # Legend strip under right panels (explicit non-overlapping spacing)
    leg_items = [
        (0.515, "#0f766e", "Train (Interp.)"),
        (0.628, "#2563eb", "Train (Inductive)"),
        (0.758, "#ef4444", "Held-Out Eval"),
        (0.870, "#e2e8f0", "Excluded Margin"),
    ]
    for lx, col, lbl in leg_items:
        ax.add_patch(FancyBboxPatch((lx, 0.048), 0.014, 0.022, boxstyle="square,pad=0", facecolor=col, edgecolor="#334155", lw=0.6, zorder=3))
        ax.text(lx + 0.019, 0.059, lbl, ha="left", va="center", fontsize=7.2, color="#0f172a", zorder=3)

    p = FIG_DIR / "fig2_dataset_splits.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig3_repeated_baselines() -> Path:
    """Fig. 3: Matched 5x10-Fold GDSC Benchmark (Single-Repeat vs. 5-Repeat Bagging) & Within-Drug R2."""
    _set_rc()
    e2 = pd.read_csv(EXP / "E02_repeated_baselines" / "e2_matched_summary.csv").set_index("model")

    order = [
        ("drug_mean", "Drug Mean"),
        ("additive_drug_cell_ridge", "Additive Drug+Cell"),
        ("krr_inductive_base5", "Ind. KRR (Base-5)"),
        ("catboost_1031", "CatBoost (Base-5)"),
        ("catboost_enriched", "CatBoost (Enriched)"),
        ("krr_inductive_enriched", "Ind. KRR (Enriched)"),
        ("xgboost_1031", "XGBoost (Base-5)"),
        ("pathdsp_fnn_1031", "PathDSP FNN (1,031)"),
        ("biased_als_mf_r20", "Biased ALS MF (r=20)"),
        ("ard_multikernel_no_aux9", "ARD Multi-Kernel (No Aux9)"),
        ("ard_multikernel_with_aux9", "ARD Multi-Kernel (+Aux9)"),
        ("biovyra_v7_5xbag_no_aux9", "BIOVYRA v7 (No Aux9)"),
        ("biovyra_v8_5xbag_with_aux9", "BIOVYRA v8 (+Aux9)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    y_pos = np.arange(len(order))
    bag_rmses = [float(e2.loc[m, "bag5_rmse"]) for m, _ in order]
    sr_rmses = [float(e2.loc[m, "single_rep_rmse_mean"]) if pd.notna(e2.loc[m, "single_rep_rmse_mean"]) else np.nan for m, _ in order]
    colors = ["#94a3b8", "#64748b", "#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8", "#d97706", "#7c3aed", "#2dd4bf", "#14b8a6", "#0d9488", "#0f766e"]

    bars = ax1.barh(y_pos, bag_rmses, color=colors, edgecolor="#1e293b", lw=0.6, height=0.64, label="Matched 5×10-Fold Bagged OOF")
    for idx, sr in enumerate(sr_rmses):
        if np.isfinite(sr):
            ax1.scatter(sr, idx, color="#0f172a", marker="D", s=24, zorder=5, label="Single-Repeat Mean (5 Reps)" if idx == 0 else None)
    ax1.axvline(0.35, color="#dc2626", linestyle="--", lw=1.2, label="Historical PathDSP [1] (0.35±0.02, 153 drugs)")
    ax1.axvspan(0.33, 0.37, color="#fecaca", alpha=0.20)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([l for _, l in order], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.29, 0.76)
    ax1.set_xlabel("Pooled OOF RMSE on −log₁₀(IC50 in μM) (lower is better)")
    ax1.set_title("(a) Matched 5×10-Fold GDSC Benchmark\n(N = 37,732 Pairs, 50 Outer Folds)", fontweight="bold", pad=8)
    for b, v, sr in zip(bars, bag_rmses, sr_rmses):
        xv = max(v, sr) if np.isfinite(sr) else v
        ax1.text(xv + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.9, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    wd_sel = [
        ("drug_mean", "Drug Mean"),
        ("additive_drug_cell_ridge", "Additive"),
        ("catboost_enriched", "CB Enr."),
        ("xgboost_1031", "XGB"),
        ("pathdsp_fnn_1031", "PathDSP FNN"),
        ("biased_als_mf_r20", "ALS MF"),
        ("ard_multikernel_no_aux9", "ARD (144)"),
        ("biovyra_v7_5xbag_no_aux9", "v7 (No Aux9)"),
        ("biovyra_v8_5xbag_with_aux9", "v8 (+Aux9)"),
    ]
    x2 = np.arange(len(wd_sel))
    w = 0.37
    r2s = [max(0.0, float(e2.loc[m, "bag5_within_drug_r2"])) for m, _ in wd_sel]
    pcs = [max(0.0, float(e2.loc[m, "bag5_per_drug_pcc_median"])) for m, _ in wd_sel]
    ax2.bar(x2 - w / 2, r2s, width=w, color="#0f766e", edgecolor="#1e293b", lw=0.5, label="Within-Drug Centered R²")
    ax2.bar(x2 + w / 2, pcs, width=w, color="#2563eb", edgecolor="#1e293b", lw=0.5, label="Median Per-Drug Pearson r")
    for i in range(5, len(wd_sel)):
        ax2.text(i - w / 2, r2s[i] + 0.024, f"{r2s[i]:.2f}", ha="center", fontsize=7.2, fontweight="bold")
        ax2.text(i + w / 2, pcs[i] + 0.024, f"{pcs[i]:.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in wd_sel], rotation=32, ha="right", fontsize=7.9)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_ylabel("Within-Drug Discrimination Score (higher is better)")
    ax2.set_title("(b) Accuracy Beyond Drug Potency\n(138 Drugs with n ≥ 10 Cells)", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig3_repeated_baselines.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig4_sparsity_robustness() -> Path:
    """Fig. 4: Matrix Sparsity Robustness Curves (Random vs. Block Thinning, Aux9 ON vs. OFF)."""
    _set_rc()
    df = pd.read_csv(EXP / "E03_sparsity" / "e3_sparsity_curves.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)

    styles = [
        ("additive_drug_cell", "Additive Drug+Cell", "#64748b", "^", "--"),
        ("biased_als_mf", "Biased ALS MF (r=20)", "#7c3aed", "s", "-."),
        ("ard_multikernel_no_aux9", "ARD Multi-Kernel (Aux9 OFF)", "#2563eb", "o", "-"),
        ("ard_multikernel_with_aux9", "ARD Multi-Kernel (Aux9 ON)", "#0f766e", "D", "-"),
    ]
    for ax, mode, title in (
        (ax1, "random_thinning", "(a) Random Pair Thinning (100% → 25% Train)"),
        (ax2, "block_thinning", "(b) Drug × Cell Block Thinning (100% → 25% Train)"),
    ):
        sub = df[df["missingness_mode"] == mode]
        for m, lab, col, mk, ls in styles:
            s = sub[sub["model"] == m].sort_values("observed_matrix_density", ascending=False)
            x_dens = 100.0 * s["observed_matrix_density"].to_numpy()
            ym = s["rmse_mean"].to_numpy()
            ys = s["rmse_sd"].to_numpy()
            ax.errorbar(x_dens, ym, yerr=ys, marker=mk, linestyle=ls, color=col, lw=2.1, capsize=3.5, label=lab)
        ax.invert_xaxis()
        ax.set_xlabel("Observed Training Matrix Density (%)")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_ylim(0.33, 0.70)

    ax1.set_ylabel("Fixed Held-Out OOF RMSE (lower is better)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, frameon=True, fontsize=8.1)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
    p = FIG_DIR / "fig4_sparsity_robustness.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig5_controlled_ablation() -> Path:
    """Fig. 5: Controlled Leave-One-Block-Out, Single-Kernel, & Attention Ablations (Paired Two-Way Cluster CIs)."""
    _set_rc()
    df = pd.read_csv(EXP / "E04_controlled_ablation" / "e4_controlled_ablation.csv").set_index("variant_id")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel (a): Leave-One-Block-Out Delta RMSE (Positive = removing block worsens error!)
    lobo_rows = [
        ("ind_drop_lineage", "Inductive: − Lineage", "#2563eb"),
        ("ind_drop_crispr", "Inductive: − CRISPR+Tcr", "#3b82f6"),
        ("ind_drop_diffrank", "Inductive: − DiffRank", "#60a5fa"),
        ("ind_drop_rebuilt_rna", "Inductive: − Rebuilt RNA", "#93c5fd"),
        ("int_drop_all_enriched", "Interp.: − All Enriched Bio", "#0f766e"),
        ("int_drop_lineage", "Interp.: − Lineage", "#0d9488"),
        ("int_drop_diffrank", "Interp.: − DiffRank", "#14b8a6"),
        ("int_drop_rebuilt_rna", "Interp.: − Rebuilt RNA", "#2dd4bf"),
        ("int_drop_crispr", "Interp.: − CRISPR+Tcr", "#5eead4"),
    ]
    y1 = np.arange(len(lobo_rows))
    d1 = [float(df.loc[k, "delta_rmse_vs_ref"]) for k, _, _ in lobo_rows]
    lo1 = [d - float(df.loc[k, "ci95_lo"]) for (k, _, _), d in zip(lobo_rows, d1)]
    hi1 = [float(df.loc[k, "ci95_hi"]) - d for (k, _, _), d in zip(lobo_rows, d1)]
    ax1.barh(y1, d1, xerr=[lo1, hi1], capsize=3, color=[c for _, _, c in lobo_rows], edgecolor="#1e293b", lw=0.6, height=0.62)
    ax1.axvline(0.0, color="#334155", lw=1.0)
    ax1.axhline(3.5, color="#64748b", linestyle="--", lw=1.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([l for _, l, _ in lobo_rows], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.0014, 0.0056)
    ax1.set_xlabel("Paired ΔRMSE When Block Removed (+ = Block Helps)")
    ax1.set_title("(a) Leave-One-Block-Out Feature Ablation\n(Paired Two-Way Cluster 95% CIs)", fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (b): Single-Kernel vs Multi-Kernel + Attention Comparison
    k_rows = [
        ("kern_rbf_only", "Single Kernel: RBF (L2)", "#dc2626"),
        ("kern_linear_only", "Single Kernel: Linear", "#f59e0b"),
        ("kern_laplace_only", "Single Kernel: Laplace (L1)", "#2563eb"),
        ("kern_matern32_only", "Single Kernel: Matérn-3/2", "#0d9488"),
        ("attn_differential_mha", "Diff. vs. Std Attention", "#7c3aed"),
    ]
    y2 = np.arange(len(k_rows))
    d2 = [float(df.loc[k, "delta_rmse_vs_ref"]) for k, _, _ in k_rows]
    lo2 = [d - float(df.loc[k, "ci95_lo"]) for (k, _, _), d in zip(k_rows, d2)]
    hi2 = [float(df.loc[k, "ci95_hi"]) - d for (k, _, _), d in zip(k_rows, d2)]
    ax2.barh(y2, d2, xerr=[lo2, hi2], capsize=3.5, color=[c for _, _, c in k_rows], edgecolor="#1e293b", lw=0.6, height=0.56)
    ax2.axvline(0.0, color="#334155", lw=1.0)
    ax2.axhline(3.5, color="#64748b", linestyle="--", lw=1.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([l for _, l, _ in k_rows], fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.010, 0.0168)
    for i, (k, _, _) in enumerate(k_rows):
        pv = float(df.loc[k, "p_twoway_boot"])
        ptxt = f"p={pv:.3f}" if pv >= 0.001 else "p<0.001"
        xv = float(df.loc[k, "ci95_hi"]) + 0.0005 if d2[i] >= 0 else float(df.loc[k, "ci95_hi"]) + 0.0005
        ax2.text(xv, i, ptxt, va="center", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Paired ΔRMSE vs. Reference (Multi-Kernel / Std Attn)")
    ax2.set_title("(b) Single-Kernel & Attention Ablations\n(Paired Two-Way Cluster 95% CIs)", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig5_controlled_ablation.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig6_coldstart_repeated() -> Path:
    """Fig. 6: Repeated Strict Inductive Cold-Start Regimes + Full 3x3 Both-Blind Grid & Cluster Sensitivity."""
    _set_rc()
    cs = pd.read_csv(EXP / "E05_coldstart_repeated" / "e5_coldstart_summary.csv")
    regimes = [
        ("cell_blind_3rep", "Cell-Blind\n(3 Rep)"),
        ("cancer_lineage_blind_fixed", "Lineage-Blind\n(Fixed)"),
        ("drug_blind_3rep", "Drug-Blind\n(3 Rep)"),
        ("both_blind_3x3_full_grid", "Both-Blind\n(3×3 Grid)"),
        ("chemical_cluster_t050_3rep_k133", "Chem-Clust.\n(t=0.50, 3r)"),
        ("chemical_cluster_t070_sens_k76", "Chem-Clust.\n(t=0.70, k=76)"),
    ]
    models = [
        ("entity_mean_baseline", "Entity Mean", "#94a3b8"),
        ("pathdsp_fnn_1031", "PathDSP FNN (1,031)", "#d97706"),
        ("catboost_pathdsp_1031", "CatBoost (1,031)", "#2563eb"),
        ("inductive_biovyra_enriched", "Inductive BIOVYRA (No History)", "#0f766e"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    x = np.arange(len(regimes))
    w = 0.20

    for idx, (m, lab, col) in enumerate(models):
        rm = [float(cs[(cs["regime"] == r) & (cs["model"] == m)]["rmse_mean"].iloc[0]) for r, _ in regimes]
        rsd = [float(cs[(cs["regime"] == r) & (cs["model"] == m)]["rmse_sd"].iloc[0]) for r, _ in regimes]
        r2 = [float(cs[(cs["regime"] == r) & (cs["model"] == m)]["r2_mean"].iloc[0]) for r, _ in regimes]
        ax1.bar(x + (idx - 1.5) * w, rm, yerr=rsd, capsize=2.5, width=w, color=col, edgecolor="#1e293b", lw=0.5, label=lab)
        ax2.bar(x + (idx - 1.5) * w, r2, width=w, color=col, edgecolor="#1e293b", lw=0.5)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in regimes], fontsize=7.6)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax1.set_ylabel("Held-Out RMSE (lower is better; error bars = ±SD)")
    ax1.set_ylim(0.40, 1.38)
    ax1.set_title("(a) Cold-Start RMSE (All 37,732 Pairs / Regime)", fontweight="bold", pad=8)

    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.set_ylabel("Held-Out R² (higher is better)")
    ax2.set_ylim(-0.18, 0.88)
    ax2.set_title("(b) Cold-Start R² (Zero Response History / Aux9)", fontweight="bold", pad=8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, frameon=True, fontsize=8.1)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
    p = FIG_DIR / "fig6_coldstart_repeated.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig7_ccle_tobit() -> Path:
    """Fig. 7: Censor-Aware Left-Censored Tobit vs. MSE GDSC->CCLE Transfer on Frozen 74 Disjoint Cells."""
    _set_rc()
    df = pd.read_csv(EXP / "E07_ccle_tobit" / "e7_ccle_tobit_comparison.csv").set_index("method")
    order = [
        ("Zero-Shot GDSC FNN", "Zero-Shot GDSC"),
        ("CCLE Per-Drug Train Mean", "CCLE Drug Mean"),
        ("Naive Pooled FNN (MSE)", "Naive Pooled (MSE)"),
        ("CCLE-Only FNN (MSE)", "CCLE-Only (MSE)"),
        ("CCLE-Only FNN (Tobit Left-Censored)", "CCLE-Only (Tobit)"),
        ("GDSC Fine-Tuned FNN (MSE)", "Fine-Tuned (MSE)"),
        ("GDSC Fine-Tuned FNN (Tobit Left-Censored)", "Fine-Tuned (Tobit)"),
        ("Joint Calibrated 50/50 (MSE)", "Joint 50/50 (MSE)"),
        ("Joint Calibrated 50/50 (Tobit Left-Censored)", "Joint 50/50 (Tobit)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1.0]})
    y = np.arange(len(order))
    h = 0.37
    cap_v = [float(df.loc[k, "cap_aligned_all1641_rmse"]) for k, _ in order]
    unc_v = [float(df.loc[k, "uncensored_rmse"]) for k, _ in order]
    ax1.barh(y - h / 2, cap_v, height=h, color="#0f766e", edgecolor="#1e293b", lw=0.5, label="Cap-Aligned All-1,641 RMSE")
    ax1.barh(y + h / 2, unc_v, height=h, color="#2563eb", edgecolor="#1e293b", lw=0.5, label="Uncensored n=705 RMSE (<8 μM)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([l for _, l in order], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.48)
    ax1.set_xlabel("Held-Out CCLE RMSE on 74 Disjoint Cells (lower is better)")
    ax1.set_title("(a) Cap-Aligned vs. Uncensored Error (n = 1,641 / 705)", fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    aucs = [float(df.loc[k, "censor_auroc"]) for k, _ in order]
    cols2 = ["#dc2626", "#94a3b8", "#f59e0b", "#60a5fa", "#0f766e", "#3b82f6", "#0d9488", "#2563eb", "#047857"]
    b2 = ax2.barh(y, aucs, height=0.62, color=cols2, edgecolor="#1e293b", lw=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in order])
    ax2.invert_yaxis()
    ax2.set_xlim(0.60, 0.94)
    for b, v in zip(b2, aucs):
        ax2.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.9, fontweight="bold")
    ax2.set_xlabel("8 μM Left-Censoring Discrimination AUROC (higher is better)")
    ax2.set_title("(b) Censoring Consistency AUROC (y ≤ −0.9031)", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=2.2)
    p = FIG_DIR / "fig7_ccle_tobit.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig8_conformal_clean() -> Path:
    """Fig. 8: Clean Cell-Disjoint Split-Conformal Coverage (with Grouped CIs) & Risk-Coverage vs Random Control."""
    _set_rc()
    cov = pd.read_csv(EXP / "E06_conformal_clean" / "e6_conformal_calibration.csv")
    rc = pd.read_csv(EXP / "E06_conformal_clean" / "e6_risk_coverage_with_random_control.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    noms = [0.80, 0.90, 0.95]
    x = np.arange(len(noms))
    w = 0.21

    def _get(mod, meth):
        s = cov[(cov["model"] == mod) & (cov["method"] == meth)].set_index("nominal_coverage")
        m = [100.0 * float(s.loc[n, "empirical_coverage"]) for n in noms]
        lo = [100.0 * (float(s.loc[n, "empirical_coverage"]) - float(s.loc[n, "cov_ci95_lo"])) for n in noms]
        hi = [100.0 * (float(s.loc[n, "cov_ci95_hi"]) - float(s.loc[n, "empirical_coverage"])) for n in noms]
        return m, lo, hi

    series = [
        ("Raw MC Dropout (FNN)", "Clean_CellDisjoint_FNN", "Raw_MC_Dropout_Normal", "#dc2626"),
        ("Conformal Const. (FNN)", "Clean_CellDisjoint_FNN", "Split_Conformal_Constant", "#f59e0b"),
        ("Conformal MC-Norm (FNN)", "Clean_CellDisjoint_FNN", "Split_Conformal_MC_Normalized", "#2563eb"),
        ("Conformal Const. (v8 OOF)", "Offline_BIOVYRA_v8_OOF", "Split_Conformal_Constant", "#0f766e"),
    ]
    for i, (lab, mod, meth, col) in enumerate(series):
        vals, lo, hi = _get(mod, meth)
        bars = ax1.bar(x + (i - 1.5) * w, vals, yerr=[lo, hi], capsize=2.5, width=w * 0.90, color=col, label=lab, edgecolor="#1e293b", lw=0.5)
        for b, v, h_e in zip(bars, vals, hi):
            ax1.text(b.get_x() + b.get_width() / 2, v + h_e + 2.2, f"{v:.1f}%", ha="center", va="bottom", rotation=90, fontsize=7.5, fontweight="bold")
    for idx, nv in enumerate(noms):
        ax1.plot([idx - 0.44, idx + 0.44], [nv * 100, nv * 100], color="#0f172a", linestyle="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["80% Nominal", "90% Nominal", "95% Nominal"])
    ax1.set_ylabel("Empirical Held-Out Coverage (% ± 95% Cell CI)")
    ax1.set_ylim(0, 138)
    ax1.set_title("(a) Cell-Disjoint Split-Conformal Coverage", fontweight="bold", pad=8)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    for mod, lab, col, mk in (
        ("Clean_CellDisjoint_FNN_MC_SD", "Clean FNN (MC SD Abstention)", "#2563eb", "o"),
        ("Offline_BIOVYRA_v8_Ens_SD", "Offline v8 (Ensemble SD Abstention)", "#0f766e", "s"),
    ):
        s = rc[rc["model"] == mod].sort_values("coverage_retained_frac", ascending=False)
        xf = 100.0 * s["coverage_retained_frac"].to_numpy()
        ax2.plot(xf, s["selective_rmse"], marker=mk, lw=2.3, color=col, label=lab)
        ax2.plot(xf, s["random_control_rmse_mean"], linestyle="--", lw=1.5, color=col, alpha=0.55, label=lab.split(" ")[0] + " Random-Retention Control")
        ax2.fill_between(xf, s["random_control_rmse_mean"] - s["random_control_rmse_sd"], s["random_control_rmse_mean"] + s["random_control_rmse_sd"], color=col, alpha=0.12)
    ax2.invert_xaxis()
    ax2.set_xlabel("Retained Test Coverage After Abstention (%)")
    ax2.set_ylabel("Selective Held-Out RMSE (lower is better)")
    ax2.set_ylim(0.27, 0.68)
    ax2.set_title("(b) Risk–Coverage vs. Random-Retention Control", fontweight="bold", pad=8)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=7.5, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig8_conformal_clean.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


def make_fig9_biomarkers_and_ranking() -> Path:
    """Fig. 9: Retrospective Biomarker Controls (Full vs. No-CRISPR vs. Additive) & Fair Tie-Aware Ranking."""
    _set_rc()
    bio = pd.read_csv(EXP / "E08_biomarker_ranking" / "e8_biomarker_controls.csv")
    rk = pd.read_csv(EXP / "E08_biomarker_ranking" / "e8_tieaware_ranking.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    cohorts = [
        ("Trametinib_MAPK", "Trametinib\nMAPK\n(102 / 53)"),
        ("Afatinib_EGFR_ERBB2", "Afatinib\nEGFR/ERBB2\n(56 / 103)"),
        ("Navitoclax_BCL2_BCL2L1", "Navitoclax\nBCL2/XL\n(135 / 17)"),
        ("AZD4547_FGFR1_3", "AZD4547\nFGFR1–3\n(17 / 136)"),
    ]
    m_specs = [
        ("Measured_GDSC", "Measured GDSC", "#2563eb"),
        ("Full_BIOVYRA_v8", "Full BIOVYRA v8", "#0f766e"),
        ("No_CRISPR_Refit_Model", "No-CRISPR Refit", "#14b8a6"),
        ("Additive_Drug_Cell", "Additive Control", "#94a3b8"),
    ]
    x = np.arange(len(cohorts))
    w = 0.20
    for idx, (m, lab, col) in enumerate(m_specs):
        d = [float(bio[(bio["cohort"] == c) & (bio["model"] == m)]["unadj_delta"].iloc[0]) for c, _ in cohorts]
        lo = [dv - float(bio[(bio["cohort"] == c) & (bio["model"] == m)]["unadj_ci95_lo"].iloc[0]) for (c, _), dv in zip(cohorts, d)]
        hi = [float(bio[(bio["cohort"] == c) & (bio["model"] == m)]["unadj_ci95_hi"].iloc[0]) - dv for (c, _), dv in zip(cohorts, d)]
        ax1.bar(x + (idx - 1.5) * w, d, yerr=[lo, hi], capsize=2.2, width=w, color=col, edgecolor="#1e293b", lw=0.5, label=lab)
    ax1.axhline(0.0, color="#334155", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in cohorts], fontsize=7.8)
    ax1.set_ylim(-0.30, 1.58)
    ax1.set_ylabel("Sensitivity Gain Δ(−log₁₀ IC50): Biomarker+ vs. −")
    ax1.set_title("(a) Retrospective Biomarker Controls (Full vs. No-CRISPR)", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    sub_d = rk[rk["ranking_task"] == "Per_Drug_CellLine_Prioritization"].set_index("model")
    m_ord = [
        ("constant_drug_potency_tie_fair", "Const. Drug\n(Tie-Fair)"),
        ("additive_drug_cell_ridge", "Additive\nD+C"),
        ("catboost_1031", "CatBoost\n(1,031)"),
        ("pathdsp_fnn_1031", "PathDSP\nFNN"),
        ("biased_als_mf_r20", "ALS MF\n(r=20)"),
        ("biovyra_v7_5xbag_no_aux9", "BIOVYRA v7\n(No Aux9)"),
        ("biovyra_v8_5xbag_with_aux9", "BIOVYRA v8\n(+Aux9)"),
    ]
    x2 = np.arange(len(m_ord))
    w2 = 0.26
    ax2.bar(x2 - w2, [float(sub_d.loc[m, "precision_at_10"]) for m, _ in m_ord], width=w2, color="#0f766e", edgecolor="#1e293b", lw=0.5, label="Precision@10 (Top-25%)")
    ax2.bar(x2, [float(sub_d.loc[m, "ndcg_at_10_nonneg"]) for m, _ in m_ord], width=w2, color="#2563eb", edgecolor="#1e293b", lw=0.5, label="Non-Negative NDCG@10")
    ax2.bar(x2 + w2, [float(sub_d.loc[m, "spearman_tie_fair"]) for m, _ in m_ord], width=w2, color="#f59e0b", edgecolor="#1e293b", lw=0.5, label="Tie-Fair Spearman ρ")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in m_ord], fontsize=7.5)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Within-Drug Ranking Metric (131 Drugs ≥20 Cells)")
    ax2.set_title("(b) Fair Tie-Aware Cell-Line Prioritization per Drug", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=3.0)
    p = FIG_DIR / "fig9_biomarkers_ranking.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08, facecolor="#ffffff")
    plt.close(fig)
    return p


# =============================================================================
# DUAL-FORMAT OPENXML MANUSCRIPT BUILDER (2-COLUMN IEEE & 1-COLUMN JOURNAL)
# =============================================================================

def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


class ManuscriptBuilder:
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

    def _link_run(self, url: str, label: str | None = None, *, size_half_pt: int = 18) -> str:
        rid = self._add_hyperlink_rid(url)
        txt = label or url
        rpr = [
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>',
            f'<w:sz w:val="{size_half_pt}"/>', f'<w:szCs w:val="{size_half_pt}"/>',
            '<w:color w:val="0563C1"/>', '<w:u w:val="single"/>',
        ]
        return f'<w:hyperlink r:id="{rid}" w:history="1"><w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(txt)}</w:t></w:r></w:hyperlink>'

    def _section_break(self, cols: int) -> None:
        if self.single_column:
            return
        col_xml = '<w:cols w:num="1"/>' if cols == 1 else '<w:cols w:num="2" w:space="360"/>'
        self.blocks.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:sectPr>'
            '<w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
            f'{col_xml}</w:sectPr></w:pPr></w:p>'
        )

    def add_title_block(self, title: str, authors: list[tuple[str, str]], affiliation_lines: list[str]) -> None:
        title_sz = 36 if self.single_column else 40
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="40" w:after="140" w:line="265" w:lineRule="auto"/></w:pPr>'
            f'{self._run(title, size_half_pt=title_sz, bold=True, color="0F172A" if self.single_column else None)}</w:p>'
        )
        col_w = min(4000, 10440 // len(authors))
        grid = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in authors)
        name_sz = 22 if self.single_column else 20
        dept_sz = 20 if self.single_column else 18
        cells = []
        for name, dept in authors:
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                '<w:tcBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="15" w:after="15"/></w:pPr>{self._run(name, size_half_pt=name_sz, bold=True)}</w:p>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="20"/></w:pPr>{self._run(dept, size_half_pt=dept_sz, italic=True)}</w:p></w:tc>'
            )
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{col_w * len(authors)}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
            '<w:tblCellMar><w:top w:w="10" w:type="dxa"/><w:left w:w="40" w:type="dxa"/><w:bottom w:w="10" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid><w:tr>{"".join(cells)}</w:tr></w:tbl>'
        )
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
                f'{self._run("Abstract—", size_half_pt=21, bold=True, italic=True)}{self._run(abstract_text, size_half_pt=21)}</w:p>'
            )
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="260" w:right="260"/><w:spacing w:before="0" w:after="180" w:line="264" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Index Terms—", size_half_pt=21, bold=True, italic=True)}{self._run(index_terms, size_half_pt=21)}</w:p>'
            )
        else:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="40" w:after="80" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Abstract—", size_half_pt=18, bold=True, italic=True)}{self._run(abstract_text, size_half_pt=18)}</w:p>'
            )
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="0" w:after="140" w:line="230" w:lineRule="auto"/></w:pPr>'
                f'{self._run("Index Terms—", size_half_pt=18, bold=True, italic=True)}{self._run(index_terms, size_half_pt=18)}</w:p>'
            )

    def add_h1(self, text: str) -> None:
        if self.single_column:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="230" w:after="90"/>'
                '<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="0F766E"/></w:pBdr></w:pPr>'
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
                f'{self._run(text, size_half_pt=20, italic=True)}</w:p>'
            )

    def add_p(self, text: str, *, lead_bold: str | None = None, indent: bool = True, align: str = "both") -> None:
        sz = 22 if self.single_column else 20
        line_sp = 276 if self.single_column else 235
        after_sp = 115 if self.single_column else 65
        ind = "" if self.single_column else ('<w:ind w:firstLine="220"/>' if indent else "")
        parts = ([self._run(lead_bold, size_half_pt=sz, bold=True)] if lead_bold else []) + [self._run(text, size_half_pt=sz)]
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{align}"/>{ind}<w:spacing w:before="0" w:after="{after_sp}" w:line="{line_sp}" w:lineRule="auto"/></w:pPr>{"".join(parts)}</w:p>'
        )

    def add_url_line(self, label: str, url: str) -> None:
        lbl_sz = 21 if self.single_column else 18
        lnk_sz = 20 if self.single_column else 17
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="140"/><w:spacing w:before="20" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'{self._run(label + ": ", size_half_pt=lbl_sz, bold=True)}{self._link_run(url, url, size_half_pt=lnk_sz)}</w:p>'
        )

    def add_numbered_item(self, num: int, lead: str, text: str) -> None:
        sz = 22 if self.single_column else 20
        line_sp = 272 if self.single_column else 232
        after_sp = 75 if self.single_column else 48
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="280" w:hanging="280"/><w:spacing w:before="0" w:after="{after_sp}" w:line="{line_sp}" w:lineRule="auto"/></w:pPr>'
            f'{self._run(f"{num}) ", size_half_pt=sz, bold=True)}{self._run(lead, size_half_pt=sz, italic=True)}{self._run(text, size_half_pt=sz)}</w:p>'
        )

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        tot_w, eq_w, num_w, sz = (9600, 8800, 800, 21) if self.single_column else (4860, 4260, 600, 18)
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{tot_w}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{eq_w}"/><w:gridCol w:w="{num_w}"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{eq_w}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="55" w:after="55"/></w:pPr>{self._run(eq_text, size_half_pt=sz, italic=True)}</w:p></w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="{num_w}" w:type="dxa"/></w:tcPr><w:p><w:pPr><w:jc w:val="right"/><w:spacing w:before="55" w:after="55"/></w:pPr>{self._run(eq_num, size_half_pt=sz)}</w:p></w:tc>'
            '</w:tr></w:tbl>'
        )

    def _figure_xml(self, path: Path, caption: str, width_inches: float) -> None:
        rid = self._next_rid()
        self.media.append((rid, path))
        w_px, h_px = _png_size(path)
        w_in = min(width_inches, 6.75) if self.single_column else width_inches
        cx = int(w_in * 914400)
        cy = int(cx * (h_px / max(w_px, 1)))
        docpr_id = self._docpr_id
        self._docpr_id += 1
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="110" w:after="45"/></w:pPr>'
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="{xml_escape(path.name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            '</wp:inline></w:drawing></w:r></w:p>'
        )
        cap_sz = 19 if self.single_column else 16
        cap_after = 145 if self.single_column else 105
        cap_line = 236 if self.single_column else 216
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="{cap_after}" w:line="{cap_line}" w:lineRule="auto"/></w:pPr>'
            f'{self._run(caption, size_half_pt=cap_sz)}</w:p>'
        )

    def add_figure(self, path: Path, caption: str, *, width_inches: float = 6.75, full_width: bool = True) -> None:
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
        pad_h = 56 if self.single_column else 46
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
                '<w:tcBorders><w:top w:val="single" w:sz="8" w:color="1E293B"/><w:bottom w:val="single" w:sz="6" w:color="1E293B"/>'
                '<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="28" w:after="28"/></w:pPr>{self._run(h, size_half_pt=eff_font, bold=True)}</w:p></w:tc>'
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
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(col_widths_twips)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblCellMar><w:top w:w="{pad_v}" w:type="dxa"/><w:left w:w="{pad_h}" w:type="dxa"/><w:bottom w:w="{pad_v}" w:type="dxa"/><w:right w:w="{pad_h}" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{tbl_grid}</w:tblGrid>{"".join(tr_xml)}</w:tbl>'
        )
        if note:
            note_sz = 17 if self.single_column else 14
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="35" w:after="125" w:line="225" w:lineRule="auto"/></w:pPr>'
                f'{self._run(note, size_half_pt=note_sz, italic=True, color="334155")}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:before="0" w:after="95"/></w:pPr></w:p>')

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]], *, note: str | None = None, font_half_pt: int = 12, col_widths_twips: list[int] | None = None, full_width: bool = True, highlight_tags: tuple[str, ...] = ("BIOVYRA v8", "Inductive BIOVYRA", "Joint Calibrated 50/50")) -> None:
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
            f'{self._run(f"[{num}] ", size_half_pt=sz, bold=True)}{self._run(text, size_half_pt=sz)}</w:p>'
        )

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.single_column:
            final_sect = '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:num="1"/></w:sectPr>'
            default_sz = "22"
        else:
            final_sect = '<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:num="2" w:space="360"/></w:sectPr>'
            default_sz = "20"
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{"".join(self.blocks)}{final_sect}</w:body></w:document>'
        )
        rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>']
        for rid, path in self.media:
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{path.name}"/>')
        for rid, url in self.links:
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{xml_escape(url)}" TargetMode="External"/>')
        rels_xml = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>'
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
            f'<w:sz w:val="{default_sz}"/><w:szCs w:val="{default_sz}"/>'
            '</w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style></w:styles>'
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
        root_rels = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", rels_xml)
            zf.writestr("word/styles.xml", styles_xml)
            for _, p in self.media:
                zf.write(p, f"word/media/{p.name}")


def build_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Load all real audited experimental tables
    e1 = json.loads((EXP / "E01_leakage" / "e1_summary.json").read_text(encoding="utf-8"))
    e2 = pd.read_csv(EXP / "E02_repeated_baselines" / "e2_matched_summary.csv").set_index("model")
    e2_ci = pd.read_csv(EXP / "E02_repeated_baselines" / "e2_paired_bootstrap_cis.csv")
    e3 = pd.read_csv(EXP / "E03_sparsity" / "e3_sparsity_curves.csv")
    e4 = pd.read_csv(EXP / "E04_controlled_ablation" / "e4_controlled_ablation.csv").set_index("variant_id")
    e5 = pd.read_csv(EXP / "E05_coldstart_repeated" / "e5_coldstart_summary.csv")
    e5_ci = pd.read_csv(EXP / "E05_coldstart_repeated" / "e5_paired_bootstrap_cis.csv")
    e6_cov = pd.read_csv(EXP / "E06_conformal_clean" / "e6_conformal_calibration.csv")
    e6_rc = pd.read_csv(EXP / "E06_conformal_clean" / "e6_risk_coverage_with_random_control.csv")
    e7 = pd.read_csv(EXP / "E07_ccle_tobit" / "e7_ccle_tobit_comparison.csv").set_index("method")
    e7_ci = pd.read_csv(EXP / "E07_ccle_tobit" / "e7_paired_bootstrap_cis.csv")
    e8_bio = pd.read_csv(EXP / "E08_biomarker_ranking" / "e8_biomarker_controls.csv")
    e8_neg = pd.read_csv(EXP / "E08_biomarker_ranking" / "e8_unrelated_geneset_negative_controls.csv")
    e8_rk = pd.read_csv(EXP / "E08_biomarker_ranking" / "e8_tieaware_ranking.csv")
    m40 = json.loads((EXP / "X15_latency" / "m40_latency_benchmark.json").read_text(encoding="utf-8"))
    x11 = json.loads((EXP / "X11_explain" / "x11_summary.json").read_text(encoding="utf-8"))

    # Generate all 9 300-DPI figures once
    figs = (
        make_fig1_architecture(),
        make_fig2_dataset_and_splits(),
        make_fig3_repeated_baselines(),
        make_fig4_sparsity_robustness(),
        make_fig5_controlled_ablation(),
        make_fig6_coldstart_repeated(),
        make_fig7_ccle_tobit(),
        make_fig8_conformal_clean(),
        make_fig9_biomarkers_and_ranking(),
    )

    for single_col, target, tag in (
        (False, OUT_DOCX_IEEE, "IEEE 2-COLUMN"),
        (True, OUT_DOCX_SINGLE, "SINGLE-COLUMN"),
    ):
        _populate(single_col, target, tag, figs, (e1, e2, e2_ci, e3, e4, e5, e5_ci, e6_cov, e6_rc, e7, e7_ci, e8_bio, e8_neg, e8_rk, m40, x11))


def _populate(single_col: bool, out_path: Path, tag: str, figs: tuple[Path, ...], data: tuple) -> None:
    f1, f2, f3, f4, f5, f6, f7, f8, f9 = figs
    e1, e2, e2_ci, e3, e4, e5, e5_ci, e6_cov, e6_rc, e7, e7_ci, e8_bio, e8_neg, e8_rk, m40, x11 = data

    doc = ManuscriptBuilder(single_column=single_col)
    doc.add_title_block(
        "BIOVYRA: Multi-Kernel Pathway-Enriched Ensemble Modeling and Censor-Aware Adaptation for Cancer Drug Sensitivity Prediction",
        [
            ("R. Vaishnavi Naga Sai", "Department of Computer Science and Engineering"),
            ("A.V.S. Sharvani", "Department of Computer Science and Engineering"),
        ],
        [
            "Keshav Memorial Engineering College, Uppal, Hyderabad, Telangana, India",
            "Affiliated to Osmania University",
        ],
    )

    # ABSTRACT
    doc.add_abstract(
        "Computational prediction of cancer cell-line drug sensitivity faces persistent methodological challenges: strong drug-potency main effects often mask weak within-drug discrimination, cross-study transfer from GDSC to CCLE degrades under right-censored 8 μM assay caps, and uncalibrated Monte Carlo Dropout intervals fail to achieve nominal predictive coverage. We present BIOVYRA, a pathway-enriched pharmacogenomic framework extending PathDSP across three strictly separated modeling protocols: (1) an offline 5×10-fold pair-interpolation ensemble (Tier 1: BIOVYRA v7/v8) combining unsupervised biological enrichment (DepMap CRISPR essentiality, DiffRank pathway activity, rebuilt RNA-seq, and Oncotree lineage), automatic relevance determination (ARD) multi-kernel covariance (Matérn-3/2, Laplace, RBF, and linear kernels), neural/tree encoders, and nested L₂-regularized hierarchical stacking; (2) a strictly inductive cold-start model with zero response-history or auxiliary-drug access; and (3) a lightweight online PyTorch serving network (Tier 2) for real-time inference, explanation, censor-aware CCLE adaptation, and split-conformal calibration. On the matched 144-drug GDSC benchmark (37,732 pairs) across identical 5×10-fold outer partitions (50 folds; full end-to-end leakage audit: 0.00e+00 test-label corruption drift), BIOVYRA reduces pooled RMSE from 0.5080 (5×-bagged Additive Drug+Cell), 0.4489 (XGBoost), 0.3977 (CPU-matched PathDSP FNN; GPU 150-epoch Repeat-1: 0.3780), and 0.3847 (Biased ALS MF) to 0.3516 (single-model ARD multi-kernel, 198 s CPU), 0.3423 (v7 without Aux9), and 0.3412 (v8 with Aux9; MAE 0.2515, R² 0.9196, within-drug centered R² 0.7285; all Holm-adjusted two-way cluster bootstrap p ≤ 0.020). Leave-one-block-out ablations confirm significant multi-kernel gains over every single kernel (p < 0.001) and sustained advantages down to 18.5% matrix density, while candidly showing Differential vs. Standard Attention differences (p = 0.378) are statistically inconclusive. With all response history removed, Inductive BIOVYRA outperforms PathDSP FNN and CatBoost on repeated cell-blind (RMSE 0.5767 ± 0.0014), lineage-blind (0.5938), and chemical-cluster splits (1.0985 ± 0.0201), while confirming weak unseen-compound R² (0.129–0.188 across drug-blind and full 3×3 both-blind grids). On 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs; 57.0% left-censored at y = −log₁₀(8 μM) = −0.9031), supervised adaptation lowers cap-aligned RMSE from 0.7235 (zero-shot) to 0.4147–0.4225; left-censored Gaussian Tobit training raises censoring discrimination AUROC from 0.840–0.841 (MSE) to 0.859–0.871, though paired RMSE differences between joint and target-only adaptation remain statistically inconclusive (p > 0.50). Cell-disjoint split-conformal calibration raises raw MC Dropout coverage from 55.2% to 94.1% (95% cell-grouped CI [92.5%, 95.4%]) at the 95% nominal level, and retrospective biomarker controls confirm mechanistic concordance even in a refitted No-CRISPR model alongside null unrelated-gene controls (BH q = 0.318–0.929). Code, manifests, and a non-clinical web/API studio are archived for reproducibility.",
        "Cancer pharmacogenomics, drug sensitivity prediction, multi-kernel learning, pathway enrichment, Tobit censoring, split-conformal calibration, cold-start generalization, reproducible benchmarking.",
    )

    # I. INTRODUCTION
    doc.add_h1("I. INTRODUCTION")
    doc.add_p(
        "High-throughput pharmacogenomic screens such as the Genomics of Drug Sensitivity in Cancer (GDSC) [2] and the Cancer Cell Line Encyclopedia (CCLE) [3] quantify drug potency across hundreds of molecularly profiled cancer cell lines, providing a foundational benchmark for machine learning models that predict cellular sensitivity from chemical and multi-omics features. Yet landmark critical evaluations—particularly Xia et al. [4] and the DrEval benchmark of Bernett et al. [5]—demonstrate that strong pooled correlation on randomly split drug–cell pairs can be dominated by mean drug potency differences, while complex neural networks frequently fail to surpass additive drug-and-cell controls or gradient-boosted trees under strict entity-blind splits and cross-study transfer."
    )
    doc.add_p(
        "PathDSP (Tang and Gottlieb, 2021) [1] established a widely used pathway-enriched representation summarizing chemical descriptors (CHEM), drug-target network propagation (DG-Net via NetPEA [9] and DGIdb [10]), ssGSEA expression scores (EXP [11]), and pathway-projected somatic mutations and copy-number alterations (MUT-Net, CNV-Net [12]) into 1,031 features processed by a four-hidden-layer ELU feed-forward neural network (FNN). However, auditing and extending PathDSP under modern Q1 evaluation standards exposes four methodological gaps: (i) standard FNNs and single smooth kernels do not exploit non-smooth biological similarity structure or unsupervised functional priors (DepMap CRISPR gene effect [24], within-cell rank-normalized DiffRank pathways [8]); (ii) previous comparisons frequently mix single-repeat baselines with multi-repeat bagged ensembles or conflate matrix-completion history with inductive generalization; (iii) direct GDSC→CCLE transfer ignores that 53.9%–57.0% of CCLE observations are censored at an 8 μM assay ceiling (left-censored at y = −log₁₀(8) = −0.9031); and (iv) uncalibrated stochastic dropout intervals substantially undercover held-out errors."
    )

    doc.add_h2("A. Primary Contribution and Scope Relative to PathDSP")
    doc.add_p(
        "BIOVYRA inherits PathDSP's aligned 1,031-feature pathway backbone and 4-layer ELU serving FNN topology, and introduces four focused, rigorously isolated methodological contributions evaluated under fixed information-access rules: (1) unsupervised biological enrichment (DepMap CRISPR drivers, 4-dimensional target-matched CRISPR tensor, DiffRank within-cell percentile pathways, rebuilt 196-pathway RNA-seq, and Oncotree lineage) combined with non-smooth automatic relevance determination (ARD) multi-kernel covariance (Matérn-3/2, Laplace, RBF, and linear kernels) that substantially improves accuracy beyond drug potency (within-drug centered R²) in pair interpolation and under sparsity; (2) a strictly inductive cold-start variant with zero response-history access evaluated across repeated cell-blind, lineage-blind, drug-blind, full 3×3 both-blind, and chemical-cluster splits; (3) censor-aware left-censored Gaussian Tobit adaptation on a canonically reconciled, biologically disjoint CCLE cohort; and (4) cell-disjoint split-conformal predictive calibration with grouped uncertainty and random-retention abstention controls. Our interactive web/API platform is presented strictly as a secondary research-accessibility tool."
    )

    doc.add_h2("B. Pre-Specified Research Questions Mapped to Experiments")
    doc.add_numbered_item(1, "RQ1 (Leakage Control & Matched Repeated Interpolation Accuracy): ",
                          "Under an end-to-end fold-disjoint and test-label-corruption audit (Section III-C) and identical 5×10-fold repeated splits across 12 comparators (Section V-A), how much accuracy beyond drug potency and matrix-factorization baselines does BIOVYRA achieve under single-repeat, 5-repeat bagged, and sparse-matrix conditions?")
    doc.add_numbered_item(2, "RQ2 (Controlled Component Isolation): ",
                          "Holding folds, learner family, and training budget fixed (Section V-B), what are the paired leave-one-block-out effects of CRISPR, DiffRank, rebuilt RNA-seq, lineage, multi-kernel vs. single-kernel covariance, and differential vs. standard multi-head attention?")
    doc.add_numbered_item(3, "RQ3 (Strict Inductive Cold-Start Generalization): ",
                          "When all response history, Cell-EASE, and Aux9 features are disabled (Section V-C), does Inductive BIOVYRA outperform PathDSP FNN, CatBoost, and entity means across repeated cell-blind, lineage-blind, drug-blind, full 3×3 both-blind, and chemical-cluster splits?")
    doc.add_numbered_item(4, "RQ4 (Censor-Aware GDSC→CCLE Adaptation): ",
                          "On a frozen, canonically verified cohort of 74 biologically disjoint CCLE test cell lines with 57.0% left-censored observations at −0.9031 (Section V-D), how do left-censored Gaussian Tobit and standard MSE objectives compare across zero-shot, target-only, fine-tuned, and joint-calibrated models?")
    doc.add_numbered_item(5, "RQ5 (Clean Conformal Calibration, Retrospective Biomarker Controls, & Fair Ranking): ",
                          "Does cell-disjoint split-conformal calibration correct raw MC Dropout undercoverage and beat random abstention (Section V-E), does retrospective mechanistic concordance persist in a refitted No-CRISPR model while unrelated negative controls stay null (Section V-F), and does tie-aware within-drug ranking improve valid non-negative NDCG@10 (Section V-G)?")

    # II. RELATED WORK (With Table I Comparison + Kernel Literature + Verified Citations)
    doc.add_h1("II. RELATED WORK")
    doc.add_p(
        "Pharmacogenomic sensitivity modeling spans linear regularized models, multi-kernel learners, tree ensembles, and deep neural architectures (Table I). Early multi-kernel work—notably the DREAM7 winning Bayesian multitask multiple kernel learning (MKL) framework of Costello et al. [27] and the kernelized Bayesian matrix factorization (KBMF) formulation of Ammad-ud-din et al. [28]—demonstrated that combining multi-omics similarity kernels across cell lines improves drug-response modeling when sample sizes are modest (~100–500 cells). Subsequent deep learning architectures such as DeepDSC [6] (autoencoded expression with Morgan fingerprints) and tCNNS [7] (dual convolutional encoders) increased model capacity but sacrificed biological transparency."
    )
    doc.add_p(
        "Pathway-centric methods bridged representation power and biological interpretability. Wang et al. [8] benchmarked four pathway-activity estimators (DiffRank, GSVA, PLAGE, and Z-score), showing that rank-based pathway summaries stabilize cross-platform predictions. PathDSP [1] combined five curated chemical and pathway-propagated modalities inside an ELU FNN and explored gene-essentiality priors in supplementary analyses. Precily [13] extended pathway-expression prediction to patient-derived models, PASO [14] introduced pathway-difference features and cross-attention evaluated under cell-blind and drug-blind splits, DeepCCDS [15] modeled cancer-driver signals with Integrated Gradients [16], and OmicsDRP [17] integrated dual-branch multi-omics profiles with pre-trained chemical transformer embeddings (MoLFormer) and SHAP interpretability [18]. Critically, Xia et al. [4] and Bernett et al. (DrEval [5]) revealed that pooled metrics often obscure weak generalization on unseen cells, unseen scaffolds, and external assays, motivating mandatory classical controls, entity-blind splits, and paired cluster inference. BIOVYRA integrates these lessons by pairing multi-kernel pathway/essentiality covariance with strict protocol separation, Tobit censoring awareness, and cell-disjoint conformal calibration [19]."
    )

    doc.add_table(
        "TABLE I. STRUCTURED COMPARISON OF PRIOR PHARMACOGENOMIC DRUG-RESPONSE FRAMEWORKS AND BIOVYRA",
        ["Method / Study", "Input Modalities", "Response History", "Validation Splits", "Target Endpoint", "Primary Limitations Addressed Here"],
        [
            ["Bayesian MKL [27] / KBMF [28]", "Multi-omics cell kernels + drug descriptors", "Multi-task shared latent factors", "Random / cell holdout (DREAM/GDSC)", "IC50 / GI50", "Single smooth RBF/linear kernels; no CCLE censoring or conformal intervals"],
            ["DeepDSC [6] / tCNNS [7]", "Gene expression + Morgan / SMILES CNN", "None (inductive)", "Random pair & leave-out splits", "ln(IC50) / IC50", "Gene-level overfitting; weak biological interpretability; no UQ calibration"],
            ["Wang et al. [8]", "Pathway activity (DiffRank, GSVA, PLAGE, Z)", "None (inductive)", "Within-cohort CV (GDSC/CCLE)", "IC50", "Single expression modality; no target propagation or multi-kernel fusion"],
            ["PathDSP [1]", "CHEM, DG-Net, ssGSEA EXP, MUT-Net, CNV-Net (1,031)", "None (inductive FNN)", "5×10 pair CV; leave-drug/cell-out", "−log₁₀(IC50 in μM)", "Single FNN; uncalibrated dropout; degrades under CCLE 8 μM censoring"],
            ["Precily [13]", "Pathway expression + drug descriptors", "None (inductive)", "Cell-line & PDX/patient transfer", "ln(IC50) / response", "Expression-only biology; no multi-kernel or split-conformal intervals"],
            ["PASO [14]", "Pathway difference vectors + cross-attention", "None (inductive)", "Random, cell-blind, drug-blind", "IC50", "No CRISPR essentiality, Tobit censoring, or conformal uncertainty"],
            ["DeepCCDS [15]", "Cancer-driver multi-omics + IG attribution", "None (inductive)", "Internal CV + external cohorts", "IC50 / AUC", "No multi-kernel interpolation or split-conformal calibration"],
            ["OmicsDRP [17]", "Multi-omics + MoLFormer + SHAP", "None (inductive)", "GDSC random & cold-start splits", "ln(IC50)", "No CCLE Tobit censoring audit or cell-disjoint conformal intervals"],
            ["DrEval [5]", "Standardized benchmark suite (controls + GBDTs)", "Benchmarks both", "Random, cell, drug, scaffold, cross", "IC50 / AUC", "Evaluation standard (not a new predictor); guides our controls & splits"],
            ["BIOVYRA (Ours)", "PathDSP 1,031 + CRISPR/Tcr + DiffRank + RNA + Lineage", "Strictly separated: Interp. vs. Inductive", "5×10 CV, sparsity, 5 cold-start, 3×3 grid, 74-cell CCLE", "−log₁₀(IC50 in μM) + Left-Censored Tobit", "Legacy 144-drug GDSC; weak novel-drug R²; no untouched 3rd cohort yet"],
        ],
        note="Note: In our companion four-method pathway module, deterministic Mann–Whitney U rank statistics are used alongside DiffRank, PLAGE, and Z-score rather than claiming exact GSVA Kolmogorov–Smirnov random-walk reproduction.",
        font_half_pt=11,
        col_widths_twips=[1460, 2120, 1280, 1740, 1340, 2500],
        full_width=True,
        highlight_tags=("BIOVYRA",),
    )

    # III. DATASETS, IDENTITY RECONCILIATION, AND LEAKAGE CONTROLS
    doc.add_h1("III. DATASETS, IDENTITY RECONCILIATION, AND LEAKAGE CONTROLS")

    doc.add_h2("A. Dataset Provenance, Units, Exclusions, and Missing-Value Handling")
    doc.add_p(
        "All experiments operate on version-locked archives of the PathDSP processed GDSC and CCLE matrices and Broad DepMap CRISPRGeneEffect/Model metadata (complete 64-character SHA-256 digests and provenance manifests are archived in the public repository). Drug sensitivity targets follow the PathDSP convention y = −log₁₀(IC50 in μM), where larger y denotes higher sensitivity and inverse concentration is IC50 = 10⁻ʸ μM. Direct inspection of the raw CCLE response file confirms a lower assay floor at y_min = −0.90309 = −log₁₀(8.0 μM), meaning 5,712 of 10,602 complete CCLE measurements (53.9%) are left-censored at y ≤ −0.9031 (corresponding to right-censored IC50 ≥ 8 μM). Within GDSC, 9 of 153 raw drugs lack STRING/DG-Net target-pathway rows and are excluded from the primary 144-drug complete-feature cohort (37,732 measured pairs; 73.9% matrix density); within CCLE, 1 of 24 raw drugs (L-685458) lacks DG-Net features, leaving 23 complete drugs (10,602 pairs; 6 drugs shared with GDSC: Erlotinib, Irinotecan, Lapatinib, Nilotinib, Paclitaxel, Sorafenib). Among 196 curated PID pathways, 9 degenerate/unmapped pathways are absent from PathDSP's 187-column ssGSEA EXP table and recovered via our rebuilt 196-pathway RNA-seq and DiffRank matrices. Missing numeric entries in any input feature block are imputed strictly using training-fold medians."
    )

    doc.add_h2("B. Canonical Biological Identity Crosswalk")
    doc.add_p(
        "Because GDSC (SIDM*) and CCLE (ACH-*) use distinct catalog identifiers for overlapping biological cell lines, we reconciled all 797 source identifiers (319 GDSC + 478 CCLE) against DepMap Model.csv (exact SangerModelID ↔ ModelID linkage), yielding 762 unique reconciled biological cell lines with 35 confirmed cross-study biological overlaps (Fig. 2a). Auditing the 96 CCLE source-ID test cells from the domain-adaptation partition identifies exactly 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs: 705 uncensored <8 μM and 936 left-censored at y ≤ −0.9031), while 6 GDSC-development-exposed lines (137 pairs) are excluded and 16 alias-unresolved lines (356 pairs) are quarantined. All primary CCLE evaluations freeze this strict 74-cell cohort."
    )

    doc.add_figure(
        f2,
        "Fig. 2. (a) Dataset filtering, DepMap canonical cell-line identity reconciliation (797 source IDs → 762 unique biological lines; 74 confirmed disjoint CCLE test cells), and censoring split; (b) Visual schematics of the four drug × cell validation regimes separating pair interpolation from strictly inductive entity-blind and full 3×3 both-blind evaluations.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("C. End-to-End Pipeline Leakage Audit")
    doc.add_p(
        f"To establish full-pipeline independence rather than checking feature scaling alone, we froze all 50 outer-fold manifests (5 repeats × 10 folds, seeds 42–46) plus nested 3-fold inner manifests and logged exact fit indices for every stage: feature z-standardization, fold-local CRISPR top-400 variance gene selection, 32-component PCA, additive bias fitting, Q25/Q75 cutoffs, Cell-EASE response fill, ARD multi-kernel estimation, inner-fold out-of-fold (OOF) generation, and meta-stacker simplex fitting. We then randomly permuted and shifted ONLY the outer-fold test labels by +50.0 log-units and reran the entire end-to-end pipeline deterministically. All {e1['n_passed']}/{e1['n_checks']} automated checks passed with zero fold or fit-index overlap and exact maximum final test-prediction drift = {e1['max_final_prediction_drift']:.2e} across all learners and the inner-OOF meta-stacker. Furthermore, the 9 excluded GDSC drugs (Aux9, verified zero overlap with the 144 evaluated compounds) and Cell-EASE response-fill features are strictly restricted to known-entity pair interpolation and completely disabled in every cold-start and cross-study evaluation. We explicitly disclose that iterative architecture refinement (v3→v8) reused the same 144-drug GDSC cohort, creating potential model-selection optimism addressed in Section VI."
    )

    # IV. METHODOLOGY AND MATHEMATICAL FORMULATION
    doc.add_h1("IV. METHODOLOGY AND MATHEMATICAL FORMULATION")
    doc.add_p(
        "BIOVYRA separates three modeling protocols (Fig. 1) so offline matrix-completion performance, inductive cold-start generalization, and online serving behavior are never conflated."
    )
    doc.add_figure(
        f1,
        "Fig. 1. Simplified BIOVYRA three-protocol architecture strictly separating Tier 1 (offline 5×10-fold pair-interpolation ensemble), the strictly inductive cold-start model (zero response history / zero Aux9), and Tier 2 (online 9 MB serving FNN with censor-aware CCLE adaptation, split-conformal calibration, and SHAP/IG explanations).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("A. Target Representation and Additive Residualization")
    doc.add_p(
        "Let D = 144 drugs and C = 319 cell lines define response matrix Y ∈ ℝ^{D×C} with outer training mask M ∈ {0,1}^{D×C}. Every response is encoded as y_{dc} = −log₁₀(IC50_{dc} in μM). Inside each outer training fold (using M_{dc} = 1 only), we solve for global training mean μ, drug main effects b_d ∈ ℝ^D, and cell main effects b_c ∈ ℝ^C minimizing the L₂-regularized alternating ridge objective:"
    )
    doc.add_equation("min_{b_d, b_c} ∑_{(d,c): M_{dc}=1} (y_{dc} − μ − b_d − b_c)² + λ_b(‖b_d‖₂² + ‖b_c‖₂²),   r_{dc} = (y_{dc} − μ − b_d − b_c)·M_{dc}", "(1)")
    doc.add_p(
        "with λ_b = 5.0 (alternating closed-form updates for 15 iterations), isolating drug–cell interaction residuals r_{dc} from drug potency and baseline cell viability."
    )

    doc.add_h2("B. Unsupervised Biological Enrichment (Inductive Feature Space)")
    doc.add_p(
        "PathDSP's 1,031 base features comprise drug blocks CHEM ∈ ℝ^{D×256} and DG-Net ∈ ℝ^{D×196}, and cell blocks EXP ∈ ℝ^{C×187}, MUT-Net ∈ ℝ^{C×196}, and CNV-Net ∈ ℝ^{C×196}. We augment these with four strictly unsupervised biological blocks computed without target responses: (1) DepMap CRISPR gene-effect matrix X_cr ∈ ℝ^{C×400} (top-400 highest-variance dependency genes selected on training cells) plus a 4-dimensional drug-target matched tensor T_cr ∈ ℝ^{D×C×4} ([min gene effect, target-weighted mean gene effect, max dependency probability, CRISPR coverage flag]); (2) DiffRank within-cell percentile-ranked pathway matrix X_dr ∈ ℝ^{C×196}; (3) rebuilt RNA-seq pathway matrix X_rb ∈ ℝ^{C×196}; and (4) Oncotree cancer-lineage one-hot embeddings X_lin ∈ ℝ^{C×K}. In all cold-start experiments (Section V-C), Inductive BIOVYRA trains CatBoost, XGBoost, a 3-hidden-layer ELU BioMLP (384→192→64→1), and L₂-regularized ridge (λ = 600) strictly on Base-5 + fold-local 48-d PCA of extra biology + T_cr with zero response history."
    )

    doc.add_h2("C. Pair-Interpolation Cell-EASE and ARD Multi-Kernel Covariance")
    doc.add_p(
        "For pair interpolation ONLY, we compute closed-form Cell-EASE collaborative response completion over training residual matrix R_in ∈ ℝ^{D'×C} (where D' = 144 without Aux9, or D' = 153 stacking the 9 disjoint Aux9 training rows):"
    )
    doc.add_equation("P = (R_inᵀ R_in + λ_e I_C)⁻¹,    B_{uv} = −P_{uv} / P_{vv}  (B_{vv} = 0),    R̂_ease = R_in B", "(2)")
    doc.add_p(
        "with λ_e = 3.0. For target drug i, row i itself is excluded to form cell-profile matrix P^{(−i)} ∈ ℝ^{C×(D'−1)}, preventing self-target leakage. On observed training cells obs(i) = {c : M_{ic} = 1} (fallback to additive prediction when |obs(i)| < 12), fold-local ARD feature weights w_m = |corr(P^{(−i)}_{obs,m}, r_{i,obs})|^p / mean(|corr|^p) with exponent p = 3.0 scale columns as P̃_{cm} = √w_m P^{(−i)}_{cm}. Defining Euclidean distances D_E = ‖P̃_u − P̃_v‖₂, L₁ distances D_1 = ‖P̃_u − P̃_v‖₁, and squared distances D_2 = D_E² with fold-local median positive scales s_E = median(D_E > 0), s_1 = median(D_1 > 0), s_2 = median(D_2 > 0), the unnormalized composite multi-kernel matrix is:"
    )
    doc.add_equation("K_Mat(u,v) = (1 + √3 D_E/s_E) exp(−√3 D_E/s_E),   K_tot = 0.35 K_Mat + 0.35 K_Lap + 0.20 K_RBF + 0.30 K_Lin + β K_bio", "(3)")
    doc.add_p(
        "where K_Lap = exp(−D_1/s_1), K_RBF = exp(−D_2/s_2), K_Lin = (P̃ P̃ᵀ)/(D'−1), β = 0.25, and K_bio is the ARD-weighted RBF kernel sum over the biological blocks (weights [0.18, 0.12, 0.10, 0.22, 0.16, 0.14, 0.08] across EXP, MUT, CNV, CRISPR, DiffRank, Rebuilt RNA, and Lineage, blended 0.88/0.12 with the Target-CRISPR RBF kernel when ≥20 cells carry target coverage). Because kernel scale is absorbed into the per-drug ridge grid α ∈ {0.005, 0.015, 0.04, 0.1, 0.25, 0.6, 1.5, 4.0}, unnormalized weights produce identical optimal LOO-BMA predictions to unit-sum weights. Six kernel specifications feed LOO-BMA kernel ridge, Huber-IRLS (δ = 0.15, 8 iterations), and precomputed-kernel ε-SVR (ε = 0.04)."
    )

    doc.add_h2("D. Ensemble Streams and L₂-Regularized Hierarchical Stacking")
    doc.add_p(
        "Tier 1 combines the ARD multi-kernel and Cell-EASE learners with SWA-averaged neural encoders (DiffBiAxialEASENet, GatedPathDAE, PASO-DeepCCDS Net, PathDSP Author FNN) and residual tree boosters (XGBoost [21], CatBoost [22], GBDT). Inner-fold OOF prediction streams X_meta ∈ ℝ^{N_tr×M} are combined inside each outer training partition via an empirical-Bayes-inspired L₂-regularized hierarchical simplex stacker (we describe this strictly as L₂ shrinkage toward a global simplex rather than claiming a formal marginal-likelihood Bayesian derivation). First, global simplex weights w_g ∈ Δ^{M−1} minimize hybrid loss L_hyb(ŷ, y) = (1 − γ) MSE + γ MAE (γ = 0.35). Next, drug-level weights w_d (if n_d ≥ 25, else fallback w_g) and cell-level weights w_c (if n_c ≥ 20, else fallback w_g) solve:"
    )
    doc.add_equation("w_d = argmin_{w ∈ Δ} [ L_hyb(X_d w, y_d) + λ_d ‖w − w_g‖₂² ],    ŷ_{dc} = 0.65 (x_{dc}ᵀ w_d) + 0.35 (x_{dc}ᵀ w_c)", "(4)")
    doc.add_p(
        "with λ_d = 0.20 and λ_c = 0.45, tuned exclusively inside outer training partitions."
    )

    doc.add_h2("E. Censor-Aware Left-Censored Tobit Adaptation and Split-Conformal Calibration")
    doc.add_p(
        "To model CCLE's verified 8 μM assay ceiling (left-censored at c = −log₁₀(8) = −0.9031 on y = −log₁₀(IC50)) without misinterpreting capped values as true latent IC50s, we augment the source-calibrated PathDSP FNN (per-source median/IQR pathway scaling and train-only per-drug target z-scaling z_{dc}^{(s)} = (y_{dc} − μ_d^{(s)}) / σ_d^{(s)}) with a learned residual scale parameter σ > 0 and minimize the exact Gaussian Tobit left-censored negative log-likelihood:"
    )
    doc.add_equation("ℓ_Tobit(z_i, μ_i, σ) = (1 − I_i)[ ½((z_i − μ_i)/σ)² + log σ + ½log(2π) ] − I_i log Φ((c_i − μ_i)/σ)", "(5)")
    doc.add_p(
        "where I_i = 𝟙[y_i ≤ −0.9031 + 10⁻³] flags left-censored observations, c_i = (c − μ_{d(i)}^{(C)}) / σ_{d(i)}^{(C)} is the standardized ceiling, and Φ(·) is the standard normal CDF. Joint 50/50 adaptation combines GDSC uncensored Gaussian NLL and CCLE Tobit NLL with equal batch weights (0.50/0.50), using train-only development splits for early stopping."
    )
    doc.add_p(
        "For finite-sample uncertainty calibration, we construct mutually disjoint cell-grouped Train (60%, 191 cells), Calibration (20%, 64 cells), and Test (20%, 64 cells) partitions, freeze a single network trained strictly on Train cells, and compute nonconformity scores s_i = |y_i − μ_i| (constant) or s_i = |y_i − μ_i| / (σ_i + ε) (MC-normalized, ε = 0.02) on D_cal. At nominal level 1 − α ∈ {0.80, 0.90, 0.95}, the finite-sample conformal quantile uses exact rank k_α = min(n_cal, ⌈(n_cal + 1)(1 − α)⌉):"
    )
    doc.add_equation("q̂_α = s_{(k_α)},    C_α(x) = [ μ(x) − q̂_α·w(x),  μ(x) + q̂_α·w(x) ]", "(6)")
    doc.add_p(
        "with w(x) = 1 (constant) or w(x) = σ(x) + ε (MC-normalized). Under cell-level exchangeability, C_α(x) targets nominal marginal coverage without guaranteeing exact empirical equality on finite grouped test sets; we therefore report empirical coverage alongside cell-grouped bootstrap 95% confidence intervals and interval widths."
    )

    # V. EXPERIMENTAL RESULTS
    doc.add_h1("V. EXPERIMENTAL RESULTS")

    doc.add_h2("A. Matched 5×10-Fold GDSC Benchmark and Matrix Sparsity Robustness (RQ1)")
    doc.add_p(
        "Table II and Fig. 3 report all 12 comparators evaluated on the EXACT SAME 5×10-fold outer partitions (50 folds, seeds 42–46, 37,732 pairs), strictly separating single-repeat mean ± SD from matched 5-repeat bagged OOF consensus and recording compute cost alongside accuracy. Under matched 5-repeat bagging, Drug Mean achieves RMSE 0.6575 (within-drug centered R² = −0.0084), Additive Drug+Cell reaches 0.5080 (within-drug R² = 0.3980), Inductive KRR improves from 0.4707 (Base-5) to 0.4595 (Enriched Bio; ΔRMSE = −0.0111, Holm p = 0.015), and CatBoost improves from 0.4635 (Base-5) to 0.4599 (Enriched Bio; Δ = −0.0035, Holm p = 0.015). XGBoost (Base-5) reaches 0.4489, CPU-matched PathDSP FNN (16-epoch OneCycleLR) reaches 0.3977 (single-repeat 0.4097 ± 0.0011; archived GPU 150-epoch Repeat-1 PathDSP Author FNN: 0.3780), and Biased ALS MF (r = 20) reaches 0.3847 (within-drug R² = 0.6550). Notably, a single-model ARD Multi-Kernel learner without Aux9 reaches 0.3516 in only 198 s across all 50 CPU folds (15× faster than the full ensemble), while adding Aux9 improves it to 0.3489 (Δ = −0.0027, Holm p = 0.015). Full 5×-bagged BIOVYRA v7 (No Aux9) achieves 0.3423 (single-repeat 0.3482 ± 0.0006; within-drug R² = 0.7269) and BIOVYRA v8 (+Aux9) achieves 0.3412 (MAE 0.2515, R² 0.9196, within-drug R² 0.7285, median per-drug Pearson r = 0.8490), significantly outperforming every baseline after Holm adjustment across all 15 planned two-way drug × cell cluster bootstrap tests (B = 2,000; all p_holm ≤ 0.020)."
    )

    # Table II: Matched 5x10-fold repeated baselines
    t2_order = [
        ("drug_mean", "Drug Mean", "None"),
        ("additive_drug_cell_ridge", "Additive Drug+Cell Ridge", "Main Effects"),
        ("ridge_1031", "Ridge (Base-5, 1,031)", "None"),
        ("krr_inductive_base5", "Inductive Bio KRR (Base-5)", "None"),
        ("krr_inductive_enriched", "Inductive Bio KRR (Enriched)", "None"),
        ("catboost_1031", "CatBoost (Base-5, 1,031)", "None"),
        ("catboost_enriched", "CatBoost (Enriched Bio)", "None"),
        ("xgboost_1031", "XGBoost (Base-5, 1,031)", "None"),
        ("pathdsp_fnn_1031", "PathDSP FNN (CPU 16-ep)*", "None"),
        ("biased_als_mf_r20", "Biased ALS MF (r = 20)", "144-Drug Hist."),
        ("ard_multikernel_no_aux9", "ARD Multi-Kernel (No Aux9)", "144-Drug Hist."),
        ("ard_multikernel_with_aux9", "ARD Multi-Kernel (+Aux9)", "144+Aux9 Hist."),
        ("biovyra_v7_5xbag_no_aux9", "BIOVYRA v7 (No Aux9)", "144-Drug Hist."),
        ("biovyra_v8_5xbag_with_aux9", "BIOVYRA v8 (+Aux9)", "144+Aux9 Hist."),
    ]
    t2_rows = [
        ["Historical PathDSP [1]†", "Published 153-drug", "0.35±0.02", "—", "0.24±0.02", "0.92", "—", "—", "Ref. only†"],
        ["GPU PathDSP FNN (Rep-1)*", "None (GPU 150-ep)", "0.3780", "—", "0.2783", "0.9014", "—", "0.9494", "Rep-1 GPU"],
    ]
    for m, lbl, hist in t2_order:
        r = e2.loc[m]
        sr_str = f"{r['single_rep_rmse_mean']:.4f}±{r['single_rep_rmse_sd']:.4f}" if pd.notna(r["single_rep_rmse_mean"]) else "—"
        t_str = f"{int(round(r['fit_time_50folds_sec']))} s"
        t2_rows.append([
            lbl, hist, sr_str, f"{r['bag5_rmse']:.4f}", f"{r['bag5_mae']:.4f}",
            f"{r['bag5_r2']:.4f}", f"{r['bag5_within_drug_r2']:.4f}", f"{r['bag5_pcc']:.4f}", t_str,
        ])
    doc.add_table(
        "TABLE II. MATCHED 5×10-FOLD GDSC BENCHMARK (N = 37,732 PAIRS, 50 OUTER FOLDS): SINGLE-REPEAT VS. 5×-BAGGED OOF",
        ["Model", "History Access", "1-Rep RMSE (Mean±SD)", "5×Bag RMSE", "5×Bag MAE", "5×Bag R²", "Within-Drug R²", "5×Bag PCC", "50-Fold Time"],
        t2_rows,
        note="*Matched CPU PathDSP FNN ran 16-epoch OneCycleLR across all 50 folds; GPU 150-epoch Repeat-1 PathDSP Author FNN (0.3780) is shown for high-budget reference. †Published PathDSP [1] evaluated 153 drugs (non-matched). Online Tier-2 Serving FNN (separate 80/20 holdout): RMSE 0.4197, MAE 0.3097, R² 0.8800. All 15 paired cluster bootstrap tests vs. v8 satisfy Holm-adjusted p ≤ 0.020.",
        font_half_pt=11,
        col_widths_twips=[1980, 1180, 1400, 900, 860, 820, 1080, 860, 1360],
        full_width=True,
        highlight_tags=("BIOVYRA v7", "BIOVYRA v8", "ARD Multi-Kernel (No Aux9)"),
    )
    doc.add_figure(
        f3,
        "Fig. 3. (a) Matched 5×10-fold GDSC OOF RMSE across 13 models (bars: 5-repeat bagged consensus; black diamonds: single-repeat mean across seeds 42–46; dashed red band: non-matched historical 153-drug PathDSP [1]); (b) Within-drug mean-centered R² and median per-drug Pearson r across 138 drugs (n ≥ 10), confirming strong cell differentiation beyond drug potency.",
        width_inches=6.8,
        full_width=True,
    )

    # Matrix Sparsity Robustness (E3)
    def _e3v(mode, frac, mod):
        s = e3[(e3["missingness_mode"] == mode) & (np.isclose(e3["train_keep_frac"], frac)) & (e3["model"] == mod)].iloc[0]
        return float(s["rmse_mean"]), float(s["observed_matrix_density"])

    r25_add, d25 = _e3v("random_thinning", 0.25, "additive_drug_cell")
    r25_als, _ = _e3v("random_thinning", 0.25, "biased_als_mf")
    r25_144, _ = _e3v("random_thinning", 0.25, "ard_multikernel_no_aux9")
    r25_153, _ = _e3v("random_thinning", 0.25, "ard_multikernel_with_aux9")
    b25_add, _ = _e3v("block_thinning", 0.25, "additive_drug_cell")
    b25_als, _ = _e3v("block_thinning", 0.25, "biased_als_mf")
    b25_144, _ = _e3v("block_thinning", 0.25, "ard_multikernel_no_aux9")
    b25_153, _ = _e3v("block_thinning", 0.25, "ard_multikernel_with_aux9")

    doc.add_p(
        f"To test whether interpolation gains collapse on sparser screening matrices, Fig. 4 holds outer test pairs fixed while thinning ONLY training entries from 100% (73.9% observed density) down to 25% ({100*d25:.1f}% density) across two seeds under both random pair thinning and structured 8×8 drug-by-cell block thinning (rebuilding Cell-EASE strictly from each reduced matrix). Under 25% random thinning, Biased ALS degrades sharply to RMSE {r25_als:.4f} (approaching Additive {r25_add:.4f}), whereas ARD Multi-Kernel without Aux9 remains {r25_144:.4f} (−0.0204 vs. ALS) and ARD with Aux9 reaches {r25_153:.4f}—showing the Aux9 benefit grows 3.6× from −0.0028 at 73.9% density to −0.0100 at 18.5% density. Under 25% block thinning (mean active fallbacks documented in archive), ALS ({b25_als:.4f}) matches Additive ({b25_add:.4f}), while ARD without Aux9 ({b25_144:.4f}) and with Aux9 ({b25_153:.4f}) retain a consistent ~0.023–0.031 RMSE advantage."
    )
    doc.add_figure(
        f4,
        "Fig. 4. Matrix sparsity stress test holding Repeat-1 10-fold test pairs fixed (N = 37,732) while subsampling training observations at 100%, 75%, 50%, and 25% across two seeds (42, 43) under (a) random thinning and (b) structured 8×8 drug × cell block thinning. Error bars indicate ±1 SD across seeds.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("B. Controlled Leave-One-Block-Out, Kernel, and Attention Ablations (RQ2)")
    doc.add_p(
        "Table III and Fig. 5 evaluate controlled leave-one-block-out (LOBO), single-kernel, and attention ablations holding folds (Repeat-1 10-fold CV, seed 42), learner family, and training budgets strictly identical. In the pure inductive biological KRR (Full Ref = 0.4634, zero response history), removing Oncotree lineage (+0.00230, p = 0.017) or DiffRank (+0.00150, p = 0.012) significantly worsens RMSE, whereas removing CRISPR+Target-CRISPR yields a borderline positive increase (+0.00174, 95% CI [−0.00036, +0.00393], p = 0.117) and removing rebuilt RNA-seq alone (+0.00017, p = 0.664) is largely absorbed by correlated EXP and DiffRank features. In interpolation ARD Multi-Kernel (Full Ref = 0.3589, no Aux9), removing ALL enriched biological views (Base-5 only) significantly degrades RMSE by +0.00282 (p < 0.001), with significant individual LOBO drops for Lineage (+0.00057, p = 0.025), DiffRank (+0.00049, p = 0.005), and Rebuilt RNA (+0.00028, p = 0.043), while dropping CRISPR alone (+0.00020, p = 0.537) is statistically inconclusive once correlated omics and response history are present. Conversely, multi-kernel covariance decisively beats EVERY individual kernel under identical enriched biology (all p < 0.001): Matérn-3/2 only degrades by +0.0040, Laplace by +0.0048, Linear by +0.0058, and RBF by +0.0086. Finally, comparing matched Bi-Axial Attention architectures on identical folds and budgets shows Differential Attention (RMSE 0.4168) achieves a modest numerical reduction over Standard Multi-Head Attention (0.4194), but the paired two-way cluster CI spans zero (Δ = −0.0026 [−0.0083, +0.0033], p = 0.378) and is therefore reported as statistically inconclusive."
    )

    t3_keys = [
        "ind_full_ref", "ind_drop_lineage", "ind_drop_crispr", "ind_drop_diffrank", "ind_drop_rebuilt_rna",
        "int_full_ref", "int_drop_all_enriched", "int_drop_lineage", "int_drop_diffrank", "int_drop_rebuilt_rna", "int_drop_crispr",
        "kern_matern32_only", "kern_laplace_only", "kern_linear_only", "kern_rbf_only",
        "attn_standard_mha", "attn_differential_mha",
    ]
    t3_rows = []
    for k in t3_keys:
        r = e4.loc[k]
        ci_s = "Reference" if k == r["reference_id"] else f"{r['delta_rmse_vs_ref']:+.4f} [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}]"
        p_s = "—" if k == r["reference_id"] else (f"{r['p_twoway_boot']:.3f}" if r["p_twoway_boot"] >= 0.001 else "<0.001")
        t3_rows.append([r["description"], f"{r['mae']:.4f}", f"{r['rmse']:.4f}", f"{r['r2']:.4f}", ci_s, p_s, f"{r['fit_time_sec']:.1f} s"])
    doc.add_table(
        "TABLE III. CONTROLLED LEAVE-ONE-BLOCK-OUT, SINGLE-KERNEL, AND ATTENTION ABLATIONS (IDENTICAL REPEAT-1 10-FOLD CV)",
        ["Controlled Configuration", "MAE (↓)", "RMSE (↓)", "R² (↑)", "Paired ΔRMSE vs. Ref [95% CI]", "Two-Way p", "Fit Time"],
        t3_rows,
        note="Positive ΔRMSE in LOBO/Single-Kernel rows indicates removing that component degrades accuracy; negative ΔRMSE for Differential vs. Standard Attention favors Differential Attention (p = 0.378, statistically inconclusive). All CIs use two-way drug × cell cluster bootstrap (B = 2,000).",
        font_half_pt=11,
        col_widths_twips=[3080, 780, 820, 800, 2660, 1080, 1220],
        full_width=True,
        highlight_tags=("Full Inductive", "Full Interp."),
    )
    doc.add_figure(
        f5,
        "Fig. 5. Controlled ablation paired ΔRMSE with two-way drug × cell cluster bootstrap 95% CIs (B = 2,000) on Repeat-1 10-fold GDSC (N = 37,732): (a) Leave-one-block-out feature ablations (Inductive & Interpolation); (b) Single-kernel vs. multi-kernel covariance (all p < 0.001) and Differential vs. Standard Bi-Axial Attention (p = 0.378, inconclusive).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("C. Repeated Strict Inductive Cold-Start Evaluation (RQ3)")
    doc.add_p(
        "Disabling Cell-EASE, Aux9, and all response-history features (verified 0 entity overlap across every fold), Table IV and Fig. 6 evaluate four models across seven strictly inductive regimes covering all 37,732 GDSC pairs: 3-repeat Cell-Blind (seeds 42–44), deterministic Cancer-Lineage-Blind, 3-repeat Drug-Blind, a full 3×3 Both-Blind grid covering all nine drug-fold × cell-fold intersections (37,732 pairs; zero shared drugs and zero shared cells), and Morgan/CHEM Jaccard Chemical-Cluster splits (3-repeat t = 0.50 with 133 clusters, plus threshold sensitivity at t = 0.30 [141 clusters] and t = 0.70 [76 coarse clusters]; accurately termed chemical-cluster splits because SMILES strings for Bemis–Murcko scaffolds are absent from PathDSP's 256-bit fingerprints). Inductive BIOVYRA significantly outperforms Entity Mean, PathDSP FNN, and CatBoost on Cell-Blind (0.5767 ± 0.0014 vs. 0.6260 FNN / 0.5930 CatBoost; all p ≤ 0.001), Lineage-Blind (0.5938 vs. 0.6555 / 0.6043; all p ≤ 0.005), and Chemical-Cluster t = 0.50 (1.0985 ± 0.0201 vs. 1.2034 / 1.1405; all p ≤ 0.030). On the full 3×3 Both-Blind grid (1.1235, R² = 0.1290) and Drug-Blind (1.0910 ± 0.0274, R² = 0.1782), Inductive BIOVYRA remains lowest in RMSE and beats CatBoost significantly (p ≤ 0.007), though paired gains over FNN are statistically inconclusive under two-way clustering (p = 0.147–0.278). Candidly, novel-compound R² remains modest (0.129–0.188) across all models, confirming that 144 compounds span too narrow a chemical space for accurate zero-shot potency prediction from 256-bit fingerprints alone."
    )

    t4_regs = [
        ("cell_blind_3rep", "Cell-Blind (3 Rep, 37,732)"),
        ("cancer_lineage_blind_fixed", "Lineage-Blind (Fixed, 37,732)"),
        ("drug_blind_3rep", "Drug-Blind (3 Rep, 37,732)"),
        ("both_blind_3x3_full_grid", "Both-Blind 3×3 Grid (37,732)"),
        ("chemical_cluster_t050_3rep_k133", "Chem-Cluster t=0.50 (3 Rep, k=133)"),
        ("chemical_cluster_t030_sens_k141", "Chem-Cluster t=0.30 Sens. (k=141)"),
        ("chemical_cluster_t070_sens_k76", "Chem-Cluster t=0.70 Sens. (k=76)"),
    ]
    t4_rows = []
    for rk, rlbl in t4_regs:
        def _cs(m):
            r = e5[(e5["regime"] == rk) & (e5["model"] == m)].iloc[0]
            return f"{r['rmse_mean']:.4f}±{r['rmse_sd']:.4f}" if r["n_repeats"] > 1 else f"{r['rmse_mean']:.4f}"
        rb = e5[(e5["regime"] == rk) & (e5["model"] == "inductive_biovyra_enriched")].iloc[0]
        p_fnn = float(e5_ci[(e5_ci["regime"] == rk) & (e5_ci["model_b"] == "pathdsp_fnn_1031")]["p_raw"].iloc[0])
        p_cb = float(e5_ci[(e5_ci["regime"] == rk) & (e5_ci["model_b"] == "catboost_pathdsp_1031")]["p_raw"].iloc[0])
        t4_rows.append([
            rlbl, _cs("entity_mean_baseline"), _cs("pathdsp_fnn_1031"), _cs("catboost_pathdsp_1031"),
            _cs("inductive_biovyra_enriched"), f"{rb['r2_mean']:.4f}", f"{p_fnn:.3f} / {p_cb:.3f}",
        ])
    doc.add_table(
        "TABLE IV. REPEATED STRICT INDUCTIVE COLD-START GENERALIZATION (ZERO CELL-EASE, ZERO AUX9, ZERO RESPONSE HISTORY)",
        ["Cold-Start Regime (All 37,732 Pairs)", "Entity Mean RMSE", "PathDSP FNN RMSE", "CatBoost RMSE", "Inductive BIOVYRA RMSE", "BIOVYRA R²", "p (vs FNN / CB)"],
        t4_rows,
        note="Mean ± SD across 3 random group-split seeds (42–44) where grouping permits; Lineage-Blind uses deterministic Oncotree groups; Both-Blind evaluates all 3×3 = 9 drug × cell holdout intersections. Two-way cluster bootstrap p-values compare Inductive BIOVYRA against PathDSP FNN and CatBoost.",
        font_half_pt=11,
        col_widths_twips=[2420, 1300, 1360, 1360, 1540, 1020, 1440],
        full_width=True,
        highlight_tags=(),
    )
    doc.add_figure(
        f6,
        "Fig. 6. Repeated strict inductive cold-start evaluation (zero Aux9 / zero response history; all 37,732 pairs per regime): (a) Held-out RMSE (±1 SD across 3 repeats where applicable); (b) Held-out R², highlighting strong unseen-cell/lineage transfer (0.76–0.77) alongside candidly modest unseen-compound R² (0.13–0.19).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("D. Censor-Aware GDSC→CCLE Adaptation on 74 Disjoint Cell Lines (RQ4)")
    doc.add_p(
        "Table V and Fig. 7 compare nine transfer strategies on the identical frozen cohort of 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs: 705 uncensored <8 μM and 936 left-censored at y ≤ −0.9031), separating uncensored RMSE, cap-aligned recorded-scale RMSE (max(ŷ, −0.9031) vs. y), left-censoring discrimination AUROC, Gaussian Tobit NLL, shared-6 vs. CCLE-novel-17 drug RMSE, and GDSC source retention. Zero-shot GDSC transfer degrades severely (uncensored RMSE 1.2762, cap-aligned RMSE 0.7235, censoring AUROC 0.6883), confirming that supervised target-domain adaptation is essential when cross-study scales and ceilings shift. Crucially, comparing Left-Censored Gaussian Tobit likelihood against standard MSE reveals a clean methodological trade-off: Tobit training improves detection of censored 8 μM resistant pairs across every strategy—raising censoring AUROC from 0.8399→0.8706 (CCLE-Only), 0.8407→0.8663 (Fine-Tuned), and 0.8407→0.8590 (Joint 50/50)—and yields the lowest overall cap-aligned RMSE under CCLE-Only Tobit (0.4147). Conversely, because Tobit pushes latent resistant predictions below −0.9031 rather than regressing toward the cap, standard MSE achieves lower raw uncensored RMSE (Fine-Tuned MSE 0.5199, Joint 50/50 MSE 0.5263 vs. Tobit 0.5767–0.6098; paired ΔUncRMSE = +0.0518, p = 0.002). Paired two-way cluster bootstrap tests between Joint 50/50 and CCLE-Only or Fine-Tuned models are statistically inconclusive on CCLE test error (all p = 0.47–0.92), so we do NOT claim joint training beats target-only adaptation on CCLE alone; its practical advantage is maintaining a single unified model with stronger GDSC source retention (0.5978 vs. 0.6475 CCLE-Only MSE and 0.7879 CCLE-Only Tobit)."
    )

    t5_order = [
        "Zero-Shot GDSC FNN",
        "CCLE Per-Drug Train Mean",
        "Naive Pooled FNN (MSE)",
        "CCLE-Only FNN (MSE)",
        "CCLE-Only FNN (Tobit Left-Censored)",
        "GDSC Fine-Tuned FNN (MSE)",
        "GDSC Fine-Tuned FNN (Tobit Left-Censored)",
        "Joint Calibrated 50/50 (MSE)",
        "Joint Calibrated 50/50 (Tobit Left-Censored)",
    ]
    t5_rows = []
    for m in t5_order:
        r = e7.loc[m]
        t5_rows.append([
            m.replace(" (Tobit Left-Censored)", " (Tobit)"),
            f"{r['uncensored_rmse']:.4f}", f"{r['cap_aligned_all1641_rmse']:.4f}", f"{r['cap_aligned_all1641_r2']:.4f}",
            f"{r['censor_auroc']:.4f}", f"{r['tobit_nll_all1641']:.4f}",
            f"{r['shared6_cap_rmse']:.3f} / {r['novel17_cap_rmse']:.3f}", f"{r['gdsc_source_retention_rmse']:.4f}",
        ])
    doc.add_table(
        "TABLE V. CENSOR-AWARE TOBIT VS. MSE GDSC→CCLE ADAPTATION ON FROZEN 74 DISJOINT CCLE CELLS (N = 1,641; 705 UNCENSORED / 936 CAPPED)",
        ["Transfer Method", "Unc. RMSE (705)", "Cap RMSE (1,641)", "Cap R²", "Censor AUROC", "Tobit NLL", "Shared-6 / Novel-17", "GDSC Ret. RMSE"],
        t5_rows,
        note="Cap-aligned RMSE applies max(ŷ, −0.9031) matching CCLE's measurable floor without inferring latent IC50 beyond 8 μM. Paired two-way cluster CIs confirm all adapted methods beat Zero-Shot (p = 0.001), whereas Joint 50/50 vs. CCLE-Only/Fine-Tuned RMSE differences are statistically inconclusive (p = 0.47–0.92).",
        font_half_pt=11,
        col_widths_twips=[2440, 1100, 1140, 820, 1080, 960, 1520, 1380],
        full_width=True,
        highlight_tags=("Joint Calibrated 50/50", "CCLE-Only FNN (Tobit)"),
    )
    doc.add_figure(
        f7,
        "Fig. 7. Censor-aware GDSC→CCLE transfer on the frozen 74 confirmed biologically disjoint CCLE test cells (1,641 pairs; 57.0% left-censored at y ≤ −0.9031): (a) Cap-aligned recorded-scale RMSE vs. uncensored RMSE (<8 μM, n = 705); (b) Left-censoring discrimination AUROC showing consistent gains from Gaussian Tobit training.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("E. Clean Cell-Disjoint Conformal Calibration and Abstention (RQ5)")
    doc.add_p(
        "Table VI and Fig. 8 report leakage-free split-conformal calibration where a single fresh PathDSP FNN is trained exclusively on 191 Train cells (zero tuning on Calibration or Test) and evaluated across 64 Calibration cells (7,475 pairs) and 64 untouched Test cells (7,813 pairs), alongside cell-disjoint 50/50 calibration of offline BIOVYRA v8 OOF (18,643 test pairs). Raw 30-pass MC Dropout severely undercovers held-out targets (37.8%, 47.6%, and 55.2% empirical coverage at 80%, 90%, and 95% nominal levels). Disjoint constant split-conformal calibration lifts empirical coverage to 78.0% [74.8%, 81.0%], 88.7% [86.0%, 90.7%], and 94.1% [92.5%, 95.4%]—every cell-grouped 95% CI spanning the nominal target—with mean widths 1.40, 1.91, and 2.39 log-units, while MC-normalized conformal achieves slightly tighter median widths (1.37, 1.86, 2.32) with comparable coverage (77.7%, 87.9%, 93.8%). Offline BIOVYRA v8 achieves 81.4%, 91.1%, and 95.6% coverage at substantially narrower widths (0.80, 1.10, 1.40). Under selective prediction (Fig. 8b), abstaining on the 50% highest-uncertainty predictions lowers RMSE monotonically from 0.6209→0.5636 (Clean FNN) and 0.3323→0.2974 (Offline v8), decisively outperforming the 50-draw random-retention controls (flat at 0.6213 ± 0.0081 and 0.3321 ± 0.0024)."
    )

    t6_rows = []
    for r in e6_cov.itertuples(index=False):
        if r.method == "Split_Conformal_EnsSD_Normalized":
            continue
        mlab = "Clean Disjoint FNN" if "FNN" in r.model else "Offline BIOVYRA v8"
        meth = r.method.replace("Raw_MC_Dropout_Normal", "Raw 30-Pass MC").replace("Split_Conformal_Constant", "Split-Conformal Const.").replace("Split_Conformal_MC_Normalized", "Split-Conformal MC-Norm")
        t6_rows.append([
            f"{mlab} · {meth}", f"{int(round(100*r.nominal_coverage))}%", f"{r.n_cal:,} / {r.n_test:,}",
            f"{100*r.empirical_coverage:.1f}% [{100*r.cov_ci95_lo:.1f}%, {100*r.cov_ci95_hi:.1f}%]",
            f"{r.mean_width:.3f} / {r.median_width:.3f}",
        ])
    doc.add_table(
        "TABLE VI. LEAKAGE-FREE CELL-DISJOINT SPLIT-CONFORMAL COVERAGE (CELL-GROUPED 95% CIs) AND INTERVAL WIDTHS",
        ["Model & Calibration Method", "Nominal", "n_cal / n_test", "Empirical Coverage [95% Cell CI]", "Width (Mean / Median)"],
        t6_rows,
        note="Clean Disjoint FNN uses strictly disjoint 191 Train / 64 Calibration / 64 Test cells with finite-sample rank k_α = ceil((n_cal+1)(1−α)). Offline v8 splits 319 cells 50/50 into disjoint Calibration and Test cells.",
        font_half_pt=11,
        col_widths_twips=[3340, 960, 1460, 2680, 2000],
        full_width=True,
        highlight_tags=("Offline BIOVYRA v8",),
    )
    doc.add_figure(
        f8,
        "Fig. 8. (a) Cell-disjoint split-conformal empirical coverage with cell-grouped bootstrap 95% CIs (B = 2,000) across 80%, 90%, and 95% nominal levels; (b) Selective prediction risk–coverage curves compared directly against 50-draw random-retention controls (dashed lines with ±1 SD bands).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("F. Retrospective Biomarker Controls and Explanation Fidelity (RQ5)")
    doc.add_p(
        "Because CRISPR gene-effect features enter Tier 1 as inputs, positive biomarker–prediction associations in the full model cannot alone establish independent biological validation. Table VII and Fig. 9a therefore conduct retrospective mechanistic concordance controls across four locked drug–pathway cohorts (Trametinib/MAPK, Afatinib/EGFR-ERBB2, Navitoclax/BCL2-BCL2L1, AZD4547/FGFR1–3), comparing Measured GDSC sensitivity against Full BIOVYRA v8, a refitted 10-fold No-CRISPR Model (all 400 CRISPR drivers and the 4d Target-CRISPR tensor removed), and the Additive Drug+Cell baseline, alongside cancer-lineage-adjusted OLS contrasts, 1,000-permutation shuffled dependency nulls, and an unrelated six-gene olfactory receptor negative-control set (OR10A2/A3/A4/A5/A7/AD1)."
    )
    doc.add_p(
        "Three clear scientific findings emerge. First, Additive Drug+Cell collapses to null across all four cohorts (BH q = 0.887–1.000), and all 12 unrelated olfactory-receptor negative-control tests across Measured, Full v8, and No-CRISPR are null (BH q = 0.318–0.929). Second, the refitted No-CRISPR model still recovers concordant sensitivity gains across all four cohorts—significantly on Afatinib (+0.559, q = 4.7×10⁻⁵) and Trametinib (+0.454, q = 0.0116) and directionally on Navitoclax (+0.349, perm p = 0.042, BH q = 0.074) and AZD4547 (+0.231, perm p = 0.056, BH q = 0.076)—confirming that concordance is not purely circular CRISPR memorization, while adding CRISPR inputs sharpens separation on Navitoclax (+0.400, q = 0.015) and AZD4547 (+0.341, q = 0.034). Third, controlling for Oncotree lineage fixed effects confirms robust lineage-independent concordance on Afatinib (Measured +0.591, Full v8 +0.519, No-CRISPR +0.462; all CIs > 0) and Navitoclax (Measured +0.533, Full v8 +0.340), whereas Trametinib's MAPK contrast attenuates toward zero after lineage adjustment in BOTH Measured (+0.029) and Predicted (−0.057) responses due to tissue-lineage confounding in GDSC. These associations are strictly observational and non-causal. Separately, for the evaluated online Tier-2 serving FNN (N = 200 stratified test pairs), 32-step Integrated Gradients achieves mean completeness error 0.0068, multi-baseline median Spearman 0.928, top-10 masking fidelity 7.35× random masking (p = 2.9×10⁻³³), and collapses to −0.0106 under full-network weight randomization [26]."
    )

    t7_rows = []
    for cid, drug, lbl in (
        ("Trametinib_MAPK", "Trametinib", "Trametinib / MAPK (102/53)"),
        ("Afatinib_EGFR_ERBB2", "Afatinib", "Afatinib / EGFR-ERBB2 (56/103)"),
        ("Navitoclax_BCL2_BCL2L1", "Navitoclax", "Navitoclax / BCL2-XL (135/17)"),
        ("AZD4547_FGFR1_3", "AZD4547", "AZD4547 / FGFR1–3 (17/136)"),
    ):
        def _b(m):
            return e8_bio[(e8_bio["cohort"] == cid) & (e8_bio["model"] == m)].iloc[0]
        bm, bv, bn, ba = _b("Measured_GDSC"), _b("Full_BIOVYRA_v8"), _b("No_CRISPR_Refit_Model"), _b("Additive_Drug_Cell")
        nq = float(e8_neg[(e8_neg["cohort"] == cid) & (e8_neg["model"] == "Full_BIOVYRA_v8")]["neg_ctrl_bh_q"].iloc[0])
        t7_rows.append([
            lbl,
            f"+{bm['unadj_delta']:.3f} (q={bm['bh_fdr_q']:.3g})",
            f"+{bv['unadj_delta']:.3f} (q={bv['bh_fdr_q']:.3g})",
            f"+{bn['unadj_delta']:.3f} (q={bn['bh_fdr_q']:.3g})",
            f"{ba['unadj_delta']:+.3f} (q={ba['bh_fdr_q']:.2f})",
            f"{bv['lineage_adj_delta']:+.3f} [{bv['lineage_adj_ci95_lo']:+.2f},{bv['lineage_adj_ci95_hi']:+.2f}]",
            f"q={nq:.3f}",
        ])
    doc.add_table(
        "TABLE VII. RETROSPECTIVE BIOMARKER CONCORDANCE CONTROLS: FULL v8 VS. NO-CRISPR REFIT, ADDITIVE, LINEAGE OLS, & NEGATIVE CONTROLS",
        ["Cohort (n+ / n−)", "Measured GDSC Δ", "Full BIOVYRA v8 Δ", "No-CRISPR Refit Δ", "Additive Control Δ", "v8 Lineage-Adj. Δ [95% CI]", "Olfactory Neg. Ctrl"],
        t7_rows,
        note="Retrospective mechanistic concordance analyses (not pre-registered or independent biological validation; associations are non-causal). BH-FDR applied across the four cohorts per model; all 12 unrelated olfactory-receptor negative-control tests are non-significant (q = 0.318–0.929).",
        font_half_pt=11,
        col_widths_twips=[1840, 1440, 1460, 1460, 1340, 1980, 920],
        full_width=True,
        highlight_tags=(),
    )

    doc.add_h2("G. Fair Tie-Aware In Silico Prioritization Ranking (RQ5)")
    doc.add_p(
        "Table VIII and Fig. 9b re-evaluate in silico ranking on the matched 5×10-fold OOF predictions using explicit expected tie-breaking for constant per-drug potency scores (20-draw random tie-break average) and strictly non-negative relevance gains rel_i = y_i − min(y) ≥ 0 so NDCG@10 ∈ [0, 1] is mathematically well-defined, with query-level bootstrap 95% CIs (B = 2,000). On within-cell drug ranking (319 cells), even constant drug potency achieves high precision (P@10 = 0.985, NDCG@10 = 0.902) due to large inter-drug potency differences, though BIOVYRA v8 improves NDCG@10 to 0.944 [0.940, 0.949] and Spearman ρ from 0.837→0.912. On the decisive within-drug cell-line prioritization task (131 drugs ≥20 cells, removing inter-drug potency confounding), constant drug potency drops cleanly to random chance under fair tie-breaking (P@10 = 0.252, NDCG@10 = 0.338, Spearman = 0.000), Additive Drug+Cell reaches P@10 = 0.792 / NDCG@10 = 0.616, PathDSP FNN reaches 0.886 / 0.741, Biased ALS reaches 0.898 / 0.769, and BIOVYRA v7/v8 achieve P@10 = 0.936–0.937 [0.916, 0.956], NDCG@10 = 0.815 [0.793, 0.837], and Spearman ρ = 0.821 [0.804, 0.837]."
    )

    sub_r = e8_rk[e8_rk["ranking_task"] == "Per_Drug_CellLine_Prioritization"].set_index("model")
    sub_c = e8_rk[e8_rk["ranking_task"] == "Per_Cell_Drug_Prioritization"].set_index("model")
    t8_rows = []
    for mk, ml in (
        ("constant_drug_potency_tie_fair", "Constant Drug Potency (Tie-Fair)"),
        ("additive_drug_cell_ridge", "Additive Drug+Cell Ridge"),
        ("catboost_1031", "CatBoost (Base-5, 1,031)"),
        ("pathdsp_fnn_1031", "PathDSP FNN (Base-5, 1,031)"),
        ("biased_als_mf_r20", "Biased ALS MF (r = 20)"),
        ("biovyra_v7_5xbag_no_aux9", "BIOVYRA v7 (5×Bag, No Aux9)"),
        ("biovyra_v8_5xbag_with_aux9", "BIOVYRA v8 (5×Bag, +Aux9)"),
    ):
        rd, rc = sub_r.loc[mk], sub_c.loc[mk]
        t8_rows.append([
            ml,
            f"{rd['precision_at_10']:.3f} [{rd['p10_ci95_lo']:.3f},{rd['p10_ci95_hi']:.3f}]",
            f"{rd['ndcg_at_10_nonneg']:.3f} [{rd['ndcg10_ci95_lo']:.3f},{rd['ndcg10_ci95_hi']:.3f}]",
            f"{rd['spearman_tie_fair']:.3f} [{rd['spearman_ci95_lo']:.3f},{rd['spearman_ci95_hi']:.3f}]",
            f"{rc['ndcg_at_10_nonneg']:.3f} / {rc['spearman_tie_fair']:.3f}",
        ])
    doc.add_table(
        "TABLE VIII. FAIR TIE-AWARE IN SILICO PRIORITIZATION WITH NON-NEGATIVE NDCG@10 AND QUERY-BOOTSTRAP 95% CIs",
        ["Model (Matched 5×10-Fold OOF)", "Per-Drug Cell P@10 [95% CI]", "Per-Drug NDCG@10 [95% CI]", "Per-Drug Spearman ρ [95% CI]", "Per-Cell NDCG@10 / ρ"],
        t8_rows,
        note="Per-Drug task evaluates 131 drugs with ≥20 cells (top-25% sensitive cells as hits); Per-Cell task evaluates all 319 cells. Constant predictions use 20-draw expected tie-breaking; NDCG uses strictly non-negative gains rel = y − min(y) ≥ 0.",
        font_half_pt=11,
        col_widths_twips=[2560, 2060, 2060, 2060, 1700],
        full_width=True,
        highlight_tags=("BIOVYRA v7", "BIOVYRA v8"),
    )
    doc.add_figure(
        f9,
        "Fig. 9. (a) Retrospective mechanistic biomarker concordance controls comparing Measured GDSC, Full BIOVYRA v8, refitted No-CRISPR model, and Additive Drug+Cell baseline (error bars: 95% bootstrap CIs); (b) Fair tie-aware within-drug cell-line prioritization across 131 drugs (n ≥ 20 cells) using top-25% Precision@10, non-negative NDCG@10, and tie-fair Spearman ρ.",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_h2("H. Deployed Web Platform and Runtime Summary (Secondary Contribution)")
    w1 = m40["workloads"]["single_pair_inference_1_pair"]
    w10 = m40["workloads"]["batch_10_pairs_inference"]
    w144 = m40["workloads"]["full_144_drug_single_cell_insilico_screen"]
    doc.add_p(
        f"As a secondary research-accessibility contribution separate from predictive validity, BIOVYRA provides an interactive Streamlit web studio and FastAPI REST service (/v1/predict) backed by 123 automated functional software tests (verifying schema integrity, deterministic API parity, and non-clinical scope labeling). On documented single-process CPU hardware (Windows 11, 16-core Intel x64, PyTorch 2.14.1+cpu), the online Tier-2 serving FNN completes 1 pair in {w1['median_ms']:.1f} ms (p95 {w1['p95_ms']:.1f} ms), 10 pairs in {w10['median_ms']:.1f} ms, and a full 144-drug single-cell in silico prioritization screen in {w144['median_ms']:.1f} ms (~1.03 s), whereas offline Tier-1 50-fold training requires ~198 s for the lean single-model ARD Multi-Kernel learner and ~2,980–3,953 s for the full v7/v8 ensemble."
    )
    doc.add_url_line("Live Platform", LIVE_URL)
    doc.add_url_line("Source Code & Complete Audit Archive", GITHUB_URL)

    # VI. DISCUSSION
    doc.add_h1("VI. DISCUSSION")
    doc.add_p(
        "The expanded audit suite sharpens both the genuine advances and the exact boundaries of BIOVYRA. First, under matched 5×10-fold evaluation across all 12 comparators, BIOVYRA delivers substantial error reductions beyond drug potency and classical DrEval controls (within-drug centered R² rising from 0.3980 Additive and 0.6550 ALS MF to 0.7117 for the single-model ARD Multi-Kernel learner and 0.7285 for BIOVYRA v8; all Holm p ≤ 0.020). Importantly, our efficiency analysis reveals a practical simplification option: the single-model ARD Multi-Kernel learner without Aux9 achieves 0.3516 in just 198 s across all 50 CPU folds—capturing 94% of the error reduction from ALS MF (0.3847) to v8 (0.3412) at 15–20× lower compute cost—while adding Aux9 contributes a modest −0.0011 ensemble gain at 73.9% density that widens 3.6× (−0.0100) under 18.5% matrix sparsity."
    )
    doc.add_p(
        "Second, controlled leave-one-block-out ablations prevent over-attributing gains to individual architectural choices. While multi-kernel covariance (Matérn-3/2 + Laplace + RBF + Linear) consistently outperforms every single kernel (all p < 0.001) and enriched biological blocks significantly improve accuracy jointly (+0.00282 when dropped in interpolation, p < 0.001; DiffRank and Lineage individually significant in both regimes), isolated CRISPR removal inside interpolation (+0.00020, p = 0.537) and Differential vs. Standard Attention (Δ = −0.0026, p = 0.378) are statistically inconclusive under two-way clustering. Similarly, on CCLE transfer, supervised adaptation reduces error dramatically relative to zero-shot transfer (p = 0.001), and left-censored Tobit modeling clearly improves 8 μM censoring discrimination (AUROC 0.859–0.871 vs. 0.840–0.841), yet RMSE differences between joint 50/50 training and target-only or fine-tuned models are statistically inconclusive (p > 0.47). Candidly reporting these null and trade-off outcomes guards against confirmation bias."
    )
    doc.add_p(
        "Third, our repeated inductive cold-start experiments confirm meaningful generalization to unseen cancer cell lines (R² = 0.771) and unseen cancer lineages (R² = 0.757), while highlighting the field-wide bottleneck identified by Xia et al. [4] and DrEval [5]: zero-shot accuracy on novel drugs, chemical clusters, and full 3×3 both-blind intersections remains weak (R² = 0.129–0.188). Likewise, retrospective biomarker controls show that while Afatinib/EGFR-ERBB2 and Navitoclax/BCL2-XL retain strong lineage-independent concordance even when CRISPR inputs are removed, Trametinib/MAPK attenuates under lineage adjustment in both measured and predicted GDSC data—underscoring why observational cell-line biomarker contrasts must never be presented as causal or independent validation. Finally, note that exploratory cross-compound residual correlations examined in an earlier draft were formally retired because distinct sister compounds cannot establish technical assay noise floors."
    )

    doc.add_h2("A. Methodological Limitations and Boundary of Claims")
    doc.add_p(
        "Eight concrete limitations bound our claims: (1) Legacy benchmark & selection optimism—all GDSC development (v3→v8) reused the aligned 144-drug PathDSP cohort rather than full GDSC2, introducing potential model-selection optimism; (2) No untouched independent third cohort—harmonized external validation on CTRP or PRISM (ensuring matched micromolar IC50 rather than raw AUC endpoints) has not yet been executed, so claims are explicitly scoped to matched GDSC benchmarking, internal cold-start generalization, and supervised GDSC→CCLE adaptation; (3) Limited unseen-compound generalization (R² = 0.129–0.188) and fingerprint-based chemical clustering rather than SMILES Bemis–Murcko scaffolds; (4) Strict interpolation scope of Cell-EASE and Aux9; (5) Heavy CCLE left-censoring (57.0% capped at −0.9031) and 16 alias-unresolved CCLE test cells quarantined; (6) Split-conformal calibration relies on cell-level exchangeability and provides finite-sample marginal—not guaranteed exact—empirical coverage; (7) Offline Tier-1 v8 accuracy (RMSE 0.3412) is not yet distilled into the online Tier-2 serving FNN (0.4197); and (8) Cell-line IC50 predictions omit pharmacokinetics, toxicity, tumor microenvironment, and clinical efficacy, and no usability or clinical validation study has been performed."
    )

    # VII. CONCLUSION
    doc.add_h1("VII. CONCLUSION")
    doc.add_p(
        "We presented and audited BIOVYRA across matched 5×10-fold GDSC benchmarking, matrix-sparsity stress testing, controlled leave-one-block-out ablations, repeated strict cold-start splits (including a full 3×3 both-blind grid), censor-aware left-censored Tobit GDSC→CCLE adaptation, cell-disjoint split-conformal calibration, retrospective biomarker controls, and tie-aware ranking. Under verified zero-leakage conditions (0.00e+00 end-to-end test-label corruption drift), non-smooth ARD multi-kernel covariance with unsupervised biological enrichment substantially improves within-drug cell-line discrimination over classical DrEval controls and matched neural/factorization baselines, retains resilience down to 18.5% matrix density, and generalizes effectively to unseen cells and lineages without response history. Left-censored Tobit modeling improves cross-study censoring discrimination on biologically disjoint CCLE lines, and cell-disjoint split-conformal calibration corrects severe raw MC Dropout undercoverage while beating random abstention. Future work will focus on frozen external validation on harmonized GDSC2/PRISM cohorts, 3D molecular graph encoders for unseen chemical scaffolds, censoring-aware ensemble distillation into the online serving network, and prospective experimental prioritization."
    )

    # VIII. DECLARATIONS, REPRODUCIBILITY, AND DISCLOSURES
    doc.add_h1("VIII. DECLARATIONS, REPRODUCIBILITY, AND DISCLOSURES")
    doc.add_p(
        "Data & Code Availability: All code, fold manifests, fit-index audit logs, pair-level out-of-fold predictions, and supplementary SHA-256 provenance digests are archived at " + GITHUB_URL + " (web demo: " + LIVE_URL + "). Upstream datasets remain governed by their respective public academic licenses (PathDSP MIT, Broad DepMap CC-BY-4.0, GDSC/Sanger, MSigDB); only derived audit manifests, code, and checkpoints permitted under upstream terms are redistributed. Ethics Determination: This computational study analyzes exclusively de-identified, publicly available immortalized cancer cell-line datasets and involves no human subjects, patient data, or animal experiments; institutional ethics committee approval is not applicable. Funding & Competing Interests: Completed as an academic undergraduate research project at Keshav Memorial Engineering College without external commercial funding; the authors declare no competing interests. CRediT Authorship Contributions: R. Vaishnavi Naga Sai (Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Data Curation, Visualization, Writing – Original Draft, Writing – Review & Editing); A.V.S. Sharvani (Validation, Investigation, Visualization, Writing – Review & Editing). AI-Assisted Tool Disclosure: Generative AI coding and editing assistants were used during software refactoring, script generation, and language polishing; all experiments were executed directly on local hardware, all reported metrics and statistical tests were verified from exported CSV/JSON outputs without fabrication, and the authors take full responsibility for all scientific content."
    )

    # REFERENCES (32 Verified Citations including DrEval DOI, OmicsDRP DOI, & Kernel MKL Literature)
    doc.add_h1("REFERENCES")
    refs = [
        'Y.-C. Tang and A. Gottlieb, "Explainable drug sensitivity prediction through cancer pathway enrichment," Scientific Reports, vol. 11, art. 3128, 2021, doi: 10.1038/s41598-021-82612-7.',
        'W. Yang et al., "Genomics of Drug Sensitivity in Cancer (GDSC): A resource for therapeutic biomarker discovery in cancer cells," Nucleic Acids Research, vol. 41, no. D1, pp. D955–D961, 2013.',
        'J. Barretina et al., "The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity," Nature, vol. 483, pp. 603–607, 2012.',
        'F. Xia et al., "A cross-study analysis of drug response prediction in cancer cell lines," Briefings in Bioinformatics, vol. 23, no. 1, art. bbab356, Jan. 2022, doi: 10.1093/bib/bbab356.',
        'J. Bernett, P. Iversen, M. Picciani, M. Wilhelm, K. Baum, and M. List, "Critical evaluation of drug response prediction models with DrEval," Nature Communications, vol. 17, no. 1, art. 4238, May 2026, doi: 10.1038/s41467-026-72903-w.',
        'M. Li, Y. Wang, R.-Q. Zheng, X.-H. Shi, Y.-H. Li, F.-X. Wu, and J.-X. Wang, "DeepDSC: A deep learning method to predict drug sensitivity of cancer cell lines," IEEE/ACM Trans. Comput. Biol. Bioinform., vol. 18, no. 2, pp. 575–582, Mar.–Apr. 2021 (Epub 2019), doi: 10.1109/TCBB.2019.2919581.',
        'P. Liu, H. Li, S. Li, and K.-S. Leung, "Improving prediction of phenotypic drug response on cancer cell lines using deep convolutional network," BMC Bioinformatics, vol. 20, art. 408, 2019.',
        'H. Wang et al., "Predict drug sensitivity of cancer cells with pathway activity inference," BMC Medical Genomics, vol. 12, suppl. 1, art. 15, 2019.',
        'L. Liu and J. Ruan, "Network-based pathway enrichment analysis (NetPEA)," BMC Systems Biology, vol. 7, suppl. 4, art. S13, 2013.',
        'S. L. Freshour et al., "Integration of the Drug–Gene Interaction Database (DGIdb 4.0) with open crowdsource efforts," Nucleic Acids Research, vol. 49, no. D1, pp. D1144–D1151, 2021.',
        'D. A. Barbie et al., "Systematic RNA interference reveals that oncogenic KRAS-driven cancers require TBK1," Nature, vol. 462, pp. 108–112, 2009.',
        'C. H. Mermel et al., "GISTIC2.0 facilitates sensitive and confident localization of the targets of focal somatic copy-number alteration in human cancers," Genome Biology, vol. 12, art. R41, 2011.',
        'S. Chawla et al., "Gene expression based inference of cancer drug sensitivity," Nature Communications, vol. 13, art. 5680, 2022, doi: 10.1038/s41467-022-33291-z.',
        'Y. Wu, M. Chen, and Y. Qin, "Anticancer drug response prediction integrating multi-omics pathway-based difference features and multiple deep learning techniques (PASO)," PLOS Computational Biology, vol. 21, no. 4, art. e1012905, 2025, doi: 10.1371/journal.pcbi.1012905.',
        'Y. Wu et al., "DeepCCDS: Interpretable deep learning framework for predicting cancer cell drug sensitivity through characterizing cancer driver signals," Advanced Science, vol. 12, art. e2416958, 2025, doi: 10.1002/advs.202416958.',
        'M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in Proc. 34th Int. Conf. Mach. Learn. (ICML), vol. 70, pp. 3319–3328, 2017.',
        'Y. Ok, M. Cho, S. Yoo, M.-G. Kang, and J. Kim, "Interpretable drug response prediction via integrating cellular multi-omics and drug structures (OmicsDRP)," Computational and Structural Biotechnology Journal, vol. 35, art. 0259, 2026, doi: 10.34133/csbj.0259.',
        'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, pp. 4765–4774, 2017.',
        'A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," Foundations and Trends in Machine Learning, vol. 16, no. 4, pp. 494–591, 2023, doi: 10.1561/2200000101.',
        'P. Izmailov, D. Podoprikhin, T. Garipov, D. Vetrov, and A. G. Wilson, "Averaging weights leads to wider optima and better generalization," in Proc. UAI, 2018.',
        'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD, pp. 785–794, 2016.',
        'L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',
        'Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in Proc. 33rd ICML, vol. 48, pp. 1050–1059, 2016.',
        'A. Tsherniak et al., "Defining a cancer dependency map," Cell, vol. 170, no. 3, pp. 564–576, 2017.',
        'H. Steck, "Embarrassingly shallow autoencoders for sparse data," in Proc. The Web Conference (WWW), pp. 3251–3257, 2019.',
        'J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',
        'J. C. Costello et al., "A community effort to assess and improve drug sensitivity prediction algorithms," Nature Biotechnology, vol. 32, pp. 1202–1212, 2014, doi: 10.1038/nbt.2877.',
        'M. Ammad-ud-din et al., "Drug response prediction by inferring pathway-response associations with kernelized Bayesian matrix factorization," Bioinformatics, vol. 32, no. 17, pp. i455–i463, 2016, doi: 10.1093/bioinformatics/btw433.',
        'J. Tobin, "Estimation of relationships for limited dependent variables," Econometrica, vol. 26, no. 1, pp. 24–36, 1958.',
        'A. C. Cameron, J. B. Gelbach, and D. L. Miller, "Robust inference with multiway clustering," Journal of Business & Economic Statistics, vol. 29, no. 2, pp. 238–249, 2011.',
        'Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," J. R. Stat. Soc. B, vol. 57, no. 1, pp. 289–300, 1995.',
        f'R. Vaishnavi Naga Sai and A. V. S. Sharvani, "BIOVYRA: Source repository, experimental audit manifests, and interactive web platform," GitHub & Streamlit Community Cloud, 2026. [Online]. Available: {GITHUB_URL} and {LIVE_URL}.',
    ]
    for i, r in enumerate(refs, start=1):
        doc.add_reference(i, r)

    doc.save(out_path)
    print(f"[FINAL Q1 PAPER - {tag}] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) with 9 figures & 8 tables.")


if __name__ == "__main__":
    build_all()
