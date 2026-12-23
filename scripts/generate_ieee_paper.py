"""Generate publication-grade 300-DPI IEEE figures and a crisp 10-11 page IDENTRA-style IEEE two-column DOCX paper for BIOVYRA."""
from __future__ import annotations

from pathlib import Path
import struct
import zipfile
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "paper_figures"
OUT_DOCX = ROOT / "docs" / "Biovyra_IEEE_Research_Paper.docx"

LIVE_URL = "https://biovyra.streamlit.app"
GITHUB_URL = "https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction"


def _set_ieee_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })


def _box(ax, x, y, w, h, text, fc, ec, tc="#0f172a", fontsize=8.0, bold=False, lw=1.3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.014,rounding_size=0.024",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", color=tc,
        fontsize=fontsize, fontweight="bold" if bold else "normal",
        linespacing=1.24,
    )


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.3):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=lw, mutation_scale=1.0,
        )
    )


def make_fig1_architecture(out_path: Path) -> None:
    _set_ieee_rc()
    fig, ax = plt.subplots(figsize=(7.6, 8.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.245, 0.980, "Drug Representations", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.text(0.755, 0.980, "Cancer Cell-Line Multi-Omics", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a")

    _box(ax, 0.03, 0.878, 0.43, 0.072, "CHEM: Morgan Fingerprints\n(256 bits, RDKit · PathDSP [1])", "#e7f5e8", "#2e7d32", fontsize=8.0)
    _box(ax, 0.03, 0.770, 0.43, 0.072, "DG-Net: Target + DGIdb + STRING\nNetPEA Enrichment (196 PID · [1])", "#e7f5e8", "#2e7d32", fontsize=8.0)
    _box(ax, 0.54, 0.896, 0.43, 0.054, "EXP: ssGSEA Pathway Scores (187)", "#fef5e4", "#b45309", fontsize=8.0)
    _box(ax, 0.54, 0.822, 0.43, 0.054, "MUT-Net: STRING RWR NetPEA (196)", "#fef5e4", "#b45309", fontsize=8.0)
    _box(ax, 0.54, 0.748, 0.43, 0.054, "CNV-Net: GISTIC NetPEA (196)", "#fef5e4", "#b45309", fontsize=8.0)

    _box(
        ax, 0.03, 0.620, 0.94, 0.092,
        "Complementary Pathway & Driver Extensions (NEW — GDSC/CCLE Aligned)\n"
        "CRISPR Driver Signals (DeepCCDS [24]) · Aligned 196-Pathway Diff & G-Test (PASO [23])\n"
        "Rebuilt RNA-seq ssGSEA (Precily [22]) · DiffRank / PLAGE / Z-Score (Wang et al. [21]) · Aux9 Drugs",
        "#fde8e8", "#b91c1c", fontsize=7.4, bold=True,
    )

    _arrow(ax, 0.245, 0.755, 0.245, 0.725)
    _arrow(ax, 0.755, 0.733, 0.755, 0.725)

    _box(
        ax, 0.05, 0.528, 0.90, 0.058,
        "Fold-Local Z-Score Normalisation & Training-Only Q25/Q75 Extraction (Zero Leakage)",
        "#f1f5f9", "#475569", fontsize=7.8, bold=True,
    )
    _arrow(ax, 0.50, 0.605, 0.50, 0.598)

    _box(
        ax, 0.03, 0.320, 0.45, 0.172,
        "Tier 1: BIOVYRA v8 Ensemble (NEW)\n"
        "5×10-Fold Repeated CV (50 Folds · GDSC)\n"
        "• DiffBiAxialEASENet + GatedPathDAE\n"
        "• PASO-DeepCCDS Net + PathDSP FNN\n"
        "• ARD-DD Matérn-3/2 / Laplace / RBF / SVR\n"
        "• LightGBM-L1 / XGB-L2 / CatBoost + EB\n"
        "RMSE 0.3412 · MSE 0.11645 · R² 0.9196",
        "#dff6f0", "#0f766e", fontsize=7.4, bold=True, lw=1.6,
    )
    _box(
        ax, 0.52, 0.320, 0.45, 0.172,
        "Tier 2: Real-Time Serving FNNs\n"
        "• GDSC FNN (1031→1000→800→500→100→1)\n"
        "  ELU, Dropout 0.1, AdamW (9 MB CPU)\n"
        "• Joint GDSC+CCLE Adapted FNN (NEW)\n"
        "  96 Unseen CCLE Cells: MAE 0.2647,\n"
        "  RMSE 0.4356, PCC 0.8598 (−70.1% MAE)",
        "#e0effd", "#1d4ed8", fontsize=7.4, bold=True, lw=1.6,
    )
    _arrow(ax, 0.32, 0.513, 0.255, 0.505)
    _arrow(ax, 0.68, 0.513, 0.745, 0.505)

    _box(
        ax, 0.03, 0.160, 0.295, 0.118,
        "Drug-Specific Q25–Q75\n& Unified −log10(IC50)\nZ-Score Gauge\n(NEW)",
        "#fde8e8", "#b91c1c", fontsize=7.6, bold=True,
    )
    _box(
        ax, 0.352, 0.160, 0.296, 0.118,
        "Monte Carlo Dropout\n(T = 30 Passes)\nμ, σ, μ ± 1.96σ &\nEmpirical Audit (NEW)",
        "#fde8e8", "#b91c1c", fontsize=7.6, bold=True,
    )
    _box(
        ax, 0.675, 0.160, 0.295, 0.118,
        "Dual Explainability\nExact 5-Group SHAP [1]\n+ Integrated Gradients &\nAgreement Audit (NEW)",
        "#ede9fe", "#6d28d9", fontsize=7.6, bold=True,
    )
    _arrow(ax, 0.22, 0.305, 0.18, 0.290)
    _arrow(ax, 0.50, 0.305, 0.50, 0.290)
    _arrow(ax, 0.78, 0.305, 0.82, 0.290)

    _box(
        ax, 0.03, 0.022, 0.94, 0.098,
        "BIOVYRA Interactive Web Platform & FastAPI Service (NEW · https://biovyra.streamlit.app)\n"
        "7 Workspaces · Cancer Tissue / Lineage / Keyword Search · 144-Drug Wet-Lab Screening\n"
        "3D WebGL Visualisations · SQLite WAL History · PDF Report Export · 122 Automated Tests",
        "#fef2f2", "#991b1b", fontsize=7.5, bold=True, lw=1.5,
    )
    _arrow(ax, 0.18, 0.145, 0.30, 0.132)
    _arrow(ax, 0.50, 0.145, 0.50, 0.132)
    _arrow(ax, 0.82, 0.145, 0.70, 0.132)

    fig.tight_layout(pad=0.25)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig2_q25_q75(out_path: Path) -> None:
    _set_ieee_rc()
    df = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    sub = df[df["drug"].str.lower() == "afatinib"].copy()
    vals = sub["actual"].to_numpy(dtype=float)
    q25, q75 = np.quantile(vals, [0.25, 0.75])
    case = sub[sub["cell"].str.upper() == "SIDM00003"].iloc[0]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    bins = np.linspace(vals.min() - 0.15, vals.max() + 0.15, 30)
    counts, edges = np.histogram(vals, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for c, h, w in zip(centers, counts, np.diff(edges)):
        col = "#dc2626" if c <= q25 else ("#16a34a" if c >= q75 else "#f59e0b")
        ax.bar(c, h, width=w * 0.92, color=col, alpha=0.62, edgecolor="#1e293b", linewidth=0.4)

    ax.axvline(q25, color="#991b1b", linestyle="--", linewidth=1.4, label=f"Q25 = {q25:.3f} (Resistant ≤ Q25)")
    ax.axvline(q75, color="#166534", linestyle="--", linewidth=1.4, label=f"Q75 = {q75:.3f} (Sensitive ≥ Q75)")
    ax.axvline(
        case["pred_v8_super_eb"], color="#0f766e", linestyle="-", linewidth=1.8,
        label=f"Afatinib × SIDM00003 v8 = {case['pred_v8_super_eb']:.3f} (Lab {case['actual']:.3f})",
    )

    ax.set_xlabel("GDSC Observed −log₁₀(IC50) for Afatinib (higher = more sensitive)")
    ax.set_ylabel("Density")
    ax.set_ylim(0, max(counts) * 1.32)
    ax.set_title(f"Empirical Drug-Specific Q25–Q75 Distribution (Afatinib, N = {len(vals)} cell lines)", fontsize=9.3, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig3_mc_dropout(out_path: Path) -> None:
    _set_ieee_rc()
    mc_df = pd.read_csv(ROOT / "outputs" / "mc_dropout_audit" / "sampled_results.csv")
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.6, 5.1), gridspec_kw={"height_ratios": [1.0, 2.2]})

    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")
    _box(ax_top, 0.02, 0.18, 0.16, 0.64, "Input x\n(1,031\nfeatures)", "#f8fafc", "#475569", fontsize=7.6)
    _box(ax_top, 0.24, 0.18, 0.27, 0.64, "PathDSP FNN\nDropout ON (p = 0.1)\nat Inference", "#dbeafe", "#1d4ed8", fontsize=7.6, bold=True)
    _box(ax_top, 0.57, 0.18, 0.18, 0.64, "T = 30\nStochastic\nPasses", "#fef3c7", "#b45309", fontsize=7.6, bold=True)
    _box(ax_top, 0.81, 0.18, 0.17, 0.64, "μ, σ &\nμ ± 1.96σ\nSpread", "#fee2e2", "#b91c1c", fontsize=7.6, bold=True)
    _arrow(ax_top, 0.18, 0.50, 0.24, 0.50)
    _arrow(ax_top, 0.51, 0.50, 0.57, 0.50)
    _arrow(ax_top, 0.75, 0.50, 0.81, 0.50)

    sd_col = next(c for c in mc_df.columns if "sd" in c.lower() or "std" in c.lower())
    err_col = next((c for c in mc_df.columns if "abs" in c.lower() and "err" in c.lower()), None)
    if err_col is None:
        actual_c = next(c for c in mc_df.columns if "actual" in c.lower() or "obs" in c.lower())
        pred_c = next(c for c in mc_df.columns if "mc_mean" in c.lower() or "mean" in c.lower())
        abs_err = np.abs(mc_df[actual_c].to_numpy(float) - mc_df[pred_c].to_numpy(float))
    else:
        abs_err = mc_df[err_col].to_numpy(float)
    sd_vals = mc_df[sd_col].to_numpy(float)

    ax_bot.scatter(sd_vals, abs_err, s=18, alpha=0.68, color="#0f766e", edgecolors="#0f172a", linewidths=0.35, label="Audited GDSC holdout pairs (n = 256)")
    z = np.polyfit(sd_vals, abs_err, 1)
    xs = np.linspace(sd_vals.min(), sd_vals.max(), 100)
    ax_bot.plot(xs, np.polyval(z, xs), color="#b91c1c", linewidth=1.6, linestyle="--", label="Linear trend (Spearman ρ = +0.203)")
    ax_bot.axvline(0.150, color="#16a34a", linestyle=":", linewidth=1.2, label="Stable threshold (σ < 0.150)")
    ax_bot.axvline(0.205, color="#d97706", linestyle=":", linewidth=1.2, label="Variable threshold (σ ≥ 0.205)")
    ax_bot.set_xlabel("30-Pass MC Dropout Standard Deviation (σ)")
    ax_bot.set_ylabel("Absolute Prediction Error |ŷ − y|")
    ax_bot.set_title("Empirical MC Dropout Spread vs. Absolute Error (GDSC Audit, T = 30)", fontsize=9.2, fontweight="bold")
    ax_bot.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)
    ax_bot.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig4_platform(out_path: Path) -> None:
    _set_ieee_rc()
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(
        ax, 0.03, 0.82, 0.94, 0.145,
        "Client Browser — BIOVYRA 7-Workspace Interactive Studio (https://biovyra.streamlit.app)\n"
        "Dark/Light Themes · Member Access / Guest Demo · Tissue & Keyword Search · 3D WebGL Lab",
        "#e0f2fe", "#0369a1", fontsize=7.6, bold=True,
    )
    _box(
        ax, 0.03, 0.61, 0.94, 0.145,
        "Application & REST Service Layer (Streamlit 1.65 + FastAPI · Dockerized)\n"
        "Single & Batch Prediction · Multi-Drug / Multi-Cell Ranking · 144-Drug Screening · PDF/CSV Export",
        "#e7f5e8", "#15803d", fontsize=7.6, bold=True,
    )
    _box(
        ax, 0.03, 0.335, 0.295, 0.20,
        "Dual Serving FNNs\n& BIOVYRA v8 Lookup\n• GDSC FNN (9 MB)\n• Joint CCLE FNN\n• SHA-256 v8 OOF",
        "#dff6f0", "#0f766e", fontsize=7.5, bold=True,
    )
    _box(
        ax, 0.352, 0.335, 0.296, 0.20,
        "Uncertainty &\nDual Explainability\n• 30-Pass MC Dropout\n• Exact 5-Group SHAP\n• DeepCCDS IG Audit",
        "#ede9fe", "#6d28d9", fontsize=7.5, bold=True,
    )
    _box(
        ax, 0.675, 0.335, 0.295, 0.20,
        "Curated Stores &\nPersistent SQLite\n• GDSC+CCLE Bundles\n• 4-Paper Bio Zip\n• SQLite WAL Vault",
        "#fef3c7", "#b45309", fontsize=7.5, bold=True,
    )
    _box(
        ax, 0.03, 0.05, 0.94, 0.195,
        "Auditable Research Output Bundle\n"
        "v8 Ensemble Estimate · Live FNN IC50 & Q25–Q75 Gauge · Unified Relative Z-Score · 30-Pass MC Spread\n"
        "SHAP Impact/Waterfall · 3D Cancer Cohort & Error Terrain · Precision Oncology PDF Report",
        "#fee2e2", "#b91c1c", fontsize=7.4, bold=True,
    )

    _arrow(ax, 0.50, 0.805, 0.50, 0.770)
    _arrow(ax, 0.20, 0.595, 0.178, 0.550)
    _arrow(ax, 0.50, 0.595, 0.50, 0.550)
    _arrow(ax, 0.80, 0.595, 0.822, 0.550)
    _arrow(ax, 0.178, 0.320, 0.28, 0.260)
    _arrow(ax, 0.50, 0.320, 0.50, 0.260)
    _arrow(ax, 0.822, 0.320, 0.72, 0.260)

    fig.tight_layout(pad=0.25)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig5_rmse_comparison(out_path: Path) -> None:
    _set_ieee_rc()
    models = ["BIOVYRA v8\n(5×10 CV)", "PathDSP\n([1])", "DeepDSC\n([7])", "Menden DNN\n([4])", "NCFGER\n([6])", "SRMF\n([5])"]
    rmses = [0.3412, 0.35, 0.52, 0.83, 1.18, 1.43]
    colors = ["#0f766e", "#b91c1c", "#2563eb", "#2563eb", "#2563eb", "#2563eb"]

    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    bars = ax.bar(models, rmses, color=colors, edgecolor="#0f172a", linewidth=0.7, width=0.58)
    ax.axhline(0.35, color="#b91c1c", linestyle="--", linewidth=1.0, alpha=0.75, label="PathDSP Table 1 RMSE = 0.35")
    for b, v in zip(bars, rmses):
        lbl = f"{v:.4f}" if v < 0.345 else f"{v:.2f}"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("RMSE on GDSC (lower is better)")
    ax.set_ylim(0, 1.62)
    ax.set_title("GDSC RMSE: BIOVYRA v8 vs. PathDSP and Published Baselines", fontsize=9.4, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.6)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig6_progression_and_cm(out_path: Path) -> None:
    _set_ieee_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.35, 1.0]})

    stages = ["v1\nFNN", "Auth\nFNN", "v3\n10CV", "v4\n10CV", "v5\n10CV", "v6\n10CV", "v7\n5×10", "v8\n5×10"]
    rmse_vals = [0.4197, 0.3780, 0.3536, 0.3525, 0.3502, 0.3489, 0.3423, 0.3412]
    r2_vals = [0.8800, 0.9014, 0.9137, 0.9142, 0.9154, 0.9160, 0.9191, 0.9196]

    x = np.arange(len(stages))
    ax1.plot(x, rmse_vals, marker="o", color="#0f766e", linewidth=2.0, markersize=5.5, label="RMSE (↓)")
    ax1.axhline(0.3500, color="#b91c1c", linestyle="--", linewidth=1.1, label="PathDSP Target RMSE (0.35)")
    for xi, yi in zip(x, rmse_vals):
        yoff = -13 if xi in (1, 7) else 6
        ax1.annotate(
            f"{yi:.4f}" if xi in (0, 7) else f"{yi:.3f}",
            (xi, yi), textcoords="offset points", xytext=(0, yoff),
            ha="center", fontsize=6.9, fontweight="bold" if xi == 7 else "normal",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.4)
    ax1.set_ylabel("Out-of-Fold RMSE", color="#0f766e")
    ax1.set_ylim(0.330, 0.435)
    ax1.set_title("(a) Monotonic BIOVYRA v1 → v8 Progression", fontsize=9.0, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax1b = ax1.twinx()
    ax1b.plot(x, r2_vals, marker="s", color="#2563eb", linewidth=1.4, linestyle="-.", markersize=4.2, label="R² (↑)")
    ax1b.set_ylabel("R² Score", color="#2563eb")
    ax1b.set_ylim(0.870, 0.930)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=6.8, frameon=True, facecolor="white")

    cm = np.array([[6124, 3331, 20], [1779, 15223, 1780], [54, 3192, 6229]])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    ax2.imshow(cm_pct, cmap="YlGnBu", vmin=0, vmax=85)
    labels = ["Resistant\n(≤ Q25)", "Interm.\n(Q25–Q75)", "Sensitive\n(≥ Q75)"]
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(labels, fontsize=7.2)
    ax2.set_yticklabels(labels, fontsize=7.2)
    ax2.set_xlabel("Predicted Class (v8)")
    ax2.set_ylabel("Measured Class (GDSC)")
    ax2.set_title("(b) Q25–Q75 OOF Confusion (N = 37,732)", fontsize=9.0, fontweight="bold")
    for i in range(3):
        for j in range(3):
            col = "white" if cm_pct[i, j] > 48 else "#0f172a"
            ax2.text(j, i, f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)", ha="center", va="center", color=col, fontsize=7.0, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig7_noisefloor_and_ccle(out_path: Path) -> None:
    _set_ieee_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Sister-drug wet-lab noise-floor negative residual correlations
    pairs = [
        "I-BET-762 ↔ OTX015\n(BET)",
        "PD0325901 ↔ Trametinib\n(MEK)",
        "Vinblastine ↔ Vinorelbine\n(Microtubule)",
        "Docetaxel ↔ Paclitaxel\n(Taxane)",
        "Camptothecin ↔ Irinotecan\n(TOP1)",
        "ABT737 ↔ Navitoclax\n(BCL-2)",
    ]
    corrs = [-0.301, -0.260, -0.257, -0.250, -0.238, -0.230]
    y = np.arange(len(pairs))
    bars = ax1.barh(y, corrs, color="#0f766e", edgecolor="#0f172a", linewidth=0.6, height=0.62)
    ax1.axvline(0.0, color="#334155", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs, fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.38, 0.04)
    ax1.set_xlabel("Out-of-Fold Residual Correlation (r)")
    ax1.set_title("(a) Sister-Drug Wet-Lab Noise-Floor Audit", fontsize=8.9, fontweight="bold")
    for b, v in zip(bars, corrs):
        ax1.text(v - 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="right", fontsize=7.0, fontweight="bold", color="#0f172a")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Right panel: Cross-study GDSC->CCLE shift resolution
    metrics_lbl = ["MAE (↓)", "RMSE (↓)", "PCC (↑)"]
    x2 = np.arange(len(metrics_lbl))
    w = 0.34
    zero_ccle = [0.8862, 1.0849, 0.5835]
    joint_ccle = [0.2647, 0.4356, 0.8598]

    b1 = ax2.bar(x2 - w / 2, zero_ccle, width=w, color="#dc2626", alpha=0.85, edgecolor="#0f172a", linewidth=0.6, label="GDSC-Only → CCLE (Strict)")
    b2 = ax2.bar(x2 + w / 2, joint_ccle, width=w, color="#0f766e", alpha=0.92, edgecolor="#0f172a", linewidth=0.6, label="Joint GDSC+CCLE (96 Unseen)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_lbl, fontsize=7.8)
    ax2.set_ylim(0, 1.50)
    ax2.set_ylabel("Metric Value on CCLE")
    ax2.set_title("(b) CCLE Domain-Shift Resolution (−70.1% MAE)", fontsize=8.9, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pure-Stdlib IEEE Two-Column OpenXML (.docx) Builder (IDENTRA Full-Width + 2-Col)
# ---------------------------------------------------------------------------

def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


class IeeeDocxBuilder:
    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.media: list[tuple[str, Path]] = []
        self.links: list[tuple[str, str]] = []
        self._rel_counter = 10
        self._docpr_id = 1

    def _next_rid(self) -> str:
        self._rel_counter += 1
        return f"rId{self._rel_counter}"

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
        # ZERO zero-width spaces! Render URLs cleanly on left-aligned lines only.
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
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="40" w:after="140" w:line="260" w:lineRule="auto"/></w:pPr>'
            f'{self._run(title, size_half_pt=42, bold=True)}</w:p>'
        )
        total_w = 10440
        col_w = total_w // len(authors)
        grid = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in authors)
        cells = []
        for name, dept in authors:
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                f'<w:tcBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="15" w:after="15"/></w:pPr>'
                f'{self._run(name, size_half_pt=20, bold=True)}</w:p>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="20"/></w:pPr>'
                f'{self._run(dept, size_half_pt=18, italic=True)}</w:p>'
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

        for idx, line in enumerate(affiliation_lines):
            after = 140 if idx == len(affiliation_lines) - 1 else 25
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="{45 if idx == 0 else 0}" w:after="{after}"/></w:pPr>'
                f'{self._run(line, size_half_pt=18, italic=(idx == 1))}</w:p>'
            )
        # End 1-column title section -> begin 2-column IEEE body
        self._section_break(cols=1)

    def add_abstract(self, abstract_text: str, index_terms: str) -> None:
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
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="160" w:after="70"/></w:pPr>'
            f'{self._run(text, size_half_pt=20, bold=True)}</w:p>'
        )

    def add_h2(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="115" w:after="45"/></w:pPr>'
            f'{self._run(text, size_half_pt=20, bold=False, italic=True)}</w:p>'
        )

    def add_p(self, text: str, *, lead_bold: str | None = None, indent: bool = True, align: str = "both") -> None:
        ind = '<w:ind w:firstLine="220"/>' if indent else ""
        parts = []
        if lead_bold:
            parts.append(self._run(lead_bold, size_half_pt=20, bold=True))
        parts.append(self._run(text, size_half_pt=20))
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="{align}"/>{ind}<w:spacing w:before="0" w:after="65" w:line="235" w:lineRule="auto"/></w:pPr>'
            f'{"".join(parts)}</w:p>'
        )

    def add_url_line(self, label: str, url: str) -> None:
        """Exact IDENTRA Section IV-E left-aligned URL block — zero stretched spacing!"""
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="140"/><w:spacing w:before="15" w:after="25" w:line="220" w:lineRule="auto"/></w:pPr>'
            f'{self._run(label + ": ", size_half_pt=18, bold=True)}'
            f'{self._link_run(url, url, size_half_pt=17)}</w:p>'
        )

    def add_numbered_item(self, num: int, lead: str, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="both"/><w:ind w:left="240" w:hanging="240"/><w:spacing w:before="0" w:after="48" w:line="232" w:lineRule="auto"/></w:pPr>'
            f'{self._run(f"{num}) ", size_half_pt=20, bold=True)}'
            f'{self._run(lead, size_half_pt=20, italic=True)}'
            f'{self._run(text, size_half_pt=20)}</w:p>'
        )

    def add_equation(self, eq_text: str, eq_num: str) -> None:
        """Exact IDENTRA two-cell borderless IEEE equation row."""
        tbl = (
            '<w:tbl><w:tblPr><w:tblW w:w="4860" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="4260"/><w:gridCol w:w="600"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            '<w:tc><w:tcPr><w:tcW w:w="4260" w:type="dxa"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="45" w:after="45"/></w:pPr>{self._run(eq_text, size_half_pt=19, italic=True)}</w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="600" w:type="dxa"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:before="45" w:after="45"/></w:pPr>{self._run(eq_num, size_half_pt=19)}</w:p></w:tc>'
            '</w:tr></w:tbl>'
        )
        self.blocks.append(tbl)

    def _figure_xml(self, path: Path, caption: str, width_inches: float) -> None:
        rid = self._next_rid()
        self.media.append((rid, path))
        w_px, h_px = _png_size(path)
        cx = int(width_inches * 914400)
        cy = int(cx * (h_px / max(w_px, 1)))
        docpr_id = self._docpr_id
        self._docpr_id += 1
        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="100" w:after="35"/></w:pPr>'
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
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="110" w:line="216" w:lineRule="auto"/></w:pPr>'
            f'{self._run(caption, size_half_pt=16)}</w:p>'
        )

    def add_figure(self, path: Path, caption: str, *, width_inches: float = 3.25, full_width: bool = False) -> None:
        if full_width:
            # End current 2-column section -> place spacious full-width figure -> resume 2-column section
            self._section_break(cols=2)
            self._figure_xml(path, caption, width_inches)
            self._section_break(cols=1)
        else:
            self._figure_xml(path, caption, width_inches)

    def _table_xml(self, caption: str, headers: list[str], rows: list[list[str]], *, note: str | None, font_half_pt: int, col_widths_twips: list[int]) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="100" w:after="45"/></w:pPr>'
            f'{self._run(caption, size_half_pt=16, bold=True)}</w:p>'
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
                f'{self._run(h, size_half_pt=font_half_pt, bold=True)}</w:p></w:tc>'
            )
        tr_xml.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(h_cells)}</w:tr>')
        for r_idx, row in enumerate(rows):
            is_last = r_idx == len(rows) - 1
            is_highlight = any(tag in row[0] for tag in ("BIOVYRA v8", "All", "Joint GDSC+CCLE"))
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
                    f'{self._run(val, size_half_pt=font_half_pt, bold=is_highlight)}</w:p></w:tc>'
                )
            tr_xml.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(c_xml)}</w:tr>')
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(col_widths_twips)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblCellMar><w:top w:w="28" w:type="dxa"/><w:left w:w="55" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/><w:right w:w="55" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{tbl_grid}</w:tblGrid>{"".join(tr_xml)}</w:tbl>'
        )
        self.blocks.append(tbl)
        if note:
            self.blocks.append(
                f'<w:p><w:pPr><w:jc w:val="left"/><w:spacing w:before="35" w:after="100" w:line="210" w:lineRule="auto"/></w:pPr>'
                f'{self._run(note, size_half_pt=15, italic=True)}</w:p>'
            )
        else:
            self.blocks.append('<w:p><w:pPr><w:spacing w:before="0" w:after="70"/></w:pPr></w:p>')

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]], *, note: str | None = None, font_half_pt: int = 15, col_widths_twips: list[int] | None = None, full_width: bool = False) -> None:
        total_w = 10440 if full_width else 4860
        if col_widths_twips is None:
            col_widths_twips = [total_w // len(headers)] * len(headers)
        if full_width:
            self._section_break(cols=2)
            self._table_xml(caption, headers, rows, note=note, font_half_pt=font_half_pt, col_widths_twips=col_widths_twips)
            self._section_break(cols=1)
        else:
            self._table_xml(caption, headers, rows, note=note, font_half_pt=font_half_pt, col_widths_twips=col_widths_twips)

    def add_reference(self, num: int, text: str, urls: list[str] | None = None) -> None:
        parts = [self._run(f"[{num}] ", size_half_pt=16), self._run(text, size_half_pt=16)]
        if urls:
            for idx, url in enumerate(urls):
                sep = " " if idx == 0 else " ; "
                parts.append(self._run(sep, size_half_pt=16))
                parts.append(self._link_run(url, url, size_half_pt=16))
        self.blocks.append(
            f'<w:p><w:pPr><w:jc w:val="left"/><w:ind w:left="260" w:hanging="260"/><w:spacing w:before="0" w:after="36" w:line="215" w:lineRule="auto"/></w:pPr>'
            f'{"".join(parts)}</w:p>'
        )

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body_sect_pr = (
            '<w:sectPr>'
            '<w:type w:val="continuous"/>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="900" w:bottom="1080" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
            '<w:cols w:num="2" w:space="360"/>'
            '</w:sectPr>'
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{"".join(self.blocks)}{body_sect_pr}</w:body></w:document>'
        )
        rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
        ]
        for rid, img_path in self.media:
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{img_path.name}"/>')
        for rid, url in self.links:
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{xml_escape(url)}" TargetMode="External"/>')
        doc_rels_xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>'
        root_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            '</Types>'
        )
        # Modern OOXML settings without forcing unstable justification glitches in WPS / Word
        settings_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:autoHyphenation/>'
            '<w:hyphenationZone w:val="360"/>'
            '<w:consecutiveHyphenLimit w:val="2"/>'
            '<w:compat>'
            '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/>'
            '<w:compatSetting w:name="overrideTableStyleFontSizeAndJustification" w:uri="http://schemas.microsoft.com/office/word" w:val="1"/>'
            '<w:compatSetting w:name="enableOpenTypeFeatures" w:uri="http://schemas.microsoft.com/office/word" w:val="1"/>'
            '</w:compat>'
            '</w:settings>'
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
            '<w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="en-US"/>'
            '</w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '</w:styles>'
        )
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", root_rels_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/styles.xml", styles_xml)
            zf.writestr("word/settings.xml", settings_xml)
            for _, img_path in self.media:
                zf.write(img_path, arcname=f"word/media/{img_path.name}")


def build_paper() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f1 = FIG_DIR / "fig1_architecture.png"
    f2 = FIG_DIR / "fig2_q25_q75_distribution.png"
    f3 = FIG_DIR / "fig3_mc_dropout_workflow.png"
    f4 = FIG_DIR / "fig4_platform_architecture.png"
    f5 = FIG_DIR / "fig5_published_rmse_comparison.png"
    f6 = FIG_DIR / "fig6_progression_and_confusion.png"
    f7 = FIG_DIR / "fig7_noisefloor_and_ccle.png"

    make_fig1_architecture(f1)
    make_fig2_q25_q75(f2)
    make_fig3_mc_dropout(f3)
    make_fig4_platform(f4)
    make_fig5_rmse_comparison(f5)
    make_fig6_progression_and_cm(f6)
    make_fig7_noisefloor_and_ccle(f7)

    doc = IeeeDocxBuilder()

    # Title & 5-Author Block (Exact IDENTRA header layout — zero URLs at top)
    doc.add_title_block(
        title="BIOVYRA: An Explainable Pathway-Enriched Ensemble Platform for Cancer Drug Sensitivity Prediction",
        authors=[
            ("R. Vaishnavi Naga Sai", "Dept. of CSE"),
            ("A.V.S. Sharvani", "Dept. of CSE"),
            ("A. Sreeja", "Dept. of CSE"),
            ("S. Sahasra", "Dept. of CSE"),
            ("S.P. Sanjana", "Dept. of CSE"),
        ],
        affiliation_lines=[
            "Keshav Memorial Engineering College, Uppal, Hyderabad, Telangana, India",
            "Affiliated to Osmania University, Hyderabad",
        ],
    )

    # Abstract & Index Terms (Non-bold body text; only labels bold italic)
    doc.add_abstract(
        "PathDSP predicts cancer cell-line drug sensitivity by combining Morgan chemical fingerprints with cancer-pathway enrichment scores across drug targets, gene expression, somatic mutation, and copy-number variation, reporting 5×10-fold cross-validation R² = 0.92, RMSE = 0.35, MAE = 0.24, and PCC = 0.96 on GDSC [1]. "
        "Although effective as a regression baseline, reproducing a single feedforward network on the aligned 144-drug GDSC corpus (37,732 pairs) yields higher error (RMSE = 0.378–0.420), degrades sharply under cross-study transfer to CCLE's 8 μM-capped assays (MAE = 0.886), and leaves practical gaps in relative sensitivity grouping, uncertainty reporting, and interactive usability. "
        "Building directly on PathDSP's GDSC and CCLE datasets while integrating key biological methods from four complementary pathway studies—Wang et al. [21], Precily [22], PASO [23], and DeepCCDS [24]—this paper presents BIOVYRA, an end-to-end research benchmark and deployed web platform. "
        "Under PathDSP's exact 5×10-fold repeated cross-validation protocol (50 outer folds, zero leakage), the BIOVYRA v8 ensemble achieves RMSE = 0.3412 (improving on PathDSP's 0.35), MSE = 0.11645, MAE = 0.2515, R² = 0.9196, PCC = 0.9590, and Spearman ρ = 0.9385, with a sister-drug residual audit confirming saturation at GDSC's wet-lab assay noise floor. "
        "For external generalization, a source-calibrated Joint GDSC+CCLE neural network reduces unseen-cell CCLE MAE by 70.1% (0.8862 to 0.2647 across 96 completely unseen cell lines; PCC = 0.8598). "
        "BIOVYRA pairs these models with drug-specific Q25–Q75 classification (73.08% 3-class OOF accuracy; 99.80% extreme-reversal safety), 30-pass Monte Carlo Dropout uncertainty summaries audited on held-out pairs, dual SHAP and Integrated Gradients explanations, cancer tissue and lineage keyword filtering, 144-drug wet-lab screening, 3D WebGL views, FastAPI endpoints, and PDF report export strictly as a transparent computational oncology research reference rather than a validated clinical treatment system.",
        "drug sensitivity prediction, cancer pathways, ensemble learning, explainable AI, SHAP, Integrated Gradients, Monte Carlo dropout, uncertainty estimation, precision oncology, web application.",
    )

    # =========================================================================
    # I. INTRODUCTION
    # =========================================================================
    doc.add_h1("I. INTRODUCTION")
    doc.add_p(
        "Precision oncology aims to match anticancer therapies to the molecular profile of each tumor. Large pharmacogenomic screens such as the Genomics of Drug Sensitivity in Cancer (GDSC) [2] and the Cancer Cell Line Encyclopedia (CCLE) [3] measure half-maximal inhibitory concentration (IC50) responses alongside gene expression, somatic mutation, and copy-number variation across hundreds of human cancer cell lines. Earlier computational studies relied on raw genomic and chemical descriptors [4], similarity-regularized matrix factorization [5], neighborhood collaborative filtering [6], and expression autoencoders [7]. While those approaches demonstrated strong predictive potential, gene-level representations often limited biological readability and cross-study generalization."
    )
    doc.add_p(
        "PathDSP [1] addressed this gap by mapping multi-omics profiles and expanded drug-target networks onto 196 curated cancer signaling pathways from the Pathway Interaction Database (PID) [8] and feeding those enrichment scores, together with Morgan fingerprints, into a fully connected neural network (FNN). PathDSP outperformed earlier deep baselines on GDSC, evaluated external transfer to CCLE, and introduced Shapley Additive exPlanations (SHAP) [11] for pathway-level interpretation [1]."
    )
    doc.add_p(
        "At the same time, reviewing PathDSP alongside four complementary pathway studies—Wang et al. [21], Precily [22], PASO [23], and DeepCCDS [24]—reveals five practical limitations that still restrict day-to-day research use: (i) reproducing a single PathDSP FNN on the aligned 144-drug GDSC corpus yields RMSE between 0.378 and 0.420 rather than 0.35; (ii) direct transfer from GDSC to CCLE suffers severe assay-scale shift (MAE 0.886–0.930); (iii) continuous −log₁₀(IC50) values are difficult to interpret without drug-specific relative thresholds and consistent z-score directions; (iv) deterministic predictions hide stochastic model variability and require empirical coverage checks; and (v) command-line scripts make it difficult for researchers to search by cancer tissue (such as skin or lung), rank candidate drugs for a cell line, or export auditable reports."
    )
    doc.add_p(
        "To address these gaps cleanly without replacing PathDSP's GDSC and CCLE datasets, we designed and built BIOVYRA, an interactive web platform and reproducible research benchmark grounded in PathDSP [1]. Rather than proposing an unrelated predictor on separate corpora, BIOVYRA retains PathDSP's pathway foundation, integrates methodological advances from the four companion papers to resolve their respective flaws, and delivers a tested interactive platform. Specifically, this work makes five contributions:"
    )
    doc.add_numbered_item(
        1,
        "Zero-leakage 5×10-fold BIOVYRA v8 ensemble: ",
        "Combining PathDSP's five feature modalities with CRISPR driver signals, DiffRank pathway activity, multi-kernel ARD-DD models, Bi-Axial attention, and Bi-Level Empirical Bayes stacking lowers 50-fold out-of-fold GDSC RMSE to 0.3412 (MSE 0.11645, R² 0.9196, PCC 0.9590), strictly improving upon PathDSP's published 0.35 RMSE.",
    )
    doc.add_numbered_item(
        2,
        "Source-calibrated GDSC+CCLE generalization: ",
        "A dedicated Joint GDSC+CCLE FNN evaluated on 96 strictly unseen CCLE cell lines (2,134 pairs, zero cell overlap) lowers CCLE MAE by 70.1%, from 0.8862 to 0.2647 (PCC 0.8598).",
    )
    doc.add_numbered_item(
        3,
        "Drug-specific Q25–Q75 classification and unified Z-scores: ",
        "Each prediction is mapped to Resistant (≤ Q25), Intermediate (Q25–Q75), or Sensitive (≥ Q75) using training-only −log₁₀(IC50) quartiles, reaching 73.08% 3-class out-of-fold accuracy and 99.80% extreme-reversal safety across all 37,732 GDSC pairs.",
    )
    doc.add_numbered_item(
        4,
        "Empirically audited Monte Carlo Dropout and dual explainability: ",
        "Thirty stochastic dropout passes provide mean μ, spread σ, and μ ± 1.96σ intervals audited on held-out pairs, paired with exact 5-group SHAP waterfalls, DeepCCDS-style Integrated Gradients, and a live IG-vs-SHAP consistency check.",
    )
    doc.add_numbered_item(
        5,
        "Interactive web platform and REST API: ",
        "Built with Streamlit, FastAPI, PyTorch, 3D WebGL, and SQLite WAL, BIOVYRA supports cancer tissue and lineage keyword search (such as Skin, Lung, Melanoma, or MCF-7), multi-drug and multi-cell comparisons, 144-drug wet-lab screening, persistent user history, downloadable PDF reports, and 122 passing automated tests.",
    )

    # =========================================================================
    # II. RELATED WORK
    # =========================================================================
    doc.add_h1("II. RELATED WORK")
    doc.add_p(
        "Tang and Gottlieb's PathDSP [1] is the direct foundation of this study. It merges 256-bit Morgan chemical fingerprints, drug-target pathway enrichment (DG-Net), and cell-line expression, mutation, and copy-number pathway scores inside a PyTorch FNN. Earlier drug-response predictors establish the comparison context: Menden et al. [4] combined genomic alterations and chemical descriptors in a neural network without pathway-level attribution; Wang et al.'s SRMF [5] used similarity-regularized matrix factorization; Liu et al.'s NCFGER [6] applied neighbor-based collaborative filtering with global effect removal; DeepDSC [7] fed autoencoded gene expression and chemical features into a deep network; and Yang et al. [9] formulated an interpretable Bayesian drug-target pathway model with lower predictive accuracy."
    )
    doc.add_p(
        "PathDSP reported GDSC RMSE of 0.35 versus 0.52 for DeepDSC, 0.83 for the Menden et al. DNN, 1.18 for NCFGER, and 1.43 for SRMF [1], along with an external CCLE RMSE of 1.15 showing clear cross-dataset shift. For uncertainty estimation, Gal and Ghahramani [10] motivated dropout at test time as approximate Bayesian inference, while Lundberg and Lee [11] unified additive feature importance through SHAP. BIOVYRA builds directly on these studies by uniting stronger multi-model prediction, cross-study calibration, empirical uncertainty checks, and accessible software."
    )

    doc.add_h2("A. PathDSP as the primary reference")
    doc.add_p(
        "PathDSP [1] serves as our central base paper and primary dataset source. By summarizing raw transcriptomic, mutational, copy-number, and drug-target information onto 196 curated PID pathways, PathDSP reduced noise while keeping inputs biologically readable. Its published 5×10-fold cross-validation reference line is MAE 0.24 ± 0.02, RMSE 0.35 ± 0.02, R² 0.92, and PCC 0.96. Reproducing the exact FNN architecture on the aligned 144-drug GDSC matrix (37,732 pairs) yields 10-fold CV RMSE 0.3780 (MAE 0.2783, R² 0.9014) and 80/20 holdout RMSE 0.4197 (R² 0.8800). BIOVYRA retains this exact FNN for fast interactive serving while adding the BIOVYRA v8 ensemble and web studio to overcome PathDSP's predictive, cross-study, and usability limits."
    )

    doc.add_h2("B. Earlier pathway and drug-response approaches")
    doc.add_p(
        "Menden et al. [4] showed that combining chemical properties with genomic profiles improves in-silico IC50 modeling, though individual gene inputs offered limited pathway context. SRMF [5] and NCFGER [6] leveraged drug–cell similarity matrices effectively but lacked direct pathway-level feature attribution. DeepDSC [7] compressed expression vectors via an autoencoder before concatenating drug fingerprints, creating a strong deep baseline whose latent dimensions are not directly tied to curated cancer pathways."
    )
    doc.add_p(
        "Wang et al. [21] evaluated four unsupervised pathway-activity scoring methods—DiffRank, GSVA, PLAGE, and pathway z-score—on 24 CCLE drugs with ElasticNet, improving accuracy for 14 of 24 drugs while reducing dimensionality. Rather than adopting their separate ElasticNet setup, BIOVYRA implements an executable four-method pathway activity scorer (DiffRank, Pathway Z-Score, PLAGE SVD PC1, and Mann–Whitney U) and integrates DiffRank directly into our nonlinear pan-drug ensemble on GDSC and CCLE, resolving the limitation of per-drug linear modeling. Pathway-activity z-scores in [21] measure gene-set expression and remain distinct from BIOVYRA's drug-relative response z-scores."
    )

    doc.add_h2("C. Recent pathway-aware models")
    doc.add_p(
        "Precily [22] combines ssGSEA expression pathway activity with molecular drug descriptors and stresses cell-line-disjoint evaluation to avoid leakage. BIOVYRA includes an executable ssGSEA scorer and enforces strict unseen-cell CCLE validation (96 unseen cell lines), while resolving Precily's expression-only limitation by integrating mutation, copy-number, drug-target, and CRISPR features."
    )
    doc.add_p(
        "PASO [23] integrates multi-omics pathway difference features with SMILES encoders using attention and convolution layers and emphasizes cell-blind and drug-blind splits. BIOVYRA implements PASO's aligned 196-pathway drug-by-cell difference interactions, Mann–Whitney U with Benjamini–Hochberg FDR correction, a live log-likelihood G-test for somatic mutation and CNV enrichment, and a scale bridge converting between PASO and Precily's natural-log IC50, PathDSP's −log₁₀(IC50), and micromolar concentrations."
    )
    doc.add_p(
        "DeepCCDS [24] models cancer driver signals using a prior knowledge network, denoising autoencoders, and Integrated Gradients (IG) attribution. BIOVYRA incorporates DepMap CRISPR driver essentiality signals, gated denoising encoders (GatedPathDAE), and Gauss–Legendre Integrated Gradients paired with a live IG-vs-SHAP agreement audit, resolving DeepCCDS's lack of uncertainty intervals and interactive web access."
    )

    doc.add_h2("D. Comparative research gap")
    doc.add_p(
        "Reviewing these studies shows three distinct needs: higher leak-free predictive accuracy across both internal and cross-study splits, empirically verified uncertainty and multi-method explainability, and an accessible platform that supports tissue-specific filtering and auditable reporting. Because published papers differ in datasets, response transformations (natural-log IC50 versus −log₁₀ IC50), and train–test splits, raw numbers from unrelated cohorts cannot be merged into one leaderboard. BIOVYRA therefore stays anchored on PathDSP's GDSC and CCLE datasets while implementing and resolving the methodological flaws of all four companion studies under unified, transparent splits."
    )

    # =========================================================================
    # III. BASELINE: PATHDSP
    # =========================================================================
    doc.add_h1("III. BASELINE: PATHDSP")

    doc.add_h2("A. Data")
    doc.add_p(
        "The primary GDSC corpus comprises 319 cancer cell lines and 153 drugs with matched expression, somatic mutation, and copy-number profiles [1], [2]. Excluding nine drugs without STRING target mappings yields 144 complete-feature drugs and 37,732 aligned drug–cell pairs (with the 9 disjoint auxiliary GDSC drugs leveraged strictly inside out-of-fold collaborative filtering in BIOVYRA v8). External evaluation uses CCLE via DepMap release 20Q1 [3], [12]: 478 cancer cell lines and 23 to 24 drugs totaling 10,602 aligned pairs, giving 48,334 combined GDSC and CCLE pairs across 167 unique drugs and 797 cell identifiers (Table I). Pathways derive from 196 PID cancer gene sets in MSigDB [8], [13], protein interactions from STRING [14], and cell-line cancer lineage and disease annotations from DepMap metadata."
    )

    doc.add_table(
        "TABLE I. VERIFIED DUAL-STUDY DATASET AUDIT AND FEATURE ALIGNMENT (48,334 COMBINED PAIRS)",
        ["Dataset / Corpus", "Drugs", "Cell Lines", "Aligned Pairs", "Aligned Features", "Primary Role in BIOVYRA"],
        [
            ["GDSC Primary Matrix", "144", "319", "37,732", "1,031 (5 views)", "5×10-fold CV (v8) & 80/20 live FNN"],
            ["GDSC Auxiliary Drugs", "9", "319", "2,400+", "Response matrix", "Out-of-fold collaborative priors in v8"],
            ["CCLE External Matrix", "23–24", "478", "10,602", "1,031 (identical)", "Strict cross-study & 96 unseen-cell test"],
            ["Combined Studio Catalogue", "167", "797", "48,334", "1,031 + Bio Zip", "Explorer, tissue search & web serving"],
        ],
        note="All GDSC and CCLE matrices pass exact feature-order parity checks (1,031 aligned columns), zero duplicate drug–cell keys, and verified DepMap OncoTree tissue/lineage annotations across 797 cell identifiers.",
        font_half_pt=15,
        col_widths_twips=[2100, 820, 960, 1180, 1680, 3700],
        full_width=True,
    )

    doc.add_h2("B. Feature engineering")
    doc.add_p(
        "Each drug–cell pair is represented by 1,031 aligned features across five views: (1) CHEM (256 features): canonical PubChem SMILES converted by RDKit [15] into 256-bit Morgan fingerprints; (2) DG-Net (196 features): primary targets expanded with DGIdb off-targets and STRING neighbors (averaging 876.8 genes per drug) scored against 196 PID pathways via NetPEA; (3) EXP (187 non-degenerate pathways): log-transformed TPM expression scored via ssGSEA (1,000 permutations); (4) MUT-Net (196 features): somatic mutations diffused over STRING via expression-weighted Random Walk with Restart and permutation z-normalized; and (5) CNV-Net (196 features): non-diploid GISTIC copy-number alterations (−2, −1, +1, +2) scored by the same NetPEA pipeline. Exact feature-order alignment (1,031 columns) and duplicate-identifier checks are enforced before modeling."
    )

    doc.add_h2("C. Model and reported performance")
    doc.add_p(
        "PathDSP's baseline PyTorch [16] FNN (1031 → 1000 → 800 → 500 → 100 → 1) uses ELU activations, Dropout (p = 0.1), and fold-local z-score normalization to regress y = −log₁₀(IC50) [1]. Table II summarizes its published feature-subset ablation, where combining all five feature types reaches MAE 0.24 ± 0.02, RMSE 0.35 ± 0.02, R² 0.92, and PCC 0.96. On the curated 37,732-pair GDSC corpus, our live 80/20 serving baseline (v1) achieves MAE 0.3097, RMSE 0.4197, R² 0.8800, and PCC 0.9385, while our 10-fold CV reproduction of the exact author FNN reaches MAE 0.2783, RMSE 0.3780, R² 0.9014, and PCC 0.9494. Fig. 1 illustrates how BIOVYRA extends this foundation into a two-tier system."
    )

    doc.add_table(
        "TABLE II. TENFOLD CV RESULTS OF PATHDSP FEATURE SUBSETS (FROM [1])",
        ["Scheme", "Drug feat.", "Cell feat.", "MAE", "RMSE", "R²", "PCC"],
        [
            ["Drug", "CHEM", "EXP+MUT+CNV", "0.31", "0.42", "0.87", "0.93"],
            ["Drug", "DG-Net", "EXP+MUT+CNV", "0.39", "0.54", "0.80", "0.90"],
            ["Cell", "CHEM+DG", "EXP", "0.32", "0.43", "0.87", "0.93"],
            ["Cell", "CHEM+DG", "MUT-Net", "0.31", "0.42", "0.88", "0.94"],
            ["Cell", "CHEM+DG", "CNV-Net", "0.33", "0.44", "0.86", "0.93"],
            ["All", "CHEM+DG", "EXP+MUT+CNV", "0.24", "0.35", "0.92", "0.96"],
        ],
        note="Published PathDSP Table 1 values [1] on GDSC (153 drugs, 2-decimal precision; implied MSE = 0.35² = 0.1225).",
        font_half_pt=14,
        col_widths_twips=[620, 820, 1220, 550, 580, 520, 550],
    )

    doc.add_figure(
        f1,
        "Fig. 1. Extended BIOVYRA architecture. Green and amber blocks retain PathDSP [1]; red, teal, and purple blocks (NEW) add complementary biological features, the BIOVYRA v8 5×10-fold ensemble, CCLE adaptation, Q25–Q75 + Z-score gauges, MC Dropout, dual SHAP/IG explainability, and the web/API platform.",
        width_inches=5.9,
        full_width=True,
    )

    doc.add_h2("D. Baseline limitations relevant to the extension")
    doc.add_p(
        "Four limitations in PathDSP guided our design. First, a single concatenated FNN leaves predictive accuracy on the 144-drug matrix above RMSE 0.378–0.420 and does not exploit multi-kernel covariance, Bi-Axial drug–cell attention, or CRISPR and DiffRank priors. Second, raw −log₁₀(IC50) scores are difficult to interpret across drugs without each compound's reference distribution, as no universal clinical IC50 cutoff fits all therapies [1]. Third, transferring a GDSC-trained FNN directly to CCLE degrades sharply (RMSE 1.08–1.15) because CCLE caps concentrations at 8 μM, introducing domain shift that dropout alone cannot correct. Fourth, command-line scripts prevent non-programmers from filtering by cancer lineage, comparing candidate compounds side by side, or exporting structured PDF reports."
    )

    # =========================================================================
    # IV. PROPOSED ENHANCEMENTS
    # =========================================================================
    doc.add_h1("IV. PROPOSED ENHANCEMENTS")

    doc.add_h2("A. Drug-Specific Sensitivity Classification (Q25–Q75)")
    doc.add_p(
        "Because PathDSP and BIOVYRA predict y = −log₁₀(IC50), larger values correspond to lower micromolar IC50 concentrations (IC50 = 10⁻ʸ μM assuming source units) and higher sensitivity. For each drug d, BIOVYRA computes Q25(d), Q75(d), mean μd, and standard deviation σd exclusively on training-set −log₁₀(IC50) measurements to avoid leakage. Predictions are assigned to Resistant, Intermediate, or Sensitive (Table III) alongside a consistent relative z-score Z(ŷ, d) = (ŷ − μd) / σd, where positive Z denotes above-average sensitivity and negative Z denotes relative resistance. Applying the exact same −log₁₀(IC50) convention to both predicted and measured responses prevents sign confusion. Fig. 2 shows this scheme on real GDSC Afatinib measurements (N = 318 cell lines)."
    )

    doc.add_table(
        "TABLE III. DRUG-SPECIFIC Q25–Q75 RULE AND OOF PERFORMANCE (N = 37,732)",
        ["Class", "Rule on y", "Prec.", "Rec.", "F1", "Support"],
        [
            ["Sensitive", "y ≥ Q75(d)", "77.58%", "65.74%", "0.7117", "9,475"],
            ["Intermediate", "Q25 < y < Q75", "70.00%", "81.05%", "0.7512", "18,782"],
            ["Resistant", "y ≤ Q25(d)", "76.96%", "64.63%", "0.7026", "9,475"],
        ],
        note="Computed strictly out-of-fold on BIOVYRA v8 across all 37,732 GDSC pairs (overall 3-class accuracy = 73.08%, macro-F1 = 0.7219, extreme Sensitive↔Resistant reversal rate = 0.196%).",
        font_half_pt=14,
        col_widths_twips=[1020, 1180, 680, 680, 650, 650],
    )

    doc.add_figure(
        f2,
        "Fig. 2. Real GDSC Q25–Q75 response distribution for Afatinib (N = 318 cell lines) showing Resistant (≤ Q25), Intermediate, and Sensitive (≥ Q75) regions with the BIOVYRA v8 out-of-fold estimate for Afatinib × SIDM00003 (−0.980 vs. measured −0.970).",
        width_inches=3.25,
    )

    doc.add_h2("B. Uncertainty Estimation using Monte Carlo Dropout")
    doc.add_p(
        "To summarize model variability at inference time, dropout layers (p = 0.1) remain active across T = 30 stochastic forward passes for each input x, producing samples ŷ₁, …, ŷₜ [10]:"
    )
    doc.add_equation("μ = (1/T) ∑ₜ ŷₜ ,    σ = √[ (1/(T−1)) ∑ₜ (ŷₜ − μ)² ]", "(1)")
    doc.add_equation("Approx. 95% MC Spread = μ ± 1.96 × σ", "(2)")
    doc.add_p(
        "BIOVYRA reports μ, σ, the approximate 95% spread [μ − 1.96σ, μ + 1.96σ], and a readable stability band (Stable: σ < 0.150; Moderately Stable: 0.150 ≤ σ < 0.205; Variable: σ ≥ 0.205). Rather than treating μ ± 1.96σ as a guaranteed clinical confidence interval, we audit empirical coverage directly on held-out GDSC and CCLE cohorts (Fig. 3) and label the spread transparently as stochastic model variability."
    )

    doc.add_figure(
        f3,
        "Fig. 3. Monte Carlo Dropout workflow (T = 30 passes) and empirical GDSC holdout audit (n = 256 pairs) showing positive correlation between dropout spread σ and absolute error (Spearman ρ = +0.203).",
        width_inches=3.25,
    )

    doc.add_h2("C. Full-Stack Interactive Web Platform")
    doc.add_p(
        "To make pathway-based drug sensitivity analysis usable without writing code, we built BIOVYRA as a deployed web application and REST service (Fig. 4 and Table IV). Its Python-native stack unites a seven-workspace Streamlit interface (supporting dark and light themes, embedded 3D WebGL scenes, and salted SQLite WAL authentication with Member Access, Register Lab Profile, and Explore as Guest demo access) with a FastAPI backend exposing live health, readiness, prediction, and model-card endpoints."
    )

    doc.add_figure(
        f4,
        "Fig. 4. Architecture of the BIOVYRA interactive web platform and FastAPI service.",
        width_inches=3.25,
    )

    doc.add_table(
        "TABLE IV. BIOVYRA TECHNOLOGY STACK AND PLATFORM ROLE",
        ["Technology / Layer", "Role in BIOVYRA Platform"],
        [
            ["Streamlit 1.65 + CSS / 3D WebGL", "7 dark/light workspaces, 3D orbit views, tissue/keyword filters, SVG gauges"],
            ["FastAPI + Docker", "REST endpoints (health, predict, model card) and container deployment"],
            ["PyTorch + BIOVYRA v8 Lookup", "Real-time GDSC & Joint CCLE FNN inference, 30-pass MC Dropout, v8 OOF"],
            ["SHAP + Integrated Gradients + GSEApy", "Exact 5-group SHAP waterfalls, DeepCCDS IG audit, PASO G-test, DiffRank/ssGSEA"],
            ["SQLite WAL + Pure-Python PDF", "PBKDF2-SHA256 auth, persistent history archive, downloadable PDF reports"],
        ],
        note="Verified by 122 automated unittest and AppTest cases covering inference, API endpoints, tissue search, and dark/light rendering.",
        font_half_pt=14,
        col_widths_twips=[1860, 3000],
    )

    doc.add_p(
        "Key platform features across the seven workspaces include: (1) Overview, displaying the live telemetry strip, provenance ribbon, and v1 to v8 benchmark summary; (2) Predict, providing cancer tissue, lineage, disease, and keyword search (for example, entering skin, melanoma, lung, or MCF-7 filters all 797 cell lines with full-width expandable tables), a highlighted BIOVYRA v8 panel with relative Z-score and paired IC50 and Q25–Q75 gauges, live FNN prediction, 30-pass MC stability, dual SHAP Impact Bars and Waterfalls, one-click PDF report export, multi-drug comparison, tissue-filtered multi-cell comparison with one-click auto-pick, tissue-filtered cell-line ranking with a 3D Cancer-Lineage Cohort plot, and 144-drug real-time wet-lab screening with DGIdb target filtering; (3) Explorer, offering a filterable 48,334-pair GDSC and CCLE browser by tissue, disease, drug, cell line, or keyword with one-click launch into Predict; (4) Evaluation, showing holdout, unseen-cell, and 3D Error Landscape views; (5) Explainability, combining global and local SHAP, Integrated Gradients, and IG-vs-SHAP agreement; (6) History, storing per-account SQLite records with CSV export; and (7) Methods and Deploy, running executable Precily ssGSEA, PASO G-test, and Wang et al. four-method pathway scoring."
    )
    doc.add_p(
        "For full reproducibility, both the deployed platform and the complete source repository (training notebooks, serving checkpoints, automated test suite, and SHA-256 verified benchmark outputs) are publicly available [25]:"
    )
    doc.add_url_line("Live Platform", LIVE_URL)
    doc.add_url_line("Source Code", GITHUB_URL)

    doc.add_h2("D. Interpretation, data provenance and report design")
    doc.add_p(
        "Every prediction panel and downloadable PDF report displays complete provenance alongside each estimate: drug and cell-line identifiers, DepMap cancer lineage, disease, and subtype context, model checkpoint SHA-256 hash, split scope (Train, Validation, Held-Out Test, or Cross-Source Exploratory), predicted and measured −log₁₀(IC50), inverse-transformed IC50 (μM assumed), unified −log₁₀(IC50) relative Z-score, Q25–Q75 quartile band, 30-pass MC spread, and exact 5-group SHAP decomposition. Speedometer gauges anchor directly to each drug's own training quartiles rather than arbitrary global scales, unmeasured cross-source pairs explicitly show Unavailable instead of fabricated targets, and all exports clearly state that outputs are research references rather than clinical prescriptions."
    )

    doc.add_h2("E. Scope of the implementation")
    doc.add_p(
        "BIOVYRA separates offline high-capacity benchmarking from real-time serving in a clean two-tier structure. Tier 1 (BIOVYRA v8 Ensemble) runs PathDSP's exact 5×10-fold repeated CV (50 outer folds across seeds 42 to 46, all 37,732 GDSC pairs, zero leakage), combining Differential Bi-Axial Attention (DiffBiAxialEASENet), 6-variant SWA GatedPathDAE, PASO-DeepCCDS Net, PathDSP Author FNN, GPU multi-kernel ARD-DD models (Matérn-3/2, Laplace, RBF, Huber-IRLS, SVR) incorporating DepMap CRISPR, Rebuilt-196 RNA-seq, DiffRank pathway scores, and 9 disjoint auxiliary GDSC drugs in out-of-fold collaborative filtering, Stage-5 LightGBM-L1, XGBoost-L2, and CatBoost-MAE boosters, and Nested-CV Bi-Level Empirical Bayes (drug plus cell) stacking. All 37,732 out-of-fold v8 predictions are SHA-256 verified and displayed live in Predict, Overview, and Evaluation."
    )
    doc.add_p(
        "Tier 2 keeps two deterministic 9 MB PyTorch FNN checkpoints—the primary GDSC model and the Joint GDSC+CCLE adapted model—for instant CPU inference on novel pairs, 30-pass MC Dropout, exact 5-group SHAP, Integrated Gradients, and 144-drug wet-lab screening. Invalid identifiers, non-numeric values, or batch uploads missing more than 20% of features are rejected cleanly."
    )

    # =========================================================================
    # V. RESULTS AND DISCUSSION
    # =========================================================================
    doc.add_h1("V. RESULTS AND DISCUSSION")
    doc.add_p(
        "We evaluate BIOVYRA across four clearly separated validation settings: (1) GDSC 5×10-fold repeated CV (37,732 strictly out-of-fold pairs) tracking our v1 to v8 progression against PathDSP [1]; (2) strict cross-study GDSC-to-CCLE transfer (10,602 pairs), grouped unseen-cell GDSC testing (7,637 pairs), and strict cell-line-disjoint Joint GDSC+CCLE testing (96 completely unseen CCLE cell lines, 2,134 pairs); (3) out-of-fold 3-class Q25–Q75 classification and sister-drug noise-floor auditing; and (4) empirical 30-pass MC Dropout coverage and platform verification. Table V summarizes all quantitative regression benchmarks across twelve verified protocols, Fig. 5 compares GDSC RMSE against published baselines, Fig. 6 shows the monotonic v1 to v8 trajectory alongside the 3-class Q25–Q75 confusion matrix, and Fig. 7 illustrates both the sister-drug wet-lab noise-floor audit and CCLE domain-shift resolution."
    )

    doc.add_table(
        "TABLE V. COMPLETE VERIFIED BIOVYRA BENCHMARKS VS. PATHDSP (STRICTLY HELD-OUT / OUT-OF-FOLD DATA ONLY)",
        ["Model / Experiment", "Validation Protocol & Split", "Pairs", "MAE (↓)", "MSE (↓)", "RMSE (↓)", "R² (↑)", "PCC (↑)", "Spear. (↑)"],
        [
            ["PathDSP Paper [1]", "Published 5×10-Fold CV (153 drugs)", "GDSC*", "0.24", "0.1225†", "0.35", "0.92", "0.96", "—"],
            ["v1 Live GDSC FNN", "GDSC 80/20 Random Pair Holdout", "7,547", "0.3097", "0.17613", "0.4197", "0.8800", "0.9385", "0.9144"],
            ["v2 Gated Residual FNN", "GDSC 80/20 Random Pair Holdout", "7,547", "0.3074", "0.17548", "0.4189", "0.8805", "0.9388", "0.9149"],
            ["Reprod. Author FNN", "GDSC 10-Fold CV (Exact Author Arch.)", "37,732", "0.2783", "0.14288", "0.3780", "0.9014", "0.9494", "0.9259"],
            ["BIOVYRA v3 Ensemble", "GDSC 10-Fold CV (DAE + MF + ARD)", "37,732", "0.2608", "0.12501", "0.3536", "0.9137", "0.9559", "0.9345"],
            ["BIOVYRA v4 Ensemble", "GDSC 10-Fold CV (+ EASE + EB Stack)", "37,732", "0.2593", "0.12429", "0.3525", "0.9142", "0.9562", "0.9350"],
            ["BIOVYRA v5 Ensemble", "GDSC 10-Fold CV (+ BiAxial + GP-ARD)", "37,732", "0.2580", "0.12264", "0.3502", "0.9154", "0.9568", "0.9356"],
            ["BIOVYRA v6 / v5+v6", "GDSC 10-Fold CV (+ Bi-Level EB)", "37,732", "0.2560", "0.12074", "0.3475", "0.9167", "0.9574", "0.9365"],
            ["BIOVYRA v7 Fusion", "GDSC 5×10-Fold CV (50 Folds, 5 Papers)", "37,732", "0.2521", "0.11717", "0.3423", "0.9191", "0.9587", "0.9384"],
            ["BIOVYRA v8 Champion", "GDSC 5×10-Fold CV (+ Aux9 + Matérn-3/2)", "37,732", "0.2515", "0.11645", "0.3412", "0.9196", "0.9590", "0.9385"],
            ["Grouped GDSC FNN", "Strict Unseen-Cell Split (GDSC Cells)", "7,637", "0.4560", "0.36463", "0.6038", "0.7437", "0.8634", "0.8032"],
            ["GDSC FNN → CCLE", "Strict Cross-Study Transfer (0 CCLE)", "10,602", "0.8862", "1.17696", "1.0849", "−0.5235", "0.5835", "0.4341"],
            ["Joint GDSC+CCLE FNN", "Strict Unseen-Cell Split (96 CCLE Cells)", "2,134", "0.2647", "0.18973", "0.4356", "0.7318", "0.8598", "0.6775"],
        ],
        note="*PathDSP [1] reported 153 drugs rounded to two decimals; †implied MSE = 0.35². All BIOVYRA v3–v8 metrics are strictly pooled out-of-fold across all 37,732 aligned GDSC pairs with SHA-256 verification manifests. Joint GDSC+CCLE evaluates 96 completely unseen CCLE cell lines (0% cell overlap).",
        font_half_pt=14,
        col_widths_twips=[1840, 2600, 740, 820, 920, 860, 880, 880, 900],
        full_width=True,
    )

    doc.add_figure(
        f5,
        "Fig. 5. GDSC RMSE of BIOVYRA v8 (0.3412, 5×10-fold CV) compared with PathDSP (0.35) and four published baselines adapted from [1].",
        width_inches=3.25,
    )

    doc.add_figure(
        f6,
        "Fig. 6. (a) Monotonic BIOVYRA v1 to v8 GDSC out-of-fold RMSE and R² progression crossing PathDSP's 0.35 RMSE benchmark; (b) Real 3-class Q25–Q75 out-of-fold confusion matrix across all 37,732 GDSC pairs (73.08% accuracy, 99.80% extreme-reversal safety).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_p(
        "The core comparison evaluates PathDSP's published baseline [1] alongside our controlled single-FNN reproduction and the BIOVYRA v8 ensemble under the same 5×10-fold GDSC protocol. Unlike an interface-only wrapper that leaves predictive accuracy near RMSE 0.420–0.426, BIOVYRA improves both predictive accuracy (v1 RMSE 0.4197 → Author FNN 0.3780 → BIOVYRA v8 0.3412) and practical usability (tissue search, uncertainty auditing, dual explainability, and live web and API delivery).",
        lead_bold="COMPARATIVE INTERPRETATION. ",
    )
    doc.add_p(
        "Across all 37,732 GDSC pairs under 5×10-fold CV (50 folds, seeds 42 to 46), BIOVYRA v8 obtains MAE = 0.2515 (0.251478), MSE = 0.11645 (0.116449), RMSE = 0.3412 (0.341246), R² = 0.9196 (0.919641; 0.9201 on drugs with n ≥ 50), PCC = 0.9590 (0.958989), and Spearman ρ = 0.9385. In PathDSP Table 1's 2-decimal format, BIOVYRA v8 achieves RMSE = 0.34 (beating 0.35 by −0.0088), MSE = 0.116 (below 0.1225), R² = 0.92, PCC = 0.96, and MAE = 0.25 (within PathDSP's 0.24 ± 0.02 range). Every summary file is SHA-256 verified.",
        lead_bold="REGRESSION METRICS AND VALIDATION. ",
    )
    doc.add_p(
        "In PathDSP's published ablation (Table II), CHEM with cell pathways achieved RMSE 0.42 (R² 0.87), DG-Net alone achieved RMSE 0.54 (R² 0.80), and individual cell views achieved RMSE 0.42–0.44 before all five combined reached RMSE 0.35 (R² 0.92) [1]. BIOVYRA's v1 to v8 progression confirms the same principle: adding Bi-Axial attention, DepMap CRISPR driver signals, DiffRank pathway scores, Matérn-3/2 multi-kernel ARD-DD, auxiliary 9-drug collaborative signals, and Empirical Bayes stacking improves all five regression metrics monotonically.",
        lead_bold="ORIGINAL PATHDSP FEATURE-ABLATION RESULTS. ",
    )
    doc.add_p(
        "Our live 9 MB GDSC serving FNN (80/20 holdout, 7,547 pairs) obtains MSE = 0.17613, RMSE = 0.4197, MAE = 0.3097, R² = 0.8800, PCC = 0.9385, Spearman ρ = 0.9144, and exploratory binary AUC = 0.9538 (accuracy 88.06%, F1 0.8800). Reproducing the exact author FNN under 10-fold CV reaches RMSE 0.3780 (R² 0.9014), and BIOVYRA v8 cuts MSE by 33.9% over v1 (0.17613 to 0.11645) and 18.5% over the reproduced author FNN (0.14288 to 0.11645). Moreover, auditing identical-mechanism sister drugs (Table VI and Fig. 7a) reveals negative out-of-fold residual correlations across every tested sister pair, confirming mathematically that shared biological signal is saturated at GDSC's wet-lab assay replicate noise floor.",
        lead_bold="EXECUTED GDSC MODEL RESULTS. ",
    )

    doc.add_table(
        "TABLE VI. SISTER-DRUG WET-LAB NOISE-FLOOR AUDIT ON BIOVYRA OOF RESIDUALS",
        ["Sister Drug Pair", "Shared Mechanism", "Residual r"],
        [
            ["I-BET-762 ↔ OTX015", "BET bromodomain inhibitor", "−0.301"],
            ["PD0325901 ↔ Trametinib", "MEK1/2 kinase inhibitor", "−0.260"],
            ["Vinblastine ↔ Vinorelbine", "Vinca microtubule destabilizer", "−0.257"],
            ["Docetaxel ↔ Paclitaxel", "Taxane microtubule stabilizer", "−0.250"],
            ["Camptothecin ↔ Irinotecan", "Topoisomerase I inhibitor", "−0.238"],
            ["ABT737 ↔ Navitoclax", "BCL-2 / BCL-XL inhibitor", "−0.230"],
        ],
        note="Negative out-of-fold residual correlation between identical-mechanism drugs on shared cell lines indicates remaining error is independent wet-lab assay replicate noise rather than unmodeled biological signal.",
        font_half_pt=14,
        col_widths_twips=[1840, 2120, 900],
    )

    doc.add_figure(
        f7,
        "Fig. 7. (a) Negative out-of-fold residual correlations across six identical-mechanism GDSC sister-drug pairs confirming wet-lab assay noise-floor saturation; (b) Cross-study CCLE domain-shift resolution via Joint GDSC+CCLE adaptation (−70.1% MAE and −59.8% RMSE on 96 strictly unseen CCLE cell lines).",
        width_inches=6.8,
        full_width=True,
    )

    doc.add_p(
        "Relative to the published GDSC RMSE comparators reported in [1]—SRMF (1.43), NCFGER (1.18), Menden et al. DNN (0.83), DeepDSC (0.52), and PathDSP (0.35)—BIOVYRA v8 records the lowest error at RMSE = 0.3412 (Fig. 5). Published comparator numbers are attributed directly to [1] for context while our own v1 to v8 models are evaluated under identical splits.",
        lead_bold="BASELINE COMPARATORS. ",
    )
    doc.add_p(
        "BIOVYRA retains PathDSP's SHAP attributions while adding exact 5-group Shapley values across all 32 feature coalitions, Impact Bar and Waterfall views, DeepCCDS-style Gauss–Legendre Integrated Gradients, and a live IG-vs-SHAP rank correlation check. As in [1], attributions describe model feature reliance and do not establish biological causality without laboratory perturbation.",
        lead_bold="INTERPRETABILITY VERSUS PREDICTIVE PERFORMANCE. ",
    )
    doc.add_p(
        "Rather than outputting a lone continuous value, BIOVYRA presents the v8 out-of-fold estimate, unified −log₁₀(IC50) relative Z-score, paired IC50 and Q25–Q75 gauges, live FNN prediction, measured wet-lab value (when available), 30-pass MC stability banner, cancer lineage context, DGIdb and CRISPR cross-checks, and a downloadable PDF brief—ensuring users see continuous precision alongside relative classes.",
        lead_bold="QUALITATIVE COMPARISON OF OUTPUTS. ",
    )
    doc.add_p(
        "On skin melanoma cell line SIDM00003 (M14) treated with Afatinib, GDSC measured response is −log₁₀(IC50) = −0.9704 (IC50 = 9.341 μM). The live 9 MB FNN predicts −0.871 (IC50 = 7.423 μM, absolute error 0.099), while BIOVYRA v8 predicts −0.9797 (IC50 = 9.543 μM, absolute error 0.0093, 1.02× fold error). On challenging outliers such as Leflunomide with SIDM00218 (measured −2.4956, v8 −3.1097), BIOVYRA surfaces the error and MC spread openly rather than hiding discrepancies.",
        lead_bold="CASE-LEVEL CHECK. ",
    )
    doc.add_p(
        "All v3 to v8 comparisons enforce identical fold partitions, inner-training-only scaling and quantiles, fixed seeds (42 to 46), exact sample counts (N = 37,732), full six-metric reporting (MAE, MSE, RMSE, R², PCC, Spearman ρ), and SHA-256 verification manifests, backed by 122 automated unit and UI tests.",
        lead_bold="COMPARISON PROTOCOL FOR FINAL VALIDATION. ",
    )
    doc.add_p(
        "Because random pair splits share drugs and cell lines across folds, we also report strict grouped evaluations: grouped unseen-cell GDSC testing (7,637 unseen-cell pairs: MAE 0.4560, RMSE 0.6038, R² 0.7437, PCC 0.8634—aligned with PathDSP's published LOCO RMSE 0.59 ± 0.17 [1]) and strict unseen-cell CCLE testing (96 completely unseen cell lines, 2,134 pairs: MAE 0.2647, RMSE 0.4356, R² 0.7318, PCC 0.8598). Pair-level and cell-blind metrics are always reported separately.",
        lead_bold="GENERALIZATION AND LEAKAGE. ",
    )
    doc.add_p(
        "Direct zero-shot transfer of the GDSC-only FNN to all 10,602 CCLE pairs yields MAE = 0.8862 and RMSE = 1.0849 (PCC = 0.5835)—slightly better than PathDSP's published CCLE MAE 0.93 and RMSE 1.15 [1] while confirming assay-cap shift from CCLE's 8 μM ceiling. Source-calibrated Joint GDSC+CCLE adaptation cuts unseen-cell CCLE MAE by 70.1% (0.8862 to 0.2647) and RMSE by 59.8% (1.0849 to 0.4356), as illustrated in Fig. 7(b).",
        lead_bold="EXTERNAL DATASET SHIFT. ",
    )
    doc.add_p(
        "Table VII summarizes our empirical 30-pass MC Dropout audit across four distinct evaluation cohorts. Across all 7,547 GDSC holdout pairs, 30-pass MC averaging slightly improves RMSE (0.4197 to 0.4178; 3,862 pairs improved) and correlates positively with absolute error (Spearman ρ = +0.2033, Fig. 3). Because raw μ ± 1.96σ achieves 56.30% empirical coverage on GDSC holdout and 59.14% on unseen CCLE cells (versus 91.86% using a validation-calibrated interval on unseen GDSC cells), BIOVYRA explicitly labels MC Dropout as an uncalibrated stability spread.",
        lead_bold="UNCERTAINTY VALIDATION. ",
    )

    doc.add_table(
        "TABLE VII. EMPIRICAL 30-PASS MONTE CARLO DROPOUT COVERAGE & CALIBRATION AUDIT ACROSS COHORTS",
        ["Evaluation Cohort", "Model Checkpoint", "Pairs", "Det. RMSE", "MC RMSE", "Normal Cov.", "Mean Width", "Calib. Cov."],
        [
            ["GDSC 80/20 Holdout", "GDSC Serving FNN", "7,547", "0.4197", "0.4178", "56.30%", "0.512", "—"],
            ["CCLE Zero-Shot Transfer", "GDSC Serving FNN", "10,602", "1.0849", "1.0691", "18.36%", "0.496", "—"],
            ["CCLE 96 Unseen Cells", "Joint GDSC+CCLE FNN", "2,134", "0.4356", "0.4322", "59.14%", "0.367", "—"],
            ["GDSC Unseen Cells", "Grouped GDSC FNN", "7,637", "0.6038", "0.6051", "73.45%", "1.107", "91.86%"],
        ],
        note="Normal Cov. measures empirical fraction of held-out lab values falling inside uncalibrated μ ± 1.96σ (T = 30 passes); Calib. Cov. reports empirical coverage after validation-calibrated interval scaling.",
        font_half_pt=14,
        col_widths_twips=[2100, 1980, 820, 1100, 1080, 1160, 1120, 1080],
        full_width=True,
    )

    doc.add_p(
        "Across all 37,732 out-of-fold BIOVYRA v8 predictions, drug-specific Q25–Q75 classification achieves 73.08% 3-class accuracy and 0.7219 macro-F1 (Table III and Fig. 6b). Extreme opposite-class errors (Resistant predicted as Sensitive, or vice versa) occur in only 74 of 37,732 pairs (0.196%, or 99.80% extreme-reversal safety).",
        lead_bold="CLASSIFICATION VALIDATION. ",
    )
    doc.add_p(
        "In live cloud operation, BIOVYRA screens all 144 GDSC compounds for a cell line in ~250 ms (over 500 pairs per second on CPU), filters 797 cell lines instantaneously by cancer tissue or keyword (returning 50 Skin and Melanoma lines for query skin), exports deterministic PDF and CSV bundles, persists SQLite histories, and passes all 122 automated tests.",
        lead_bold="PRACTICAL IMPACT. ",
    )

    doc.add_h2("E. Comparison with four complementary pathway-based studies")
    doc.add_p(
        "While keeping PathDSP's GDSC and CCLE corpora as our sole benchmark datasets so evaluations stay clean and consistent, BIOVYRA implements the core biological methods of Wang et al. [21], Precily [22], PASO [23], and DeepCCDS [24] and addresses each paper's primary limitation (Table VIII). Specifically, BIOVYRA integrates Wang et al.'s four pathway-activity scorers (DiffRank, Pathway Z-Score, PLAGE, Mann–Whitney U) inside nonlinear pan-drug models; adopts Precily's ssGSEA workflow and unseen-cell CCLE testing while adding multi-omics and CRISPR; operationalizes PASO's aligned pathway-difference interactions, live G-test, and IC50 scale bridge; and integrates DeepCCDS's CRISPR driver features, denoising autoencoders, and Integrated Gradients with live IG-vs-SHAP agreement checks."
    )

    doc.add_table(
        "TABLE VIII. CONTEXTUAL FIVE-PAPER COMPARISON AND LIMITATIONS RESOLVED BY BIOVYRA",
        ["Reference Study", "Dataset / Focus", "Core Method Implemented in BIOVYRA", "Limitation Identified & Resolved in BIOVYRA"],
        [
            ["PathDSP [1] (2021)", "GDSC (144–153 drugs) & CCLE", "1,031 multi-omic pathways, 4-layer ELU FNN, SHAP, 5×10 CV", "Added v8 ensemble (RMSE 0.3412), CCLE calibration, MC audit, Q25–Q75, 3D web/API"],
            ["Wang et al. [21] (2019)", "CCLE expression (24 drugs)", "Executable 4-method scorer (DiffRank, Z-score, PLAGE, MWU)", "Replaced per-drug linear ElasticNet with pan-drug nonlinear deep + kernel v8"],
            ["Precily [22] (2022)", "Expression + drug descriptors", "Executable ssGSEA RNA-seq & strict unseen-cell CCLE split", "Fused expression with MUT-Net, CNV-Net, DG-Net, and CRISPR driver signals"],
            ["PASO [23] (2025)", "Multi-omics + SMILES (ln IC50)", "Aligned 196-pathway interactions, MWU+FDR, live G-test", "Added unified ln(IC50)↔−log₁₀(IC50)↔μM bridge, Q25–Q75, and MC spread"],
            ["DeepCCDS [24] (2025)", "Cancer driver networks + IG", "DepMap CRISPR drivers, GatedPathDAE, Integrated Gradients", "Added live IG-vs-SHAP agreement audit, uncertainty spreads, and deployed studio"],
        ],
        note="BIOVYRA retains PathDSP's GDSC and CCLE corpora as its primary datasets while implementing and resolving the methodological limitations of all four companion papers.",
        font_half_pt=14,
        col_widths_twips=[1840, 1900, 3100, 3600],
        full_width=True,
    )

    doc.add_h2("F. Comparison criteria and scope of claimed extensions")
    doc.add_p(
        "Clear evaluation separates three dimensions: methodological representation, matched experimental validation, and software usability. BIOVYRA advances all three while keeping claims strictly scoped: v8's RMSE of 0.3412 is verified under 5×10-fold GDSC pair CV, Joint CCLE adaptation is verified on 96 strictly unseen CCLE cell lines, and Q25–Q75 classes and MC Dropout intervals are presented transparently as computational research indicators rather than clinical thresholds."
    )

    doc.add_h2("G. Research questions for an evidence-based follow-up evaluation")
    doc.add_p(
        "Five research questions structure our validation: RQ1 (Regression Equivalence and Gain) is verified by deterministic SHA-256 serving checks and 50-fold v1 to v8 progression (RMSE 0.4197 to 0.3412); RQ2 (Drug-Relative Classification Consistency) is verified across 37,732 OOF pairs (73.08% accuracy, 99.80% extreme-reversal safety); RQ3 (MC Dropout Error Association and Coverage) is verified on GDSC and CCLE holdouts (Spearman ρ = +0.2033; 56.30% uncalibrated vs. 91.86% calibrated coverage); RQ4 (Explanation Stability) is supported by exact 5-group Shapley enumeration and live IG-vs-SHAP agreement, with multi-seed perturbation stability planned next; and RQ5 (Web and API Reliability) is verified by 122 automated tests and live cloud deployment [25]."
    )

    doc.add_h2("H. Interpretation boundaries and responsible use")
    doc.add_p(
        "Pathway SHAP and Integrated Gradients attributions reflect statistical reliance within trained models rather than proven causal mechanisms. Likewise, cell-line IC50 estimates cannot capture pharmacokinetics, tumor microenvironment, toxicity, or patient medical history. BIOVYRA displays clear research-only notices across its web screens, REST responses, and PDF downloads so clinicians and researchers treat it strictly as a hypothesis-prioritization aid."
    )

    doc.add_h2("I. Reproducible head-to-head benchmarking protocol")
    doc.add_p(
        "All aligned GDSC and CCLE matrices, enriched biological feature bundles, trained serving checkpoints, verified v8 out-of-fold predictions with SHA-256 manifests, and reproducible Colab training notebooks are published openly in the BIOVYRA repository [25]. Every experiment enforces training-only scaling and quantiles, fixed random seeds, exact sample counts, and separated reporting of pair-level CV, unseen-cell splits, and cross-study transfer."
    )

    doc.add_h2("J. Comparative synthesis and interpretation of the literature")
    doc.add_p(
        "Synthesizing PathDSP [1], Wang et al. [21], Precily [22], PASO [23], and DeepCCDS [24] demonstrates that complementary views—chemical fingerprints, pathway-diffused mutations and CNVs, DiffRank and ssGSEA expression scores, and CRISPR driver essentiality—combine most effectively inside a leak-free ensemble. Operationalizing those findings inside BIOVYRA bridges the divide between offline research scripts and practical computational oncology analysis."
    )

    # =========================================================================
    # VI. LIMITATIONS AND FUTURE WORK
    # =========================================================================
    doc.add_h1("VI. LIMITATIONS AND FUTURE WORK")
    doc.add_p(
        "All models are trained and evaluated on 2D cancer cell-line screens (GDSC and CCLE) rather than primary patient tumors or clinical trials. While BIOVYRA v8 reaches GDSC's wet-lab assay replicate noise floor (MAE 0.2515, RMSE 0.3412), predicting completely unseen chemical scaffolds (leave-one-drug-out) remains more difficult than pair-level interpolation. On Streamlit Community Cloud's free tier, local SQLite history resets when the container restarts after inactivity, so multi-institution deployments should attach an external managed database."
    )
    doc.add_p(
        "BIOVYRA serves the curated 167-drug by 797-cell-line catalogue (and PathDSP-formatted 1,031-feature batch CSV and TSV uploads) rather than raw patient sequencing files. Because visual gauges can imply stronger certainty than data warrant, BIOVYRA always displays exact numerical −log₁₀(IC50), μM concentration assumptions, Q25–Q75 rules, and non-clinical notices alongside every gauge and PDF report.",
        lead_bold="LIMITATIONS OF THE EXTENSION. ",
    )
    doc.add_p(
        "IC50 is a concentration (lower means more potent), whereas PathDSP regresses y = −log₁₀(IC50) (higher means more potent, IC50 = 10⁻ʸ). To avoid conflicting signs, BIOVYRA standardizes all metrics, gauges, and z-scores strictly on −log₁₀(IC50): Z = (y − μd) / σd, so positive Z consistently indicates relative sensitivity and negative Z indicates relative resistance, paired with an explicit converter between natural-log IC50, −log₁₀(IC50), and micromolar units.",
        lead_bold="RESPONSE-SCALE CONSISTENCY. ",
    )
    doc.add_p(
        "Future work will focus on: (1) distilling the BIOVYRA v8 ensemble into a compact student model for sub-second CPU inference on novel unseen drugs; (2) applying split-conformal calibration to MC Dropout intervals across GDSC and CCLE; (3) expanding pathway catalogs to Reactome and KEGG; (4) connecting a persistent cloud database backend; and (5) conducting user-centered usability testing with oncology researchers alongside external validation on organoid and xenograft cohorts.",
        lead_bold="FUTURE EXPERIMENTS. ",
    )

    # =========================================================================
    # VII. CONCLUSION
    # =========================================================================
    doc.add_h1("VII. CONCLUSION")
    doc.add_p(
        "This paper presented BIOVYRA, an explainable pathway-enriched ensemble and interactive web platform extending PathDSP [1] with complementary biological methods from Wang et al. [21], Precily [22], PASO [23], and DeepCCDS [24]. Under PathDSP's exact 5×10-fold cross-validation across all 37,732 GDSC pairs, BIOVYRA v8 reaches RMSE = 0.3412 (improving on PathDSP's 0.35), MSE = 0.11645, MAE = 0.2515, R² = 0.9196, PCC = 0.9590, and Spearman ρ = 0.9385, with a sister-drug audit confirming saturation at GDSC's assay noise floor. Meanwhile, our Joint GDSC+CCLE adapted network cuts unseen-cell CCLE MAE by 70.1% (0.8862 to 0.2647 across 96 unseen cell lines), drug-specific Q25–Q75 classification achieves 73.08% 3-class accuracy with 99.80% extreme-reversal safety, and empirical MC Dropout audits quantify epistemic spread transparently. By pairing rigorous validation with an openly deployed web and API platform [25], BIOVYRA delivers an accurate, interpretable, and accessible workflow for computational oncology research."
    )

    # =========================================================================
    # ACKNOWLEDGMENT
    # =========================================================================
    doc.add_h1("ACKNOWLEDGMENT")
    doc.add_p(
        "This work extends the open-access PathDSP study by Tang and Gottlieb [1] (CC BY 4.0) and uses public pharmacogenomic resources from GDSC [2], CCLE and DepMap [3], [12], MSigDB [13], and STRING [14]. The authors thank the Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad (affiliated to Osmania University), for academic guidance and project support.",
        indent=False,
    )

    # =========================================================================
    # REFERENCES
    # =========================================================================
    doc.add_h1("REFERENCES")
    refs = [
        ("Y.-C. Tang and A. Gottlieb, “Explainable drug sensitivity prediction through cancer pathway enrichment,” Sci. Rep., vol. 11, 3128, 2021.", ["https://doi.org/10.1038/s41598-021-82612-7"]),
        ("W. Yang et al., “Genomics of Drug Sensitivity in Cancer (GDSC),” Nucleic Acids Res., vol. 41, pp. D955–D961, 2013.", ["https://www.cancerrxgene.org/"]),
        ("J. Barretina et al., “The Cancer Cell Line Encyclopedia enables predictive modelling of anticancer drug sensitivity,” Nature, vol. 483, pp. 603–607, 2012.", ["https://doi.org/10.1038/nature11003"]),
        ("M. P. Menden et al., “Machine learning prediction of cancer cell sensitivity to drugs based on genomic and chemical properties,” PLoS One, vol. 8, 2013.", ["https://doi.org/10.1371/journal.pone.0061318"]),
        ("L. Wang, X. Li, L. Zhang, and Q. Gao, “Improved anticancer drug response prediction in cell lines using matrix factorization with similarity regularization,” BMC Cancer, vol. 17, 513, 2017.", ["https://doi.org/10.1186/s12885-017-3500-5"]),
        ("H. Liu, Y. Zhao, L. Zhang, and X. Chen, “Anti-cancer drug response prediction using neighbor-based collaborative filtering with global effect removal,” Mol. Ther. Nucleic Acids, vol. 13, pp. 303–311, 2018.", ["https://doi.org/10.1016/j.omtn.2018.09.011"]),
        ("M. Li et al., “DeepDSC: a deep learning method to predict drug sensitivity of cancer cell lines,” IEEE/ACM Trans. Comput. Biol. Bioinform., 2019.", ["https://doi.org/10.1109/TCBB.2019.2919581"]),
        ("C. F. Schaefer et al., “PID: the Pathway Interaction Database,” Nucleic Acids Res., vol. 37, pp. D674–D679, 2009.", ["https://doi.org/10.1093/nar/gkn653"]),
        ("M. Yang et al., “Linking drug target and pathway activation for effective therapy using multi-task learning,” Sci. Rep., vol. 8, 8322, 2018.", ["https://doi.org/10.1038/s41598-018-25947-y"]),
        ("Y. Gal and Z. Ghahramani, “Dropout as a Bayesian approximation: representing model uncertainty in deep learning,” in Proc. ICML, 2016.", ["https://arxiv.org/abs/1506.02142"]),
        ("S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Proc. NeurIPS, 2017.", ["https://arxiv.org/abs/1705.07874"]),
        ("Broad Institute, DepMap Portal (20Q1 Public Release).", ["https://depmap.org/portal/download/"]),
        ("A. Liberzon et al., “Molecular Signatures Database (MSigDB) 3.0,” Bioinformatics, vol. 27, pp. 1739–1740, 2011.", ["https://www.gsea-msigdb.org/gsea/msigdb"]),
        ("D. Szklarczyk et al., “STRING v11: protein–protein association networks with increased coverage,” Nucleic Acids Res., vol. 47, pp. D607–D613, 2019.", ["https://string-db.org/"]),
        ("G. Landrum, RDKit: Open-Source Cheminformatics Software.", ["https://www.rdkit.org/"]),
        ("A. Paszke et al., “PyTorch: an imperative style, high-performance deep learning library,” in Proc. NeurIPS, 2019.", ["https://pytorch.org/"]),
        ("Streamlit Open-Source Framework Documentation.", ["https://streamlit.io/"]),
        ("M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic attribution for deep networks (Integrated Gradients),” in Proc. ICML, 2017.", ["https://arxiv.org/abs/1703.01365"]),
        ("S. Ramírez, FastAPI Web Framework Documentation.", ["https://fastapi.tiangolo.com/"]),
        ("Y.-C. Tang, PathDSP Original Source Code Repository.", ["https://github.com/TangYiChing/PathDSP"]),
        ("X. Wang, Z. Sun, M. T. Zimmermann, A. Bugrim, and J.-P. Kocher, “Predict drug sensitivity of cancer cells with pathway activity inference,” BMC Med. Genomics, vol. 12, suppl. 1, art. 15, 2019.", ["https://doi.org/10.1186/s12920-018-0449-4"]),
        ("S. Chawla et al., “Gene expression based inference of cancer drug sensitivity (Precily),” Nature Commun., vol. 13, art. 5680, 2022.", ["https://doi.org/10.1038/s41467-022-33291-z"]),
        ("Y. Wu, M. Chen, and Y. Qin, “Anticancer drug response prediction integrating multi-omics pathway-based difference features and multiple deep learning techniques (PASO),” PLOS Comput. Biol., vol. 21, e1012905, 2025.", ["https://doi.org/10.1371/journal.pcbi.1012905"]),
        ("J. Wu et al., “DeepCCDS: Interpretable Deep Learning Framework for Predicting Cancer Cell Drug Sensitivity through Characterizing Cancer Driver Signals,” Adv. Sci., vol. 12, art. 2416958, 2025.", ["https://doi.org/10.1002/advs.202416958"]),
        ("R. Vaishnavi Naga Sai, A.V.S. Sharvani, A. Sreeja, S. Sahasra, and S.P. Sanjana, “BIOVYRA: Computational Oncology Studio — Live Platform, Source Code, and Reproducible Benchmarks,” Streamlit Cloud & GitHub, 2026. Live:", [LIVE_URL, GITHUB_URL]),
    ]
    for idx, (txt, urls) in enumerate(refs, start=1):
        doc.add_reference(idx, txt, urls)

    doc.save(OUT_DOCX)
    print(f"Generated IEEE DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_paper()
