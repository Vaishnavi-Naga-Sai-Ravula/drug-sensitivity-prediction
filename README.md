# Biovyra — Computational Oncology Studio
### Explainable Cancer Drug Sensitivity Prediction Through Multi-Omic Pathway Enrichment

- **Live Deployed Web Platform:** [https://biovyra.streamlit.app](https://biovyra.streamlit.app)
- **GitHub Repository:** [https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction](https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction)

**Biovyra** is a full-stack, research-grade precision oncology platform built on **PathDSP** (Tang & Gottlieb, *Scientific Reports* 2021) and extended with the core biological methods and limitation resolutions of **four additional peer-reviewed papers**: **DeepCCDS** (Wu et al., *Adv. Sci.* 2025), **PASO** (Wu et al., *PLOS Comput. Biol.* 2025), **Precily** (Chawla et al., *Nature Comm.* 2022), and **Wang et al.** (*BMC Med. Genomics* 2019).

> **Research Scope Notice:** Biovyra is a cell-line computational oncology decision-support tool for research and wet-lab hypothesis prioritization. It is **not** validated for clinical diagnosis, patient treatment selection, or dosing.

---

## Verified Benchmark Results (100% Out-of-Fold / Held-Out Test Data, SHA-256 Verified)

All headline metrics are computed **strictly on unseen test / out-of-fold data only** (never on training data), with zero data leakage and SHA-256 evidence manifests.

### 1. GDSC Primary Benchmark (`37,732` Drug–Cell Pairs · 144 Drugs × 319 Cell Lines)

| Model / Benchmark | Protocol | MAE (↓) | MSE (↓) | RMSE (↓) | R² (↑) | PCC (↑) | Spearman (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` Live Serving FNN (`artifacts/model.pt`) | GDSC 80/20 Random Pair Holdout (`7,547` test pairs) | `0.3097` | `0.17613` | `0.4197` | `0.8800` | `0.9385` | `0.9144` |
| Reproduced Exact PathDSP Author FNN | GDSC 10-Fold CV (`37,732` OOF pairs) | `0.2783` | `0.14288` | `0.3780` | `0.9014` | `0.9494` | `0.9259` |
| `Super v5+v6` Bi-Level EB Ensemble | GDSC 10-Fold CV (`37,732` OOF pairs) | `0.2560` | `0.12074` | `0.3475` | `0.9167` | `0.9574` | `0.9365` |
| `Biovyra v7` 5-Paper Fusion (`5×10` CV) | GDSC 5×10-Fold CV (`50` folds, `37,732` OOF pairs) | `0.2521` | `0.11717` | `0.3423` | `0.9191` | `0.9587` | `0.9384` |
| **`Biovyra v8` Champion Super-Ensemble** | **GDSC 5×10-Fold CV + Aux9 + Matérn-3/2 (`37,732` OOF)** | **`0.2515`** | **`0.11645`** | **`0.3412`** | **`0.9196`** | **`0.9590`** | **`0.9385`** |
| **Biovyra v8 (2-Decimal Paper Format)** | **Exact PathDSP Table 1 Format** | **`0.25`** | **`0.12`** | **`0.34`** | **`0.92`** | **`0.96`** | **`0.94`** |
| PathDSP Paper Reference (Table 1) | Published 5×10-Fold CV (153 drugs, 2 decimals) | `0.24 ± 0.02` | `0.1225`* | `0.35 ± 0.02` | `0.92` | `0.96` | — |

*\*`0.1225 = 0.35²` implied MSE. On identical-mechanism sister drugs (`I-BET-762 ↔ OTX015 r = −0.301`, `PD0325901 ↔ Trametinib r = −0.260`, `Vinblastine ↔ Vinorelbine r = −0.257`, `Docetaxel ↔ Paclitaxel r = −0.250`, `ABT737 ↔ Navitoclax r = −0.230`), `v8` residuals exhibit negative correlation, confirming saturation of shared biological signal at GDSC's wet-lab assay replicate noise floor.*

### 2. CCLE Cross-Study & Strict Unseen Cell-Line Evaluation (`10,602` Pairs · 23 Drugs × 478 Cell Lines)

| Evaluation Design | Split Type | Test Pairs | MAE (↓) | RMSE (↓) | R² (↑) | PCC (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| GDSC-only Serving FNN → CCLE External Transfer | **Strict Cross-Study Split** (`GDSC → CCLE`, 0 CCLE train rows) | `10,602` | `0.8862` | `1.0849` | `−0.5235` | `0.5835` |
| **Joint GDSC+CCLE Adapted FNN** (`artifacts/ccle_adapted/`) | **Strict Unseen Cell-Line Split** (`96` completely unseen CCLE cells, 0% cell overlap) | **`2,134`** | **`0.2647`** | **`0.4356`** | **`0.7318`** | **`0.8598`** |

---

## Two-Tier Live Architecture (All 3 Models Integrated Live in Biovyra)

1. **`Biovyra v8` Champion Super-Ensemble (`outputs_v8_local/`)** — Highlighted live at the top of **Predict** (with `v8 −log₁₀(IC50)`, `IC50 µM`, unified `−log₁₀(IC50)` **Relative Z-score**, live **IC50 & Q25–Q75 Gauge**, and error delta vs. single FNN) and at the top of **Overview** & **Evaluation**. Combines Differential Bi-Axial Attention, PASO-DeepCCDS Net, PathDSP Author FNN, Multi-Kernel ARD-DD (Matérn-3/2, Laplace, RBF, Huber-IRLS, SVR), EASE, LightGBM-L1, XGBoost-L2, CatBoost-MAE, and Bi-Level Empirical Bayes stacking.
2. **Real-Time GDSC Serving FNN (`artifacts/model.pt`, 9 MB)** — `1031 → 1000 → 800 → 500 → 100 → 1` (`ELU`, `Dropout 0.1`, `MSELoss`, `AdamW`), powering sub-second CPU predictions, 30-pass **Monte Carlo Dropout** uncertainty, **exact 5-group SHAP** Impact Bars & Waterfalls, **144-drug wet-lab screening**, and novel untested pairs.
3. **Joint GDSC+CCLE Source-Calibrated FNN (`artifacts/ccle_adapted/model.pt`, 9 MB)** — Automatically routed for all CCLE and cross-source queries, resolving PathDSP's CCLE `8 µM` assay-cap domain shift (`MAE 0.8862 → 0.2647`).

---

## Five-Paper Research Integration & Solved Limitations

| Paper | Implemented Methods in Biovyra | Limitation Resolved |
| :--- | :--- | :--- |
| **PathDSP (2021)** | 1,031 multi-omic pathway features, 4-layer ELU FNN, exact 5-group & feature SHAP, 5×10-fold CV | Added 30-pass MC Dropout uncertainty, Q25–Q75 gauges, CCLE adaptation, `v8` Super-Ensemble, live 3D Web/API Studio |
| **DeepCCDS (2025)** | DepMap CRISPR driver & target-gene essentiality, denoising encoders (`GatedPathDAE`), Gauss-Legendre **Integrated Gradients (IG)** | Added live **IG-vs-SHAP agreement audit**, MC stability intervals, and interactive web/API tools |
| **PASO (2025)** | Aligned 196-pathway drug–cell interactions, **Mann–Whitney U + BH-FDR**, live **Log-Likelihood G-test** for mutation/CNV enrichment | Added unified `ln(IC50) ↔ −log₁₀(IC50) ↔ µM` scale bridge, Q25/Q75 bands, and real-time uncertainty |
| **Precily (2022)** | Executable **ssGSEA** expression pathway scorer + recovered 196-pathway RNA-seq scores | Fused RNA-seq with MUT-Net, CNV-Net, DG-Net, and DepMap CRISPR rather than expression-only features |
| **Wang et al. (2019)** | Unified executable **4-Method Pathway Scorer** (**DiffRank**, **Pathway Z-score**, **PLAGE SVD PC1**, **Mann–Whitney U**) | Replaced per-drug linear Elastic Net with pan-drug nonlinear deep + kernel ensembles (`DiffRank_196` top modality) |

---

## Key Platform Features

- **Interactive 3D WebGL Studio & 60-FPS Orbit Visualizations:** 6 interactive 3D scenes (`ui/studio.html`), plus real-time 60-FPS `▶ Orbit 3D / ⏸ Pause / ⟳ Reset` across 3D Wet-Lab Candidate Landscapes, 3D Cancer-Tissue Cohorts, 3D Error Terrain, 3D Molecular Conformers, 3D SHAP & Drug–Gene Evidence Networks, and 3D Neural Architecture.
- **Complete 7-Workspace Clinical-Reference UI (Dark & Light Modes):**
  1. `Overview` — Live Command Center, Telemetry Strip, Readiness Ribbon, and `Biovyra v8` Benchmark Showcase.
  2. `Predict` — Smart **Cancer Tissue / Lineage / Disease & Keyword Filtering** (e.g., search `skin`, `melanoma`, `lung`, `MCF-7`), highlighted **`Biovyra v8`** card + **Z-score & IC50/Q25–Q75 Gauge**, Live FNN + Wet-Lab Comparison, 30-pass MC Dropout Stability, Dual-Mode SHAP (`Impact Bars` & `Waterfall`), 1-Click PDF Brief, Multi-Drug & Multi-Cell Comparisons, Tissue-Filtered Cell-Line Ranking, and 144-Drug Wet-Lab Screening.
  3. `Explorer` — Filterable 48,334-pair GDSC+CCLE browser with Cancer Tissue/Lineage, Disease Type, and Keyword filtering plus 1-click jump to Predict.
  4. `Evaluation` — `Biovyra v8` Top Showcase, GDSC/CCLE Holdout & Unseen-Cell Audits, 3D Error Landscape, and downloadable HTML/PDF/ZIP evidence bundles.
  5. `Explainability` — Exact 5-Group SHAP, Gradient SHAP, DeepCCDS Integrated Gradients, IG-vs-SHAP audit, and 3D pathway networks.
  6. `History` — Persistent multi-user SQLite WAL history (`app_data/biovyra_studio.db`, auto-created on startup) with PBKDF2-HMAC-SHA256 passkey auth (`Member Access`, `Register Lab Profile`, and instant `Explore as Guest`).
  7. `Methods & deploy` — Executable 5-paper workflows (Precily ssGSEA, PASO G-test, 4-Method Wang+PASO Pathway Scoring, live Sanger metadata) + FastAPI/Docker deployment notes.
- **Production REST API (`api.py`) & Docker Support (`Dockerfile`):** `/health/live`, `/health/ready`, `/v1/intended-use`, `/v1/predict`, `/v1/model-card`, **123 passing automated tests**, and a verified **128,317-pair catalog routing audit** (`0` errors).

---

## Quick Start (Local Windows / Linux / macOS)

```powershell
git clone https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction.git
cd drug-sensitivity-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Optional FastAPI service:
```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

Run the full automated verification suite (`123` tests):
```powershell
python -m unittest discover -s tests -q
```

Reproduce all six journal-validation tasks (per-drug mean baseline, FastAPI exact equivalence `4.77×10⁻⁷`, Q25–Q75 confusion matrices with specificity & balanced accuracy, `T = 10/30/50/100` MC Dropout sweep, functional test matrix & CPU latencies, and 6 held-out case studies):
```powershell
python scripts/run_paper_validation_suite.py
```

Regenerate the complete IEEE two-column manuscript (`docs/Biovyra_IEEE_Research_Paper.docx`, 10 tables, 9 empirical 300-DPI figures including live cloud UI evidence):
```powershell
python scripts/generate_ieee_paper.py
```

---

## Repository Data Packaging, Paper Artifacts & Raw Source Archives

All processed datasets, trained serving checkpoints, biological bundles, paper validation evidence, supplementary UI/PDF/API artifacts, and verified `v8` predictions required to run **100% of Biovyra, the API, all 123 tests, the 6-task + drug-blind validation audit, and Colab training notebooks** are included directly in this repository:
- `docs/Biovyra_IEEE_Research_Paper.docx` & `docs/paper_figures/fig1..fig9.png` — Complete IEEE manuscript & 9 empirical 300-DPI figures.
- `docs/supplementary_evidence/` — Task 4 evidence pack: live `https://biovyra.streamlit.app` UI screenshots (`ui_01..ui_03.jpg`), real exported PDF reports (`BIOVYRA_Sample_Report_Afatinib_SIDM00003.pdf`, `BIOVYRA_HeldOut_Report_Bortezomib_SIDM00406.pdf`), and real FastAPI `/v1/predict` & `/v1/model-card` JSON payloads.
- `docs/papers/PathDSP_Base_Paper_Tang_Gottlieb_2021.pdf` — Open-access (CC BY 4.0) PathDSP base research paper.
- `scripts/run_paper_validation_suite.py`, `scripts/run_drug_blind_and_evidence_pack.py`, & `outputs/reviewer_validation_audit.json` — Reproducible empirical validation audit (regression CIs, per-drug baseline, drug-blind 29-unseen-drug split, Q25–Q75 specificity & balanced accuracy, `T = 10/30/50/100` MC sweep, API/PDF parity & latency, 6 held-out case studies).
- `app_data/pathdsp_core.zip` (`5.25 MB`) — All 12 aligned GDSC & CCLE response + feature matrices (`48,334` pairs).
- `app_data/pathdsp_v7_bio_bundle.zip` (`17.50 MB`) — Enriched 4-paper biological features (DepMap CRISPR, Rebuilt-196 RNA-seq, cancer lineage, drug–gene evidence).
- `artifacts/` (`model.pt`, `ccle_adapted/model.pt`, manifests & metadata).
- `outputs_v8_local/` (`out_of_fold_predictions_v8.csv`, `v8_summary.json`, `pooled_metrics.csv`, SHA-256 `evidence_manifest.json`).
- All Colab GPU training notebooks (`PathDSP_v3` → `PathDSP_v7_PaperFusion_Colab_GPU.ipynb`) and local training/fusion scripts (`train.py`, `train_v2.py` → `train_v7_paper_fusion.py`, `run_v8_aux9_local_fusion.py`).

Multi-hundred-megabyte raw upstream public source files (`OmicsCNGeneMC_WES.csv` 1.33 GB, `OmicsSomaticMutations.csv` 580 MB, `CRISPRGeneEffect.csv` 440 MB, `CRISPRGeneDependency.csv` 432 MB, `OmicsCNGeneWGS.csv` 409 MB, `9606.protein_name.links.v11.0.pkl` 311 MB, raw `input.txt` 593 MB) exceed GitHub's 100 MB per-file limit and are excluded via `.gitignore`; all features derived from them are already packaged losslessly inside `app_data/pathdsp_core.zip` and `app_data/pathdsp_v7_bio_bundle.zip`.

---

## Attribution

Base methodology and processed GDSC/CCLE pathway tables: Tang & Gottlieb, *"Explainable drug sensitivity prediction through cancer pathway enrichment,"* **Scientific Reports** 11, 3128 (2021) (MIT License preserved in `PathDSP-main/`).
Extended with methods from Wu et al. (*Adv. Sci.* 2025, DeepCCDS), Wu et al. (*PLOS Comput. Biol.* 2025, PASO), Chawla et al. (*Nature Comm.* 2022, Precily), and Wang et al. (*BMC Med. Genomics* 2019).
