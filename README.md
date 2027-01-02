# BIOVYRA — Computational Oncology Studio
### Multi-Kernel Pathway-Enriched Ensemble Modeling and Source-Calibrated Adaptation for Cancer Drug Sensitivity Prediction

- **Live Deployed Web Platform:** [https://biovyra.streamlit.app](https://biovyra.streamlit.app)
- **GitHub Repository:** [https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction](https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction)
- **Authors:** R. Vaishnavi Naga Sai & A.V.S. Sharvani (Dept. of CSE, Keshav Memorial Engineering College, Uppal, Hyderabad)

**BIOVYRA** is a pathway-enriched cancer drug sensitivity modeling framework and research web/API studio extending **PathDSP** (Tang & Gottlieb, *Scientific Reports* 2021) with biological representations and evaluation controls informed by **DrEval** (Bernett et al., *Nature Communications* 2026), **Xia et al.** (*Briefings in Bioinformatics* 2022), **DeepCCDS** (Wu et al., *Adv. Sci.* 2025), **PASO** (Wu et al., *PLOS Comput. Biol.* 2025), **Precily** (Chawla et al., *Nature Comm.* 2022), and **Wang et al.** (*BMC Med. Genomics* 2019).

> **Research Scope Notice:** BIOVYRA is a cell-line computational oncology decision-support tool for **in silico screening and computational hypothesis prioritization**. It does not model in-vivo pharmacokinetics, toxicity, or patient outcomes and is **not** clinically validated.

---

## Q1-Revised Scientific Benchmark Results (100% Out-of-Fold / Held-Out Data, SHA-256 Verified)

All headline benchmarks are strictly separated by validation protocol, cohort identity, and model tier (`experiments/X01..X16/`).

### 1. Matched 144-Drug GDSC Pair-Interpolation Benchmark (`37,732` Pairs · 144 Drugs × 319 Cell Lines)

| Model / Benchmark | Protocol & Scope | MAE (↓) | RMSE (↓) | R² (↑) | Within-Drug R² | PCC (↑) | Spearman (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Historical PathDSP [1] (Non-Matched Context)* | *Published 5×10 CV (153 drugs, 2 decimals)* | *`0.24 ± 0.02`* | *`0.35 ± 0.02`* | *`0.92`* | *—* | *`0.96`* | *—* |
| Additive Drug + Cell Ridge (`X7` DrEval Control) | Repeat-1 10-Fold CV (`37,732` pairs) | `0.3787` | `0.5085` | `0.8216` | `0.3969` | `0.9064` | `0.8728` |
| CatBoost (`1,031` PathDSP features, `X7`) | Repeat-1 10-Fold CV (`37,732` pairs) | `0.3476` | `0.4666` | `0.8498` | `0.4922` | `0.9220` | `0.8912` |
| XGBoost (`1,031` PathDSP features, `X7`) | Repeat-1 10-Fold CV (`37,732` pairs) | `0.3387` | `0.4557` | `0.8567` | `0.5157` | `0.9257` | `0.8953` |
| Biased ALS Matrix Factorization (`r=20`, `X7`) | Repeat-1 10-Fold CV (`37,732` pairs) | `0.2960` | `0.4022` | `0.8884` | `0.6227` | `0.9428` | `0.9179` |
| Matched PathDSP Author FNN (`144` drugs) | Repeat-1 10-Fold CV (`37,732` pairs) | `0.2783` | `0.3780` | `0.9014` | — | `0.9494` | `0.9259` |
| Tier-2 Online Serving FNN (`artifacts/model.pt`) | GDSC 80/20 Holdout (`7,547` test pairs) | `0.3097` | `0.4197` | `0.8800` | — | `0.9385` | `0.9144` |
| BIOVYRA v7 (Single-Repeat Mean ± SD) | 5×10-Fold CV (5 single repeats, seeds 42–46) | `0.2564 ± 0.0005` | `0.3482 ± 0.0006` | `0.9163` | — | `0.9573` | `0.9363` |
| BIOVYRA v7 (5× Bagged OOF, No Aux9) | 5×10-Fold Bagged Consensus (`37,732` OOF) | `0.2521` | `0.3423` | `0.9191` | `0.7267` | `0.9587` | `0.9384` |
| **BIOVYRA v8 Offline 5×10-Fold Ensemble** | **5×10-Fold Bagged OOF + Aux9 + Matérn (`37,732`)** | **`0.2515`** | **`0.3412`** | **`0.9196`** | **`0.7284`** | **`0.9590`** | **`0.9385`** |

*All `v8` improvements over the 8 DrEval baselines are statistically significant under two-way drug × cell cluster bootstrap (`B = 2,000`, `p = 0.0005`; `experiments/X08_stats/`). Exploratory cross-compound sister-drug residual correlations (`experiments/X16_sister/`) are reported strictly as an exploratory diagnostic — all prior claims of experimental assay noise-floor saturation have been formally withdrawn.*

### 2. Strict Inductive Cold-Start Generalization (`X6` · Zero Aux9 & Zero Response History)

| Cold-Start Regime (`3-Fold GroupKFold`) | Eval Pairs | Entity Mean RMSE | PathDSP FNN RMSE | CatBoost RMSE | **Inductive BIOVYRA RMSE** | **Inductive BIOVYRA R²** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cell-Blind** (Unseen cell lines) | `37,732` | `0.6577` | `0.6210` | `0.5843` | **`0.5678`** (`p=0.0005`) | **`0.7775`** |
| **Cancer-Lineage-Blind** (Unseen tissues) | `37,732` | `0.6756` | `0.6554` | `0.6063` | **`0.5906`** (`p=0.0005`) | **`0.7593`** |
| **Drug-Blind** (Unseen compounds) | `37,732` | `1.1297` | `1.1165` | `1.1288` | **`1.0561`** (`p=0.022`) | **`0.2304`** |
| **Both-Blind** (Unseen drug × unseen cell) | `12,582` | `1.2060` | `1.1831` | `1.1717` | **`1.1189`** (`p=0.033`) | **`0.1367`** |
| **Chemical-Cluster-Blind** (109 Morgan clusters) | `37,732` | `1.1465` | `1.2332` | `1.1612` | **`1.1383`** (`p=0.0005`) | **`0.1058`** |

### 3. Matched Biologically Disjoint CCLE Transfer (`X4`, `X5`, `X14` · `74` Confirmed Disjoint Cells, `1,641` Pairs)

Canonical DepMap `Model.csv` reconciliation maps `797` source IDs (`319` GDSC + `478` CCLE) to **`762` unique biological cell lines** (`35` shared). On the frozen **74 confirmed biologically disjoint CCLE test cells (`1,641` pairs; `57.0%` right-censored at `8 µM`)**:
- **Zero-Shot GDSC FNN:** MAE `0.8792`, RMSE `1.0670`, R² `−0.6359`
- **CCLE Per-Drug Train Mean:** MAE `0.2857`, RMSE `0.4435`, R² `0.7174`
- **Naive Pooled GDSC+CCLE FNN:** MAE `0.2771`, RMSE `0.4274`, R² `0.7375`
- **CCLE-Only FNN:** MAE `0.2602`, RMSE `0.4216`, R² `0.7446`
- **GDSC Fine-Tuned on CCLE:** MAE `0.2648`, RMSE `0.4206`, R² `0.7458`
- **Source-Calibrated Joint GDSC+CCLE (50/50):** MAE `0.2623`, **RMSE `0.4188`**, **R² `0.7480`**, **PCC `0.8693`** (saved serving checkpoint 75/25: RMSE `0.4278`, R² `0.7370`)

### 4. Uncertainty Calibration, Explanation Fidelity, & Biological Cohorts (`X10`–`X13`)
- **Disjoint Split-Conformal Calibration (`X10`):** Corrects raw 30-pass MC Dropout undercoverage (`39.4% / 48.7% / 55.6%`) to **`80.9% / 90.5% / 95.1%`** (Serving FNN MC-Normalized) and **`80.0% / 89.3% / 94.4%`** (BIOVYRA v8 OOF) at 80%/90%/95% nominal levels.
- **Attribution Fidelity & Sanity (`X11`):** 32-step Integrated Gradients mean completeness error `0.0068`, top-10 masking shifts predictions `7.35×` more than random-10 masking (`p = 2.9×10⁻³³`), full-network weight randomization collapses signed Spearman to `−0.011`.
- **4 Pre-Registered CRISPR Biomarker Cohorts (`X12`):** Trametinib/MAPK (`q=0.0089`), Afatinib/EGFR-ERBB2 (`q=8.0×10⁻⁶`), Navitoclax/BCL2-BCL2L1 (`q=0.0152`), and AZD4547/FGFR (`q=0.0343`) all show concordant sensitivity gains in predicted and measured responses (with verified `HSC-39` `FGFR2 = −1.6171` single-case audit).
- **In Silico Prioritization (`X13`):** Per-cell drug ranking `Precision@10 = 0.839`, `NDCG@10 = 0.976`; within-drug cell-line prioritization `Precision@10 = 0.488` vs. `0.023` Drug Mean and `0.216` Additive.

---

## Two-Tier Architecture (Strict Offline vs. Online Separation)

1. **Tier 1 — Offline `BIOVYRA v8` 5×10-Fold Ensemble (`outputs_v8_local/`):** 50-fold matrix-completion OOF table (`RMSE 0.3412`) displayed in Predict, Overview, and Evaluation strictly as an offline out-of-fold lookup.
2. **Tier 2 — Online Serving FNN (`artifacts/model.pt`, 9 MB) & Joint GDSC+CCLE FNN (`artifacts/ccle_adapted/model.pt`, 9 MB):** Powers real-time CPU inference (median `232 ms` / 1 pair, `1.03 s` / 144-drug single-cell in silico screen), 30-pass MC Dropout + conformal intervals, exact 5-group SHAP, Integrated Gradients, and FastAPI `/v1/predict`.

---

## Quick Start & Reproduction

```powershell
git clone https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction.git
cd drug-sensitivity-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Run all `123` automated functional tests:
```powershell
python -m unittest discover -s tests -q
```

Reproduce the complete Q1 experimental audit suite (`X1–X16`, `A1–A14`), manuscripts (`docs/Biovyra_IEEE_Research_Paper.docx` and `docs/Biovyra_Single_Column_Research_Paper.docx`), and point-by-point reviewer response (`docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx`):
```powershell
python scripts/q1_phase1_identity_and_leakage.py
python scripts/q1_phase2_baselines_and_ablation.py
python scripts/q1_phase3_ccle_and_sensitivity.py
python scripts/q1_phase4_coldstart.py
python scripts/q1_phase5_stats_subgroups_conformal.py
python scripts/q1_phase6_explain_biology_ranking.py
python scripts/q1_m40_latency_benchmark.py
python scripts/generate_q1_revised_paper.py
python scripts/generate_reviewer_response.py
```

---

## Repository Artifacts & Upstream Licensing

- `docs/Biovyra_IEEE_Research_Paper.docx` (2-column IEEE) & `docs/Biovyra_Single_Column_Research_Paper.docx` (1-column journal copy) + `docs/paper_figures_q1/fig1..fig9.png` — Q1-revised manuscripts & 9 visually verified 300-DPI figures.
- `docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx` — Complete point-by-point response letter mapping `C1–C10`, `M1–M47`, `N1–N16`, `X1–X16`, and `A1–A14`.
- `experiments/X01_matched/` through `experiments/X16_sister/` — Complete auditable CSV/JSON evidence manifests.
- `app_data/pathdsp_core.zip` & `app_data/pathdsp_v7_bio_bundle.zip` — Derived processed feature packages (raw multi-hundred-MB upstream DepMap/GDSC/CCLE CSVs exceed GitHub's 100 MB limit and remain governed by their respective upstream public licenses: PathDSP MIT, Broad DepMap CC-BY-4.0, GDSC/Sanger, MSigDB).
- `artifacts/` (`model.pt`, `ccle_adapted/model.pt`, manifests & metadata) & `outputs_v8_local/`.
