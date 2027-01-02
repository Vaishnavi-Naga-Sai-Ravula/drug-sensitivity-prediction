# BIOVYRA — Computational Oncology Studio
### Multi-Kernel Pathway-Enriched Ensemble Modeling and Source-Calibrated Adaptation for Cancer Drug Sensitivity Prediction

- **Live Deployed Web Platform:** [https://biovyra.streamlit.app](https://biovyra.streamlit.app)
- **GitHub Repository:** [https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction](https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction)
- **Authors:** R. Vaishnavi Naga Sai & A.V.S. Sharvani (Dept. of CSE, Keshav Memorial Engineering College, Uppal, Hyderabad)

**BIOVYRA** is a pathway-enriched cancer drug sensitivity modeling framework and research web/API studio extending **PathDSP** (Tang & Gottlieb, *Scientific Reports* 2021) with biological representations and evaluation controls informed by **DrEval** (Bernett et al., *Nature Communications* 2026, `doi:10.1038/s41467-026-72903-w`), **OmicsDRP** (Ok et al., *Comput. Struct. Biotechnol. J.* 2026, `doi:10.34133/csbj.0259`), **Xia et al.** (*Briefings in Bioinformatics* 2022), **DeepCCDS** (Wu et al., *Adv. Sci.* 2025), **PASO** (Wu et al., *PLOS Comput. Biol.* 2025), **Precily** (Chawla et al., *Nature Comm.* 2022), and **Wang et al.** (*BMC Med. Genomics* 2019).

> **Research Scope Notice:** BIOVYRA is a cell-line computational oncology decision-support tool for **in silico screening and computational hypothesis prioritization**. It does not model in-vivo pharmacokinetics, toxicity, or patient outcomes and is **not** clinically validated.

---

## Final Q1-Revised Scientific Benchmark Results (100% Out-of-Fold / Held-Out Data)

All headline benchmarks are strictly separated by validation protocol, cohort identity, and model tier (`experiments/E01_leakage/` through `experiments/E08_biomarker_ranking/`). An end-to-end label-corruption audit (`E1`) verifies exact **`0.00e+00`** final prediction drift across all learners and inner-OOF meta-stacking when outer-test labels are shuffled and shifted by `+50.0` (`13/13` checks passed).

### 1. Matched 5×10-Fold GDSC Pair-Interpolation Benchmark (`E2` · `37,732` Pairs, 50 Outer Folds)

| Model / Benchmark | Protocol & Scope | Single-Rep RMSE (Mean ± SD) | 5×Bag RMSE (↓) | 5×Bag MAE (↓) | R² (↑) | Within-Drug R² | Median Per-Drug r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Historical PathDSP [1] (Non-Matched Context)* | *Published 5×10 CV (153 drugs, 2 decimals)* | *`0.35 ± 0.02`* | *—* | *`0.24 ± 0.02`* | *`0.92`* | *—* | *—* |
| Drug Mean | 5×10-Fold CV (`37,732` pairs) | `0.6576 ± 0.0001` | `0.6575` | `0.5067` | `0.7016` | `−0.0084` | `0.0000` |
| Additive Drug + Cell Ridge | 5×10-Fold CV (`37,732` pairs) | `0.5083 ± 0.0001` | `0.5080` | `0.3783` | `0.8219` | `0.3980` | `0.6752` |
| Inductive KRR (Base-5, `1,031`) | 5×10-Fold CV (`37,732` pairs) | `0.4730 ± 0.0007` | `0.4707` | `0.3490` | `0.8471` | `0.4832` | `0.7204` |
| CatBoost (Base-5, `1,031`) | 5×10-Fold CV (`37,732` pairs) | `0.4672 ± 0.0003` | `0.4635` | `0.3449` | `0.8518` | `0.4989` | `0.7263` |
| CatBoost (Enriched Bio) | 5×10-Fold CV (`37,732` pairs) | `0.4639 ± 0.0007` | `0.4599` | `0.3422` | `0.8541` | `0.5087` | `0.7306` |
| Inductive KRR (Enriched Bio) | 5×10-Fold CV (`37,732` pairs) | `0.4625 ± 0.0006` | `0.4595` | `0.3404` | `0.8543` | `0.5074` | `0.7310` |
| XGBoost (Base-5, `1,031`) | 5×10-Fold CV (`37,732` pairs) | `0.4572 ± 0.0008` | `0.4489` | `0.3324` | `0.8610` | `0.5299` | `0.7393` |
| PathDSP FNN (`1,031`, 16-ep OneCycleLR) | 5×10-Fold CV (`37,732` pairs; GPU 150-ep Rep-1: `0.3780`) | `0.4097 ± 0.0011` | `0.3977` | `0.2939` | `0.8908` | `0.6311` | `0.7931` |
| Biased ALS Matrix Factorization (`r=20`) | 5×10-Fold CV (`37,732` pairs) | `0.4030 ± 0.0015` | `0.3847` | `0.2817` | `0.8979` | `0.6550` | `0.8165` |
| ARD Multi-Kernel (No Aux9, `198 s`) | 5×10-Fold CV (`37,732` pairs) | `0.3611 ± 0.0013` | `0.3516` | `0.2584` | `0.9147` | `0.7117` | `0.8374` |
| ARD Multi-Kernel (+Aux9, `198 s`) | 5×10-Fold CV (`37,732` pairs) | `0.3579 ± 0.0012` | `0.3489` | `0.2564` | `0.9160` | `0.7160` | `0.8394` |
| BIOVYRA v7 (5× Bagged OOF, No Aux9) | 5×10-Fold Bagged Consensus (`37,732` OOF) | `0.3482 ± 0.0006` | `0.3423` | `0.2521` | `0.9191` | `0.7269` | `0.8473` |
| **BIOVYRA v8 Offline 5×10-Fold Ensemble** | **5×10-Fold Bagged OOF + Aux9 (`37,732`)** | **—** | **`0.3412`** | **`0.2515`** | **`0.9196`** | **`0.7285`** | **`0.8490`** |

*All 15 key paired comparisons pass two-way drug × cell cluster bootstrap (`B = 2,000`) with Holm-Bonferroni correction (`p_holm ≤ 0.020`). Under random matrix thinning from `73.9%` down to `18.5%` density (`E3`), ARD Multi-Kernel retains substantial error reductions over Biased ALS (`0.4747` vs. `0.5051`) and Additive controls (`0.5195`), and the Aux9 gain scales 3.6× under sparsity (`−0.0028` → `−0.0100`). Controlled ablations (`E4`) confirm multi-kernel synergy over every single kernel (`p < 0.001`) while candidly reporting inconclusive isolated CRISPR drop in interpolation (`p = 0.537`) and inconclusive differential vs. standard attention (`p = 0.378`).*

### 2. Repeated Strict Inductive Cold-Start Generalization (`E5` · Zero Aux9 & Zero Response History)

| Cold-Start Regime (`All 37,732 Pairs`) | Repeats | Entity Mean RMSE | PathDSP FNN RMSE | CatBoost RMSE | **Inductive BIOVYRA RMSE** | **Inductive BIOVYRA R²** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cell-Blind** (Unseen cell lines) | 3 Rep | `0.6581 ± 0.0005` | `0.6260 ± 0.0048` | `0.5924 ± 0.0044` | **`0.5767 ± 0.0014`** (`p=0.001`) | **`0.7704`** |
| **Cancer-Lineage-Blind** (Unseen tissues) | Fixed | `0.6756` | `0.6554` | `0.6041` | **`0.5938`** (`p≤0.005`) | **`0.7566`** |
| **Drug-Blind** (Unseen compounds) | 3 Rep | `1.1325 ± 0.0017` | `1.1604 ± 0.0365` | `1.1337 ± 0.0168` | **`1.0910 ± 0.0274`** (`p=0.005`) | **`0.1782`** |
| **Both-Blind** (Full 3×3 Grid, 9 intersections) | Full Grid | `1.2093` | `1.1743` | `1.2007` | **`1.1235`** (`p=0.007`) | **`0.1290`** |
| **Chemical-Cluster-Blind** (`t=0.50`, `k=133`) | 3 Rep | `1.1422 ± 0.0080` | `1.2039 ± 0.0422` | `1.1404 ± 0.0211` | **`1.0985 ± 0.0201`** (`p≤0.030`) | **`0.1670`** |
| **Chemical-Cluster Sensitivity** (`t=0.70`, `k=76`) | 1 Rep | `1.1347` | `1.2800` | `1.1476` | **`1.0930`** (`p=0.014`) | **`0.1753`** |

*Unseen-drug and both-blind generalization remains modest (`R² = 0.129–0.188`), reflecting the fundamental challenge of out-of-distribution compound extrapolation from 144 training drugs.*

### 3. Censor-Aware Left-Censored Tobit GDSC→CCLE Transfer (`E7` · `74` Disjoint Cells, `1,641` Pairs)

Canonical DepMap `Model.csv` reconciliation maps `797` source IDs (`319` GDSC + `478` CCLE) to **`762` unique biological cell lines** (`35` shared). On the frozen **74 confirmed biologically disjoint CCLE test cells (`1,641` pairs: `705` uncensored `<8 µM` and `936` left-censored at `y ≤ −0.9031`)**:
- **Zero-Shot GDSC FNN:** Cap-Aligned RMSE `0.7259`, Uncensored RMSE `1.2797`, Censoring AUROC `0.6883`
- **CCLE Per-Drug Train Mean:** Cap-Aligned RMSE `0.4435`, Uncensored RMSE `0.5546`, Censoring AUROC `0.8348`
- **CCLE-Only (MSE vs. Tobit):** Cap-Aligned RMSE `0.4193` vs. **`0.4147`** | Uncensored RMSE `0.5356` vs. `0.6108` | Censoring AUROC `0.8399` vs. **`0.8706`**
- **Fine-Tuned GDSC→CCLE (MSE vs. Tobit):** Cap-Aligned RMSE `0.4220` vs. `0.4294` | Uncensored RMSE **`0.5205`** vs. `0.5766` | Censoring AUROC `0.8407` vs. **`0.8663`**
- **Source-Calibrated Joint 50/50 (MSE vs. Tobit):** Cap-Aligned RMSE `0.4191` vs. `0.4227` | Uncensored RMSE `0.5260` vs. `0.5784` | Censoring AUROC `0.8407` vs. **`0.8590`** (retains GDSC RMSE `0.5978`)

*Left-censored Tobit likelihood consistently improves censoring discrimination AUROC across all regimes (`+0.018` to `+0.031`), whereas MSE yields lower uncensored continuous error; paired RMSE differences between Joint 50/50, Fine-Tuned, and CCLE-Only are statistically inconclusive (`p = 0.47–0.92`).*

### 4. Clean Conformal Calibration, Biomarker Controls, & Tie-Aware Prioritization (`E6`, `E8`)
- **Clean Cell-Disjoint Split-Conformal Calibration (`E6`):** Strictly disjoint `191` train / `64` calibration / `64` test cells (`7,813` test pairs). Corrects raw 30-pass MC Dropout undercoverage (`37.8% / 47.6% / 55.2%`) to **`78.0% / 88.7% / 94.1%`** (Constant) and **`77.7% / 87.9% / 93.8%`** (MC-Normalized), while offline v8 attains **`81.4% / 91.1% / 95.6%`**. Selective uncertainty abstention beats 50-draw random-retention controls (`0.6209 → 0.5636` vs. `0.6213 ± 0.0081`; v8 `0.3323 → 0.2974` vs. `0.3321 ± 0.0024`).
- **Retrospective Biomarker Controls (`E8`):** Refitting without CRISPR features retains concordant sensitivity gains on Afatinib (`+0.559, q=4.7×10⁻⁵`) and Trametinib (`+0.454, q=0.0116`) while the Additive baseline is null (`q ≥ 0.887`). Lineage-adjusted OLS confirms lineage-independent Afatinib/Navitoclax effects and candidly documents Trametinib tissue-lineage confounding in both measured and predicted responses. All 12 unrelated olfactory-receptor (`OR10A2..AD1`) negative controls are null (`q = 0.318–0.929`).
- **Fair Tie-Aware In Silico Prioritization (`E8`):** Using expected tie-break Spearman and non-negative `NDCG@10` (`rel = y − min(y) ≥ 0`), constant drug potency scores `Spearman = 0.000, P@10 = 0.252, NDCG@10 = 0.338`, whereas BIOVYRA v7/v8 achieve **`P@10 = 0.936–0.937`**, **`NDCG@10 = 0.815`**, and **`Spearman = 0.821`** across 131 drugs (`n ≥ 20` cells).

---

## Two-Tier Architecture (Strict Offline vs. Online Separation)

1. **Tier 1 — Offline `BIOVYRA v8` 5×10-Fold Ensemble (`outputs_v8_local/`):** 50-fold matrix-completion OOF table (`RMSE 0.3412`) displayed in Predict, Overview, and Evaluation strictly as an offline out-of-fold lookup.
2. **Tier 2 — Online Serving FNN (`artifacts/model.pt`, 9 MB) & Joint GDSC+CCLE FNN (`artifacts/ccle_adapted/model.pt`, 9 MB):** Powers real-time CPU inference (median `232 ms` / 1 pair, `1.03 s` / 144-drug single-cell in silico screen), 30-pass MC Dropout + conformal intervals, exact 5-group SHAP, Integrated Gradients (`7.35×` top-10 vs. random masking fidelity), and FastAPI `/v1/predict`.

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

Reproduce the complete Q1 revision experimental suite (`E1–E8`), both manuscripts (`docs/Biovyra_IEEE_Research_Paper.docx` and `docs/Biovyra_Single_Column_Research_Paper.docx`), and the point-by-point checklist closure report (`docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx`):
```powershell
python scripts/e1_full_leakage_audit.py
python scripts/e2_fair_repeated_baselines.py
python scripts/e3_e4_sparsity_and_ablation.py
python scripts/e5_repeated_coldstart.py
python scripts/e6_e7_conformal_and_tobit.py
python scripts/e8_biomarker_and_ranking.py
python scripts/generate_q1_revised_paper.py
python scripts/generate_reviewer_response.py
```

---

## Repository Artifacts & Upstream Licensing

- `docs/Biovyra_IEEE_Research_Paper.docx` (2-column IEEE) & `docs/Biovyra_Single_Column_Research_Paper.docx` (1-column journal copy) + `docs/paper_figures_q1/fig1..fig9.png` — Final Q1-revised manuscripts & 9 visually verified 300-DPI figures.
- `docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx` — Complete point-by-point closure report mapping every mandatory item in `BIOVYRA_Q1_Revision_Checklist.docx` (`Section A`, `E1–E9`, `Section C`).
- `experiments/E01_leakage/` through `experiments/E08_biomarker_ranking/` (and historical `experiments/X01..X16/`) — Complete auditable CSV/JSON evidence manifests.
- `app_data/pathdsp_core.zip` & `app_data/pathdsp_v7_bio_bundle.zip` — Derived processed feature packages (raw multi-hundred-MB upstream DepMap/GDSC/CCLE CSVs exceed GitHub's 100 MB limit and remain governed by their respective upstream public licenses: PathDSP MIT, Broad DepMap CC-BY-4.0, GDSC/Sanger, MSigDB).
- `artifacts/` (`model.pt`, `ccle_adapted/model.pt`, manifests & metadata) & `outputs_v8_local/`.
