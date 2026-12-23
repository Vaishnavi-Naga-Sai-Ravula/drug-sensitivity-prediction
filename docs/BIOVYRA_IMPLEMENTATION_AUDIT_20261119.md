# BIOVYRA implementation and evidence audit
Updated 19 November 2026

## Current assessment

BIOVYRA is an implemented cell-line research prototype. Saved checkpoints produce predictions, explanations and exports. Evidence supports local computational feasibility and interactive operation. Scientific reliability varies by cohort. Hosted production capacity, independent clinical performance and treatment utility remain unproven.

The interface contains light/dark styles, the BIOVYRA video, animated response and quartile gauges, molecular scenes, interactive scientific plots and 3D error/feature/network views. Appearance is subjective. The latest broad theme/scrolling modifications still need live browser verification because the last local browser attempt timed out.

## Backend workflow

1. Load prepared GDSC/CCLE response and feature matrices from app_data/pathdsp_core.zip. Raw downloaded omics and reference networks are distinct local resources.
2. Resolve drug and cell identifiers against the catalogues. The available features determine source routing. A mixed-source combination receives an exploratory scope.
3. Assemble five named feature groups in saved order. The model has 256 CHEM, 196 DG-Net, 187 EXP, 196 MUT-Net and 196 CNV-Net inputs, totalling 1,031.
4. Apply saved fitting preprocessing. GDSC uses fitting-only imputation and feature standardization. The joint candidate has source preprocessing and per-drug response scaling that is reversed for output.
5. Run PyTorch FNN inference with hidden widths 1000, 800, 500 and 100, ELU and training dropout. The GDSC and joint CCLE checkpoints serve their established routes.
6. Return negative base-10 log IC50. Convert to concentration using 10^(-prediction). The concentration unit remains conditional on the supplied source-unit assumption.
7. Look up a measured response only when present for the relevant source/pair. Missing assays stay unavailable.
8. Calculate same-drug reference Z and quartiles from fitting measurements. GDSC is the preferred reference, with a separately labeled CCLE fitting fallback when available. The selected pair can be unmeasured while its drug still has a reference panel.
9. Calculate exact five-group SHAP and optional approximate feature Gradient SHAP. Signed effects describe estimated response contributions.
10. Optional 30-pass MC dropout uses a private model copy and reports variability, alternative mean and errors against available measurements. Empirical coverage is measured on saved evaluation cohorts.
11. Capture session-generated outputs for HTML, CSV, PDF and ZIP evidence exports. Prediction history is browser-session scoped.
12. Optional FastAPI provides bounded prediction batches, validation, model/intended-use metadata, health checks and optional authenticated hosted-research mode. Per-process rate limiting and a non-root Docker configuration are present.

## PathDSP reproduction coverage

| Paper component | Evidence in BIOVYRA |
|---|---|
| Five-group pathway/chemical FNN | Implemented with 1,031 supplied features and a modified training recipe |
| Historical upstream feature regeneration | Incomplete. Current app principally consumes prepared author features |
| Original 196 expression pathways | Supplied matrices contain 187. Nine missing scores remain unavailable |
| SHAP | Group and approximate feature explanations, interactive charts and reports |
| GDSC-to-CCLE transfer | Saved external evaluation, with poor transfer documented |
| 5 repetitions of 10-fold CV | Runner and smoke test present. Full 50-fit experiment pending |
| Exhaustive LODO and LOCO | Pending. Existing grouped tests hold out multiple entities together |
| All original baselines/ablations | Partial research comparisons only |
| Historical matched-cohort paper replication | Pending exact input/cohort/settings reproduction |

## Friend-feature coverage

Drug-specific Q25/Q75, response Z-scores, 30-pass dropout, drug/cell rankings, SHAP waterfalls/filters, PDF/CSV output and interactive frontend are implemented. A clinical confidence badge requires evaluated calibration. Dropout spread alone does not establish it. The requested frontend is Streamlit. The serving model's current prediction is deterministic.

## Saved performance and its limits

All error values below use negative base-10 log IC50.

| Evaluation | Deterministic RMSE | MC mean RMSE | MC draw-range measured coverage |
|---|---:|---:|---:|
| GDSC historical pair holdout, 7,547 rows | 0.4197 | 0.4178 | 51.3% |
| GDSC-only external CCLE, 10,602 rows | 1.0849 | 1.0691 | 16.1% |
| Joint candidate CCLE test, 2,134 rows | 0.4356 | 0.4322 | 55.0% |

The validation-selected FNN/XGBoost blend reached MAE 0.3012, RMSE 0.4084 and R2 0.8864 on the historical GDSC holdout. The holdout has been reused. This differs from PathDSP's repeated-CV protocol and cannot establish a matched-protocol improvement over the paper's reported RMSE 0.35.

Fresh source-only models used globally grouped known cell identities. GDSC-only RMSE was 0.6038 on grouped GDSC and 0.9719 on grouped CCLE. CCLE-only RMSE was 1.3358 on grouped GDSC and 0.4656 on grouped CCLE. Unresolved identities and assay-scale differences remain relevant.

The saved local HTTP benchmark recorded warmed single-pair p50 210 ms and p95 226 ms. Eight simultaneous clients produced p95 2.53 seconds with 64 successful requests. These are recorded local measurements from 14 November, without a fresh hosted benchmark.

## New papers and additions

### DeepCCDS
Wu et al. (2025), DOI 10.1002/advs.202416958.
The paper uses cancer-driver prior knowledge, autoencoders and drug-response learning. Added Integrated Gradients for the existing FNN with completeness residual, top 20 features and CSV export. The Leflunomide / SIDM00218 run had residual 0.000000498 log units. Driver networks, autoencoders and the paper's TCGA experiments remain separate reproduction work.

### PASO
Wu et al. (2025), DOI 10.1371/journal.pcbi.1012905.
The paper uses Mann-Whitney expression pathway differences, mutation/CNV G tests and SMILES CNN/Transformer/attention. Added a runnable expression pathway U-test explorer, signed rank-biserial effect and per-sample BH FDR. The full PASO architecture and mutation/CNV encodings require new training. PASO uses natural-log IC50, which requires harmonization for metric comparison.

### Precily
Chawla et al. (2022), DOI 10.1038/s41467-022-33291-z.
The paper combines expression-based pathway activity and drug descriptors, with bulk/single-cell and independent experiments. BIOVYRA shares the broad pathway/descriptor approach and has an ssGSEA research uploader. Precily-specific models, preprocessing, single-cell/xenograft/clinical experiments remain unreplicated.

### Pathway activity inference
Wang et al. (2019), DOI 10.1186/s12920-018-0449-4.
Added DiffRank using descending expression ranks, member average minus nonmember average. Lower scores indicate higher pathway member expression. Full GSVA, PLAGE, pathway Z-score and per-drug Elastic Net evaluation remain unimplemented.

## Where to inspect additions

- Explainability -> Integrated Gradients -> Calculate Integrated Gradients.
- Methods & deploy -> Research tools -> Pathway method comparison. Upload expression CSV and GMT, then run Compare pathway scoring methods.
- Methods & deploy -> Four-paper method coverage lists implemented components and exact reproduction needs.
- Evaluation evidence includes the literature coverage table. Generated method outputs enter the session evidence exports.

## Evidence still needed

Independent untouched evaluation on the intended use case, complete grouped validation, assay-unit and identity verification, calibrated intervals across deployment cohorts, sustained hosted load and recovery tests, and representative clinical evaluation are outstanding. Predicting cell-line response is distinct from establishing benefit or safe treatment in patients. The research paper draft remains deferred.

## Verification in this update

Five focused tests passed, covering DiffRank direction/FDR, Integrated Gradients completeness on a linear model and model-state preservation, invalid inputs, and readiness semantics. A real released-model Integrated Gradients run also passed the prediction preservation check. Python compilation and diff checks passed. The broader operations suite and Streamlit AppTest stopped making progress and were interrupted. The new widgets therefore still require completed interactive UI verification.
