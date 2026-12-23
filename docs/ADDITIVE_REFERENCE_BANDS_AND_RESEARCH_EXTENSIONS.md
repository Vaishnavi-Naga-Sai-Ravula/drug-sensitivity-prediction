# Additive reference bands and research extensions

The existing serving checkpoints, deterministic predictions, observed measurements, relative Z-scores and primary gauges are preserved. These additions describe the existing outputs; they do not force predictions to match observations.

## Where to find the additions

- Predict: expand **Q25/Q75 reference bands · Z-score and IC50 scales** below the existing response display. The cutoff table is downloadable and captured in the shared evidence report.
- Predict: expand **MC-dropout variability · experimental**, then run the optional 30-pass check. The mean, sample SD and central draw percentiles are separate from the main prediction. Summary and draws are included in session evidence exports.
- Predict: the existing selected-drug comparison remains. **Compare cell lines · same selected drug** adds the reverse direction, including cancer annotations, measured responses when available, quartile bands and fitting/evaluation scope. Download the complete table as CSV.
- Methods & deploy: the base-paper/platform comparison identifies additions and evidence limits. The separate FNN–XGBoost experiment shows measured results without replacing a serving model. Future scope and exact paper-reproduction gaps remain explicit.
- Evaluation/report tables include the reference thresholds, enhancement comparison and separate ensemble results. Existing interactive SHAP and report features remain available.

## Quartile mathematics

Let L = log10(IC50), with same-drug fitting-reference mean m and population SD s. The existing Z-score is (L−m)/s. Calculate Q25 and Q75 from finite fitting-reference L values, then map each cutoff to Z as (Q−m)/s. Below Q25 is the lower reference quartile; above Q75 is the upper reference quartile; the inclusive middle is Q25–Q75. At least four values and nonzero quartile spread are required. Ties can prevent exact 25/50/25 counts.

Because the model target is t = −L, lower concentration means a larger target. The 25th percentile of the negative-log target corresponds to −Q75 of L. Concentration cutoffs are 10^Q in the assumed source µM unit: these are back-transformed log quantiles, not separately interpolated raw-concentration quantiles. The displayed threshold table places all scales at the same physical cutoff.

Z=0 still means the reference mean; quartile cutoffs need not equal zero or ±1. These are relative panel descriptions, not validated clinical Sensitive/Intermediate/Resistant classes. A model and measurement can fall in different bands because of prediction error. Their signs must not be altered to agree. For 17-AAG × ACH-000001, opposite mean-relative signs nevertheless both fall in the middle reference band.

## Dropout variability and calibration

Sampling uses a private model copy and random generator, with dropout enabled and other layers in evaluation mode. It preserves original weights, global random state and deterministic serving output. Low draw spread does not establish correctness. The 2.5th–97.5th percentiles are a central range of dropout draws, not a calibrated 95% prediction interval or clinical trust badge.

The saved retrospective GDSC audit covered only 52.7% of 256 observations with that central draw range. Therefore a 95% coverage claim would be unsupported. The app checks the model hash and source before showing that audit.

## Completed separate ensemble experiment

`scripts/validate_fnn_xgboost_ensemble.py` trains fresh FNN and XGBoost research models with cell-disjoint fit/tune/calibration/test partitions (seed 20261110). The scaler uses fitting rows; early stopping and blend weights use tuning cells only. Calibration residuals are separate from the test set. The selected blend is 40% FNN and 60% XGBoost.

On 7,670 test pairs:

| Candidate | RMSE, model log scale | R² |
|---|---:|---:|
| Fresh FNN | 0.637843 | 0.711923 |
| XGBoost | 0.605297 | 0.740571 |
| Tuning-selected blend | 0.595727 | 0.748710 |

Nominal 90% calibrated intervals achieved approximately 87.4% empirical coverage here. This is retrospective research using previously studied repository data, not independent certification. It is not directly comparable to a random-pair split or the friend's reported 10-fold results. No serving checkpoint was promoted. Complete protocol, membership, tuning weights and predictions are in `research/fnn_xgboost_candidate_20261110/`. Optional dependencies are in `requirements-research-ensemble.txt`.

## Remaining future work

Raw genomic/patient uploads are not enabled: validated gene mapping, assay-compatible expression/mutation/CNV processing and historical ssGSEA/NetPEA reference construction are still required, along with independent clinical validation before patient use. Fabricating missing pathway inputs would invalidate predictions.

Full cancer names already come from packaged exact-ID metadata. A live Sanger refresh remains unverified; unavailable annotations stay unavailable. Metadata enrichment alone does not improve prediction accuracy. Biological target/CRISPR evidence is supporting context, distinct from measured drug response and model estimation.

No borrowed R², tenfold-CV, sub-5-ms, global novelty, clinical accuracy or guaranteed R²=0.95 claims are made. Keep Streamlit; no MERN migration is needed.

## Verification evidence

Focused unit tests cover quartile boundaries/ties/missing references, cross-scale direction, MC reproducibility and state preservation, and one-source cell ranking. The final focused run passed 7 tests; the final evaluation/report run passed 10 tests. Real example checks are under `outputs/additive_enhancements/`; they confirm unchanged deterministic predictions and Z-scores after dropout sampling. Report/export regression checks are logged in `outputs/additive_final_report_tests.log`.

The full Streamlit interaction test could not start: Python 3.13 stalled creating the Windows asyncio loopback socket pair, including a retry with expanded local permissions. This occurs before app execution and does not establish a UI regression, but the live interaction check must not be claimed passed. The reproducible harness is `outputs/check_additive_ui.py`; diagnostic trace is in `outputs/additive_enhancements_ui_final.log`. Python compilation checks passed. No production-readiness claim follows from these checks.
