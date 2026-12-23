# Selected presentation ideas implemented as research features

This comparison uses the user's supplied presentation text as a description of another project, not verified evidence of that project's code, performance or clinical validity. It does not establish global novelty. The current application remains Streamlit-based and research-only.

## Added now

### Drug-specific quartile interpretation

Predict shows lower-quartile, middle-reference and upper-quartile labels beside the model/measurement panels. The matched-cell comparison and evaluation exports include the same labels and fitting-panel Q25/Q75 thresholds. The main response gauge and existing Z-scores remain unchanged.

Thresholds use finite same-drug fitting measurements only, with the same source choice as the existing relative-Z reference. Validation/test responses do not define thresholds. At least four fitting values and distinct Q25/Q75 are required. Q25/Q75 use linear quantiles of log10(IC50); lower concentrations are the relative-sensitivity direction. Values exactly on either boundary are assigned to the middle group. Ties can prevent exact 25/50/25 proportions. Missing observations are not filled with model estimates.

These are descriptive reference-panel groups, not validated biological or clinical sensitive/intermediate/resistant classes. A percentile rule does not solve the absence of a clinical threshold. Z=0 refers to the mean and is different from quartile boundaries. Reference sources, numerical predictions, measured responses and Z computations are preserved.

### Thirty-pass MC-dropout diagnostic

Predict → MC-dropout variability offers an explicit button. The diagnostic uses a private copy of the appropriate served model and its existing scaled input. Dropout uses a private seeded random generator; the original model modes, global PyTorch RNG, weights and deterministic main prediction are untouched. The candidate response transform is reversed using its saved drug/source scale and mean.

The app displays the sample mean, sample SD and 2.5th/97.5th draw percentiles separately from the main estimate. Thirty raw draws, seed and status are captured in session outputs for the full report and CSV downloads. These percentiles describe the sampled outputs; they are not a validated 95% confidence interval for a mean, a calibrated prediction interval for an observation, or a clinical trust score. No High/Low trust badge is assigned. Sampling spread omits unmodeled assay noise and can be misleading under shift.

An actual retrospective audit on 256 saved GDSC test examples with 30 passes and seed 42 found observed values inside the central draw range in 52.734375% of examples, median log-target draw-range width 0.4984, and Spearman association between draw SD and absolute deterministic error approximately 0.2033. This historical holdout was already reused in development; these figures are descriptive, not independent calibration or a threshold-selection dataset. They do not justify a 95% coverage claim. Reproduce with `python scripts/audit_mc_dropout.py`; detailed rows and hashes are under outputs/mc_dropout_audit/.

## Existing useful features retained

An exact five-group SHAP waterfall was added to Explainability and the offline interactive report. It displays the baseline, signed group contributions and the model output. Feature-level SHAP views now have an input-type filter; filtering changes the displayed subset only, while full values remain downloadable and the selected view is captured in session outputs. These visual changes do not recompute predictions or turn attributions into causal findings.

The application already provides source-aware matched-cell drug comparisons, cancer metadata, local/global model explanations, interactive charts, human-readable SHAP summaries, biological gene-screen context, a glossary, CSV/evidence downloads and printable HTML reports. Browser printing can produce PDF; this is not described as a newly implemented standalone PDF engine. Neither cross-drug Z-rank nor a lower IC50 alone establishes clinical superiority.

The existing future-scope section covers controlled raw genomic research ingestion, external Sanger metadata refresh and validated ensemble experiments. Raw patient treatment prediction remains unavailable; it requires compatible preprocessing, consent/governance, representative clinical validation and appropriate review. A future XGBoost/FNN model must be trained and independently evaluated before promotion. No target R² improvement is guaranteed. Live Sanger metadata requests previously failed in this environment; no working integration is falsely claimed.

## Claims not copied from the supplied script

- The other project's stated R² 0.874, 10-fold result, Leflunomide example and sub-5-ms batch speed were not substituted for this project's own results.
- A single accurate pair is not proof of generalization, clinical accuracy or safety. RMSE is root mean squared error, not simply an average absolute error.
- Adding dropout does not automatically make a clinical tool reliable, and small variance does not prove correctness.
- Quartile cutoffs do not establish biological sensitivity or replace drug/assay-specific validation.
- The model family is reproduced with documented training/feature differences; full repeated-CV and historical raw-processing reproduction remain incomplete.

References: [MC-dropout theoretical method](https://proceedings.mlr.press/v48/gal16.html) and [uncertainty under dataset shift](https://papers.nips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). These support research evaluation, not clinical certification.

## Verification

Twelve quartile/dropout/IC50/prediction tests passed. Eleven evaluation/report/API tests passed. A direct app test ran the MC button, confirmed that all main metric values remained identical, and verified capture of the summary and thirty draws for report exports. The separate exact-waterfall/report tests are logged in outputs/contribution_waterfall_report_tests.log. The MC retrospective audit checks deterministic predictions before and after sampling and records equality. These checks do not establish clinical validity or calibrated coverage.
