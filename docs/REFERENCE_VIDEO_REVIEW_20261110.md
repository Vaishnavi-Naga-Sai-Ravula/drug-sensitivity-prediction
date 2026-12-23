# Reference-video review and implemented audit — 10 November 2026

Source: https://www.youtube.com/watch?v=hZipONccyiY
Title: Team-G1589 245324748031 Milestone-1 Explainable Drug Sensitivity Prediction. Duration: 7:41.

## Access and review completed

After web/caption retrieval failed and browser access proved disabled, the public audio and video tracks were retrieved for local analysis. The complete audio was transcribed locally with Whisper base.en; the transcript contains recognition errors, so technical points were corroborated against sampled slides. No login or security challenge was bypassed. This supersedes the earlier incomplete-review status. The media/transcript are analysis material, not project evidence of clinical performance.

## What the presentation proposes

The central question is whether overall prediction performance reflects drug-wide potency rather than cell-specific response. It proposes drug/cell-average baselines, comparisons on original and drug-normalized responses, pathway/cell-feature ablations or shuffling, harder generalization tests, and a possible explicit drug–cell interaction model if experiments justify it. At approximately 4:53–5:44 the scope excludes clinical decisions, wet-lab validation and causal/clinical efficacy claims. At approximately 6:39–7:40 the methods and outcomes are presented as a plan for later milestones, not a demonstrated implementation or validated improvement.

Your project already has regression, normalization, SHAP, generalization experiments, biological annotations and CRISPR cross-checks. The useful addition implemented here is a focused, reproducible drug-effect audit. No unreviewed architectural claim was treated as an established defect.

## Implemented experiment

Run `python scripts/audit_drug_effects.py` to reproduce outputs/drug_effect_audit/. Baselines use only recorded GDSC fitting pairs or CCLE candidate training-cell responses. Test outcomes never fit their means or population SDs. Unknown drug/cell references fall back to global fitting values with counts recorded.

The audit compares the saved served-model predictions against global-mean, drug-mean, cell-mean and additive-mean baselines. It also evaluates response Z using the same lower-concentration/negative direction as the app: (fitting drug mean of negative-log target minus target) / fitting drug SD. This diagnostic transformation is applied consistently to actual and predicted values; it does not alter model outputs or displayed Z references.

GDSC controls fix all cell features to their standardized fitting means or shuffle intact cell-feature blocks, preserving drug features. These are inference perturbations, not separately trained ablation models. Shuffling can create out-of-distribution combinations, so neither control proves causation.

| Source / diagnostic | Original-response R² | Drug-relative-response R² |
|---|---:|---:|
| GDSC served checkpoint | 0.880 | 0.588 |
| GDSC training drug-mean baseline | 0.698 | approximately 0 |
| CCLE served joint candidate | 0.732 | 0.040 |
| CCLE training drug-mean baseline | 0.704 | −0.018 |

GDSC raw RMSE increases from 0.420 to 0.792 when cell features are fixed at fitting means, and to 0.898 when shuffled. This supports input dependence in this diagnostic; it is not clinical or causal validation. CCLE's modest gain over the drug-average baseline and much lower relative-response R² limit claims of strong cell-specific prediction. No statistical significance or calibrated individual accuracy is asserted.

The metrics, per-drug results, source/checkpoint hashes, fallback counts and protocol are saved together. The serving weights, original observations, prediction values and existing displayed Z-scores remain unchanged.

## Where it appears

- Methods & deploy → Drug-effect bias audit: metrics table, explanatory scope, comparison plot and CSV download.
- Evaluation report/evidence ZIP: complete research_drug_effect_audit_metrics and research_drug_effect_audit_per_drug_metrics tables.
- Predict and Explainability: always-visible Model estimate / Existing assay measurement / Supporting biological context labels above the detailed evidence expander. They state that no new experiment was performed.

## Important differences and limits

The presentation uses 1,040 features, including 196 expression pathway scores. This supplied deployment bundle has 1,031 inputs: 256 chemistry + 196 drug pathways + 187 expression + 196 mutation + 196 CNV. Missing expression pathways were not fabricated and the model input shape was not changed to copy the slide.

A nonlinear FNN can learn interactions implicitly; a new interaction module remains an experimental candidate, not a required correction or proven biological mechanism. AUC, growth-rate and dose-range-normalized endpoints need suitable source measurements and controls; they cannot be recovered honestly from IC50 alone. Per-drug normalization also does not repair all assay shifts, censoring or biological identity overlap.

The relevant reference is Ovchinnikova et al., *Overcoming limitations in current measures of drug response may enable AI-driven precision oncology*, npj Precision Oncology (2024), https://www.nature.com/articles/s41698-024-00583-0 . This supports investigating drug effects; it does not certify PathDSP or these new audit results.

Research/clinical readiness remains unchanged: independent external evaluation, identity/assay verification, uncertainty calibration, actual-host operational testing and clinician-led patient evidence remain open gates. Neither this milestone video nor a retrospective audit supplies those missing results.

## Verification

Five baseline/evidence/checkpoint tests passed. Six report/export tests passed. The three API/operations regression tests passed after installing optional local media-analysis tools. The Methods-page serving-protection test passed in isolation with the existing user home supplied for Streamlit config lookup; the initial combined run failed because the test environment could not resolve a home directory, not because a prediction or metric assertion failed. The earlier five biology/checkpoint/readiness checks and the visible-evidence UI check also passed. Counts overlap and are software checks, not independent scientific studies. Raw reference media/transcripts and model-download caches are excluded from Git/deployment packaging.
