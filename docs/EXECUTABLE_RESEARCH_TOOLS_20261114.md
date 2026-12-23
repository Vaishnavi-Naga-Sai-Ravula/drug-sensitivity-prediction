# Executable research tools — 14 November 2026

The passive future-scope section is replaced in Methods & deploy by Research tools — run an analysis. These controls execute code, validate inputs, display results and provide downloads/session-report records. Main Predict remains unchanged.

| Tool | Inputs | Actual operation / output |
|---|---|---|
| Raw expression → pathways | Research gene-by-sample normalized nonnegative expression CSV and matching GMT | Executes GSEApy ssGSEA; scores, gene overlap and hashed preprocessing provenance; downloadable templates and results |
| Mutation / CNV gene sets | Selected gene symbols, assay-tested background symbols, GMT | Executes one-sided hypergeometric pathway overrepresentation with Benjamini–Hochberg adjustment; full overlap genes, counts, p-values, adjusted p-values, themed bar chart and provenance |
| FNN + XGBoost inference | Supported GDSC drug and cell | Runs separately trained research FNN, XGBoost and tuning-selected blend; three predictions, measured response if present, recorded cell split and model hashes |
| Live tissue lookup | Exact SIDM identifier | Makes an explicit Sanger API request; validates returned model identity and linked tissue/cancer fields; exports successful results/provenance; retains local annotations if unavailable |

Expression and gene-set analysis are research feature exploration, not a claim of raw-patient IC50 prediction. The current model needs compatible chemistry, drug pathways, expression pathways, mutation pathways and CNV pathways, with exact training-time definitions and preprocessing. Standalone ssGSEA scores or ORA p-values cannot replace missing modalities. ORA is explicitly not the historical RWR/NetPEA method. Mutation, gain and loss gene selections must be justified separately. No patient information should be uploaded to this research app.

Stale output guards hide prior expression, ensemble and metadata results when inputs change; failed reruns clear the current result instead of displaying old output as new. Generated results already captured for reports retain their original input context.

The Sanger integration has executable network code and parser tests but no independently verified successful live response from this environment. It is not described as an operationally proven live service. Network errors cannot change predictions or silently overwrite packaged metadata. The ensemble is an additional research tool, not a replacement for the serving checkpoint, and its errors/evaluation scope remain disclosed.

Verification: six computational workflow/checkpoint tests passed, including actual ssGSEA execution, agreement of the saved ensemble with its held-out prediction, exact-ID metadata parsing, gene-set probabilities/adjustment and invalid-background rejection. Compilation and refreshed architecture source checks passed. UI verification is logged in outputs/executable_extensions_ui_20261114.log. Clinical and public production certification are not claimed.
