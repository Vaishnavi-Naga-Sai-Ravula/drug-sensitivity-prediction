# Metrics and dataset roles — 14 November 2026

Pearson correlation was already calculated by the model/evaluation pipeline and saved as pearson_r. The compact evaluation summary now explicitly includes Pearson correlation (PCC) alongside MAE, RMSE, R² and Spearman rank correlation. This summary is shared by the app and complete HTML/evidence exports. No model or metric value was changed.

MAE and RMSE measure numerical errors on the supplied negative-log10 IC50 scale. R² compares squared error against a constant evaluation-mean baseline. PCC measures linear association and is not interchangeable with R²; high PCC can coexist with offset or scale bias. Spearman measures rank association. These metrics require collections of measured pairs; they cannot establish accuracy for an unmeasured cross-source pair or a patient.

## What the supplied CCLE data contain

The versioned bundle includes CCLE/drug_response/CCLE.RESP.negLog10IC50.txt as well as fingerprints, drug-pathway and cell-pathway matrices. The response table covers 24 drugs and 478 cell IDs. Requiring all features leaves 23 drugs and 10,602 measured pairs. Unmeasured matrix entries are not filled with predictions. CCLE is not merely a source of cell features in this project.

## Distinct experiments

| Experiment / route | Fitting labels | Evaluation or use |
|---|---|---|
| Released GDSC FNN | GDSC fitting pairs only | GDSC holdout with historical reuse caveat |
| Original external CCLE transfer | Same GDSC-only checkpoint; no CCLE fitting | Predict measured CCLE pairs and compare against CCLE outcomes; paper-style transfer question |
| Joint candidate routed for CCLE | GDSC plus training-cell CCLE responses | Source-specific CCLE held-out-cell evaluation; not independent external validation; cross-source biological-cell overlap disclosed |
| Mixed-source drug/cell features | Existing checkpoint; no new fitting at request time | Exploratory inference when aligned required features exist, not a validated external test or guaranteed drug-response result |

Providing multiple source files to the application does not mean every row was used for training. The split memberships and saved checkpoint determine which labels were fitted. The union search catalogue simply exposes supported entities; it does not certify all Cartesian-product combinations.

## Recommended scientific framing

For reproducing the paper's transfer experiment, use GDSC-only fitting and CCLE outcomes strictly for external evaluation. Keep that original result even when weak. Do not tune repeatedly against its test outcomes and still call it untouched external validation.

The joint candidate is a legitimate additional adaptation experiment when explicitly separated. It uses CCLE training labels, so it needs a separate held-out evaluation and a further independent study to support external claims. Future joint partitions must keep known linked biological cells together across sources; unresolved identities need review.

Keep mixed-source inference available with its warning and source provenance, as requested. Do not pool those unmeasured outputs into an accuracy score or claim every cross-source pairing was tested. No new response label, model route default or trained checkpoint was changed in this clarification.

The app now explains these roles in Evaluation → Which dataset is training, testing or inference? A cleaner scientific presentation is to lead with GDSC development/holdout and GDSC-only CCLE external results, then show the joint CCLE candidate as a separate extension. Neither approach alone establishes patient safety.
