# PathDSP Lab — project overview

PathDSP Lab explores cancer cell-line drug response using drug chemistry and pathway-level expression, mutation and copy-number features. Its neural networks estimate IC50; existing assay measurements are shown separately when available.

The paper-style experiment fits GDSC and tests transfer to CCLE. A separate joint-trained model supports CCLE research predictions. Mixed-source combinations are exploratory and are not automatically validated by appearing in the catalogue.

The workspace combines MAE, RMSE, R² and Pearson correlation, interactive SHAP, same-cell drug comparisons, cancer annotations, reference-relative Z/quartile bands and supporting CRISPR evidence. Optional dropout variability and 3D error views help inspect model behavior; they do not establish biological confirmation or clinical confidence.

This is a research prototype for hypothesis exploration, not a validated patient-treatment or dose-selection system. Independent scientific, clinical and hosted operational validation remain necessary.

## How results are evaluated

Evaluation,Fitting data,Question,Limitation
GDSC holdout,GDSC fitting pairs,Performance on other recorded GDSC pairs,Historical holdout reused during model selection
GDSC-only → CCLE external,GDSC only,Transfer to another screening dataset,Assay shift and source-identity overlap require attention; preserve weak transfer results
Joint model → CCLE holdout,GDSC plus CCLE training-cell responses,Within-CCLE prediction on source-held-out cells,Not independent external CCLE validation; known cross-source cell exposure
Mixed-source inference,Existing saved checkpoint; no request-time fitting,Estimate from separately sourced compatible feature rows,Exact combination may lack measurements and evaluated coverage; no accuracy claim


The Overview page and downloadable research reports share this explanation. Evaluation leads with the original GDSC holdout and GDSC-only external CCLE summary; the joint candidate remains a separately labeled extension. Existing prediction routes, 3D scenes, measured values and models remain unchanged.
