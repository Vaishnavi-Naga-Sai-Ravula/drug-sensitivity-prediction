# Expression reconstruction review

The uploaded expression_rebuild ZIP completion hashes verify. All196 requested pathways were reconstructed for317 measured cells. SIDM00104 and SIDM00517 remain explicitly missing (392 missing cells-by-pathway entries); all319 target rows are preserved. No response observations were dropped and no values invented.

The nine small pathways have10–14 measured genes each, consistent with the min_size15 omission hypothesis. This does not establish the historical preprocessing configuration or explain the accuracy gap by itself.

The187 overlapping reconstructed/supplied features have median Pearson correlation0.649625, mean0.641673, minimum0.007060 and maximum0.986026 across317 cells. These are alternative current RNA-seq enrichment features, not an exact restoration of the original feature block. Do not replace the serving matrix automatically.

A local CPU Ridge surrogate compared unchanged1031 features, original plus9 recovered pathways plus missing indicator (1041), and replacement EXP196 plus missing indicator (1041). Same fold1 fitting and inner-validation membership; all imputation/scaling and drug offsets fitted on fitting rows only. No outer-test metrics were computed. Alpha10/100/1000 tested. Best inner-validation RMSE: original0.51670146, append-nine0.51674926, replacement0.51672626. There is no meaningful benefit in this linear surrogate. These are not the serving model's scores and do not prove how a nonlinear network would perform.

Do not repeat the data download/reconstruction, silently replace the original187 inputs, claim that196 features achieved lower errors, or launch another broad GPU search based on these results. The next defensible model experiment, if pursued, is a small predeclared neural feature-ablation screen using identical training/validation rows and stopping if no material improvement, with no test-driven selection. Independent provenance and external validation are still required. All requested accuracy targets remain unmet. Existing application weights are unchanged.
