# Complementary tabular follow-up

The completed uploaded search improved its matched baseline: MAE0.300939->0.293121, MSE0.167965->0.159596, RMSE0.409835->0.399495, R2 0.885506->0.891210, PCC0.941388->0.944165. Completion/output hashes and prediction metrics were verified. Published numerical targets remain unmet. The serving model is unchanged.

Before prescribing another GPU run, a local low-rank matrix-completion screen tested ranks8/16/32/64 and shrinkage1/3/10 on fitting responses, selecting iterations with tuning. Best tuning RMSE0.416431 was worse than the winning neural seed42 tuning RMSE0.403656. It was not included in the next notebook. No test-based selection.

## New experiment

Files: notebooks/BIOVYRA_Tabular_Hybrid.ipynb and notebooks/BIOVYRA_Tabular_Hybrid_bundle.zip. Also upload the completed validated_search50_v1_e50_cuda_09f559f9.zip. Source neural weights are reused, not retrained.

Four CatBoost models: RMSE/MAE losses, depths6/8, maximum2000 boosting iterations each, early stopping100, learning rate0.04, l2_leaf_reg5. Numeric prepared features plus drug/cell categorical IDs. Drug offsets use fitting responses only. CatBoost sees fitting labels only; tuning responses select best trees/configuration. Separate blend rows select a convex tree/neural weight. The already inspected historical test is retrospective evidence, not independent confirmation. Known-entity pair scope only; no unseen-entity or clinical claim. Categorical IDs make the scope distinct from a pure feature-only PathDSP reproduction.

Code cells: 2 install, 3 upload both new bundle and source results, 4 mount Drive, 6 configure/plan, 7 train/resume automatically, 8 inspect tuning, 9 finalize, 10 inspect feature audit, 11 export/download. Cell7 advances through all four models by default. Snapshot recovery is handled by CatBoost; completed fits are hash-verified and skipped. GPU snapshot recovery and full GPU training have not been exercised locally. Keep source/archive/configuration/library/device unchanged when resuming.

Source prediction rows are aligned by drug/cell keys, not source file order. Reconstructed neural predictions must match the uploaded results within numerical tolerance before proceeding. Completed output hashes and cache hashes are verified. Finalization freezes the run. Export excludes training snapshots but includes model files and predictions; keep the original source ZIP to reconstruct neural weights.

## Data limitations

This supplied bundle contains187 expression pathways, while the paper describes196. The9 missing relative to DGNet are ALK2, IL5, INTEGRIN4, P38_GAMMA_DELTA, RANBP2, S1P_S1P4, TCR_JNK, TCR_RAS and VEGF_VEGFR (PID pathway IDs). No fabricated zero features are added. Raw expression data and preprocessing provenance are needed to reconstruct real values. This mismatch is not established as the cause of the performance gap.

## Acceptance

Report all five metrics. Check matched-neural nonregression and published numerical targets. R2/PCC maximum1; paper MSE not supplied. RMSE<0.35 implies measured MSE<0.1225 on the same evaluated rows, but0.1225 is a mathematical threshold, not a reported paper mean MSE. Do not change target scales, filter difficult pairs after inspection, or select models on test results. New clinical/production claims require additional evidence.

## Verification

Three tests cover fitting-only target offsets, key-based prediction alignment and real CPU CatBoost fitting for both losses with categorical/numeric features. Real-data three-tree smoke execution verifies source neural reconstruction and pipeline behavior; these deliberately tiny fits are software checks, not accuracy evidence. Full2000-step GPU model scores are not available yet. Notebook cells compile and bundled source is verified. Optional local CatBoost is installed in the project environment; hosted app serving requirements are unchanged.
