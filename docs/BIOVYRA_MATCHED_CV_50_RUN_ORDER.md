# Matched CV follow-up

Latest verified hybrid: MAE0.292772, MSE0.159026, RMSE0.398781, R2 0.891599, PCC0.944277. All completion hashes and prediction-derived metrics checked. Improvement over uploaded neural blend is small and published numerical targets remain unmet. Do not repeat the CatBoost search or promote the candidate as paper-beating.

## Why this notebook

Previous recent searches used a70% fitting holdout. The paper reports tenfold CV with an inner validation split: approximately81% fitting,9% inner validation,10% outer test. This notebook addresses that protocol difference with fixed candidates instead of more hyperparameter fishing. It does not guarantee improvement or restore missing expression features.

The primary estimator is a fold-specific convex baseline/drug-centered blend. Initialization, checkpoints, preprocessing, target offsets and blend weights use fitting/inner-validation data only. Both networks start from scratch in every fold; previously trained weights may have seen those test pairs and are not reused. Recipes were selected in previous development on this dataset, so this remains historically reused research data, not independently selected final evidence.

## Files and budget

notebooks/BIOVYRA_Matched_CV_50.ipynb and notebooks/BIOVYRA_Matched_CV_50_bundle.zip. Only the new bundle is uploaded; old result archives are not required. Upload accepts duplicate filenames such as (1).zip; USE_EXISTING_FILES=True supports the Files-panel method.

Default tenfold, one seed42, two networks/fold =20 fits, maximum50 epochs each, saved-epoch resume. One repetition is not the paper's five repetitions. Five seeds would require100 fits and should not be launched until reviewing the first repetition/resource behavior.

## Cell order

2 install; 3 upload bundle; 4 mount Drive; 6 configure/plan; 7 automatic training/resume; 8 progress; 10 finalize after training completes; 11 export/download. Keep EPOCHS=50,FOLDS=10,SEEDS=[42],MAX_NEW_EPOCHS=50,RUN_ALL_PENDING=True. Each invocation advances one pending fit; the loop handles remaining fits. After a disconnect, restore setup/configuration/library/device and rerun the training cell. Do not modify settings for the same output folder. Optimizer checkpoints remain in Drive; exported best weights and data-processing evidence are included.

Finalization checks exactly one held-out prediction per pair per repetition. Report fold metrics, mean/SD and pooled per-repetition metrics separately. The predeclared primary blend is not selected using outer test scores. Finalization freezes fitting in that run. Numeric target flags, matched-baseline checks and the187-versus196 expression-feature limitation remain visible. Never filter difficult pairs, rescale targets to shrink errors or treat the missing paper MSE as a reported number.

## What follows

Send the final ZIP containing final_results.json. If the experiment still misses the targets, prioritize obtaining/reconstructing original-version input data and matching published provenance before prescribing more searches. No current notebook can guarantee those thresholds. Preserve the validated release and evaluate later changes separately; reject regressions rather than claiming invariant scores. Clinical, scalability and real-time claims need their own evidence.

## Verification

Two tests verify role separation, exact one-time outer-test coverage, a complete miniature twofold pipeline and frozen finalization. The shared trainer already has exact CPU epoch-resume tests. Notebook compilation and extracted-bundle planning are checked. Full real-data GPU CV has not been run locally.
