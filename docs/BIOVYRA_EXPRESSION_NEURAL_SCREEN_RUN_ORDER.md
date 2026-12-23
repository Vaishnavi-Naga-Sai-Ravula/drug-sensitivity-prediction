# Bounded neural expression-feature screen

Files: notebooks/BIOVYRA_Expression_Neural_Screen.ipynb and notebooks/BIOVYRA_Expression_Neural_Screen_bundle.zip. The verified recovered table and provenance are inside the new bundle; no old ZIPs or380MB expression download needed.

## Hypothesis and limits

Rebuilt expression has median overlapping-feature correlation about0.65, and a linear surrogate found no gain. The data is not a faithful replacement of the original187 features. This bounded nonlinear screen tests whether adding9 measurements or using an alternative196-pathway block helps a neural model. It does not promise paper-beating scores or treat validation metrics as published-CV results.

Three feature variants: original1031; original plus9 recovered pathways and missing-expression indicator1041; replacement expression196 plus indicator1041. Three fixed inner-validation splits from folds1–3 of the existing tenfold plan, seed42. Nine fits maximum,50 epochs each, same drug-centered network recipe and scheduler. All response rows/cells retained. Two cells' missing expression values use fitting-only median imputation and an indicator. No target rescaling or outer-test selection.

The gate requires mean validation RMSE improvement>=0.005, improvement in at least2/3 splits, and no regression in any of MAE,MSE,RMSE,R2,PCC averaged across splits. This is a material-benefit screening rule, not the published numerical acceptance test. No automatic full-CV expansion. If failed, retain original inputs. If passed, confirm separately before any promotion. Source dataset historical reuse and reconstruction version differences remain.

## Run order

Use Colab GPU. Cell2 install;3 upload the single new bundle (duplicate names and Files-panel option supported);4 mount Drive;6 configure/plan;7 automatic training/resume;8 progress;9 summarize screen;10 display historical completed-CV context;11 download. Keep EPOCHS50,MAX_NEW_EPOCHS50,RUN_ALL_PENDING=True. Every completed epoch saves resumable state. Restore unchanged source/device/library/configuration after disconnect and rerun training. Large optimizer checkpoints stay in Drive; export includes best weights, preprocessing, memberships, metadata, hashes, histories and validation results.

Send the final ZIP after screen_results.json exists. Screen_passed=False is a valid negative result, not a reason to keep rerunning training or fabricate a success flag. The last completed CV's targets remain unmet; the screen contains no outer-test scores. R2/PCC maximum1; no reported paper MSE benchmark is invented. Serving weights remain unchanged.

## Verification

Three tests cover row preservation/missing indicators, material nonregression gate behavior, and complete miniature nine-fit progression/frozen summary without outer-test outputs. Shared trainer's CPU epoch resume is already tested. Notebook code compiles; extracted bundle planning works with the audited real expression table. Full GPU screening has not run locally.
