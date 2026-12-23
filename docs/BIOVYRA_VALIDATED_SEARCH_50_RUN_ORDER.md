# Controlled search and acceptance checks

Files: notebooks/BIOVYRA_Validated_Search_50.ipynb and notebooks/BIOVYRA_Validated_Search_50_bundle.zip. Run this new version separately from old experiment folders. No automatic serving-model installation.

## Purpose

Five predefined seed42 fits compare the controlled AdamW/Xavier/MSE baseline with Kaiming initialization only, RMSE loss only, MAE loss only and a fitting-drug-centered residual model. Shared settings: dropout 0.1, AdamW LR 0.0004/weight decay 0.0001, batch256, validation-driven ReduceLROnPlateau, early stop12 and maximum50 epochs. Scheduler is shared with the matched baseline; it is a change from older runs, not an isolated ablation against their saved checkpoints.

The winner is selected by inner-tuning RMSE and MAE tiebreak. Baseline and selected family repeat at seeds43/44. At most nine fits. This is a bounded diagnostic search, not a guarantee to beat the paper.

Fitting/tuning/blending/test rows are separate (approximately70/10/5/15 percent). Input preprocessing and drug offsets use fitting rows only. Candidate choice uses tuning rows; blending weight uses blend rows only. Reserved test results appear only upon explicit finalization, which freezes training for the run. The data was used in previous research: this reserved split is not genuinely new independent external validation. No published repeated-CV or unseen-drug/cell claim.

## Run order

1. Read introduction and budget.
2. Install dependencies.
3. Upload the matching validated-search bundle.
4. Mount Drive.
5. Read configuration notes.
6. Configure EPOCHS=50, MAX_NEW_EPOCHS=50, RUN_ALL_PENDING=True, DEVICE='cuda'; run plan.
7. Start/resume all pending fits. By default the cell advances automatically and stops when training completes. Every completed epoch saves model, optimizer, scheduler and RNG. If interrupted, restore the same setup and rerun; only the unfinished epoch restarts. GPU resume is not locally verified; CPU resume was tested for exact weights.
8. Read progress, screening and confirmation tables. No test metrics yet.
9. Read finalization notes.
10. Finalize and display matched baseline/candidate metrics, published numerical targets and acceptance flags.
11. Export/download evidence. Best weights and necessary preprocessing are included; large optimizer checkpoints remain in Drive for resume.
12. Read future-version and evidence limitations.

Do not run old configuration cells in this new notebook. Do not change recipes, data, device, epochs or package version mid-run. MAX_NEW_EPOCHS may change for work chunking. If RUN_ALL_PENDING=False or the invocation cap is reached, rerun the training cell to continue. Download partial evidence only for backup; final_results.json must exist before final interpretation.

## Acceptance and future changes

The report checks nonregression against a matched baseline for all five metrics, at least one strict improvement, and numerical published targets (MAE<0.24, RMSE<0.35, R2>0.92, PCC>0.96). No paper MSE benchmark is invented. Numeric success is not a matched-paper superiority claim because evaluation protocols differ. Independent validation and serving promotion remain false until further review.

Freeze the actual validated release; later changes go to separate experiments. Repeated test-driven selection requires nested validation or genuinely new final data. The process can reject regressions and preserve an older release, not guarantee every proposal succeeds. UI, Q25/Q75 and display Z-scores do not participate in training.

## Verification

Four tests cover disjoint splits, fitting-only offsets, exact CPU epoch resume, candidate-gate failures, full miniature search progression and frozen final evaluation. Notebook code cells compile. A standalone extracted bundle planning run checks imports and data packaging. Full real-data GPU training has not been executed locally.
