# Author-recipe follow-up: maximum 50 epochs

Use notebooks/BIOVYRA_Author_Recipe_50.ipynb with notebooks/BIOVYRA_Author_Recipe_50_bundle.zip. The old notebook remains available for existing experiments; do not resume those folders with the new trainer.

## Changes

- Actual local author-prepared feature values, with original target values. Reordering and float32 conversion only; no additional standardization. All 37,732 pairs and 1,031 features retained. Repeated drug/cell rows are stored compactly and reconstructed exactly; data is not subsampled.
- Kaiming uniform initialization; bias 0.01; dropout 0.1; Adam LR 0.0004 and weight decay 0.00001; batch 12; sqrt(batch MSE + 1e-6) training loss; gradient-value clipping +/-5; early-stop patience 30; maximum 50 epochs.
- Whole inner-tuning RMSE selects the checkpoint. This deliberately differs from author's average batch validation loss and avoids saved-best-test-fold selection. One random pair holdout is retained for matching historical response rows, not published repeated CV. Upstream prepared-input transformation provenance remains limited.
- MAE, MSE, RMSE, R2 and PCC reported. No quartile classes, display Z-scores or MC sampling enter training. CCLE evaluation deferred until preprocessing compatibility is established.
- Model, optimizer, best state, batch-shuffle generator, CPU/GPU RNG and history saved after every completed epoch. Resume was tested against uninterrupted training on CPU with identical resulting weights. CUDA resume has not been exercised locally.

## Cell order

1. Read the introduction.
2. Install/import dependencies.
3. Upload the new author-recipe bundle.
4. Mount Drive.
5. Read configuration notes.
6. Set EPOCHS=50, MAX_NEW_EPOCHS=1, BATCH_SIZE=12, DROPOUT=0.1, SEED=42, DEVICE='cuda'; run the plan.
7. Start/resume one epoch.
8. Inspect history and time estimate. Test metrics remain withheld until training finishes.
9. Download partial or complete evidence. Drive also retains checkpoints.
10. Read resuming and interpretation notes.

After timing one epoch, change only MAX_NEW_EPOCHS to 5. Rerun cell 6, then cell 7. Repeat cell 7 for each chunk; run cell 8 to inspect progress. If runtime restarts, rerun setup/upload/Drive/configuration with the same device/settings/code/package version, then resume. A mid-epoch interruption loses only that unfinished epoch. Do not change max epochs or batch size for an existing experiment. A new configuration needs a new folder.

Batch 12 requires 2,264 optimizer updates per epoch for current fitting rows, versus 107 at batch 256. This is more work per epoch; GPU timing must be measured rather than promised. No GPU access is restored by changing notebook settings. Avoid launching a long CPU run on the user's laptop if compute is constrained.

Send the complete downloaded ZIP once completion.json exists. It includes final tuning/test metrics, predictions, best weights, membership, history, protocol, hashes and resumable state. Keep final test interpretation limited by historical reuse. These files do not automatically install a model. No paper-beating result, clinical validity or production readiness is established by preparing this experiment.
