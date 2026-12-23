# BIOVYRA uploaded-run audit and CPU correction experiment

The second upload ran AdamW/dropout 0.1, learning rate 0.0001, one seed, maximum 50 epochs. Completion hashes and prediction-derived metrics were verified. Validation RMSE 0.417772 did not improve on the previous AdamW/0.1 validation RMSE 0.415299. The best lower-rate checkpoint was at epoch 50: this slower run had not demonstrated a final plateau. Historical holdout RMSE 0.421954, MAE 0.312657, R2 0.878738, PCC 0.937615. No serving model was replaced.

## Substantive diagnostic performed locally

The original four-model upload's AdamW/dropout 0.1 network was selected by its inner-tuning RMSE. Upload hashes, feature/data identity and membership were verified. Two CPU XGBoost models learned residual response around fitting-only shrunken drug means. Unknown drugs use the fitting global mean. Depths 4 and 7, maximum 1000 rounds, early stopping on inner tuning. The tree/FNN blend weights were selected on inner tuning. No quartile classes or display Z-scores participate in model fitting.

Validation selected depth-7 blend: tuning RMSE 0.403366 versus network 0.415299. Historical holdout RMSE improved 0.421209 -> 0.409821; MAE 0.312150 -> 0.303318; MSE 0.177417 -> 0.167953; R2 0.879166 -> 0.885612; PCC 0.937707 -> 0.941377. CCLE RMSE improved 1.115939 -> 1.029284, but R2 remains negative (-0.371381). This is not reliable cross-dataset transfer.

The earlier historical-split blend's RMSE 0.408352 remains numerically better than the new candidate's 0.409821. These candidates have different fitting/tuning memberships; do not declare a matched win over the earlier blend. None of these results establishes superiority over the paper's repeated-CV reference (MAE 0.24, RMSE 0.35, R2 0.92, PCC 0.96).

## Reproduction audit

Author executable code uses prepared inputs directly, Kaiming initialization/bias 0.01, Adam LR 0.0004/weight decay 0.00001, RMSE loss, batch 12 and epoch ceiling 800. The controlled Colab experiment uses fitting-only standardization, Xavier/zero bias, MSE, batch 256, weight decay 0.0001 and ceiling 50. Actual architecture dimensions agree. These differences mean the recent experiment is not an exact reproduction. They do not prove which difference causes the gap. Prepared DGNet/EXP differences in the earlier data audit are feature-wise affine; standardization may cancel such rescaling, so do not assert that rescaling is the cause. Keep inner-validation checkpoint selection rather than copying the author's saved-best-test-fold selection.

## Limits and next decision

Retrospective historical test reuse; tuning reused for early stopping, candidate and blend selection. One seed, random pair holdout, no independent final confirmation, no exhaustive unseen-entity claims. Keep serving checkpoints unchanged. Next prioritize a matched baseline protocol and predefined inner-validation model selection, followed by repeated/nested evaluation. Do not ask for exhaustive LODO/LOCO of a weak candidate yet. New clinical, production and cross-source claims are unsupported.

## Files and app

Evaluation -> Comparison analysis now includes Verified uploaded Colab results and Complementary tree and blend diagnostic. Both datasets' measured tables and original comparisons remain labelled separately. Restart Streamlit to refresh cached report tables. No live visual verification was performed for this update.

Optional reproducibility: notebooks/BIOVYRA_CPU_Diagnostic.ipynb and BIOVYRA_CPU_Diagnostic_bundle.zip, original four-model results ZIP. This CPU experiment was already run locally; the user need not repeat it. It is not resumable mid-run. The source and leakage-prevention/blend tests are included in the workspace.
