# BIOVYRA run order
Updated 19 November 2026

## 1. View the existing application

Open PowerShell in the project directory:
C:/Users/vaish/3-1_PS_Skilling/3-1_PS_Project(Drug_Sensitivity_Prediction)

Run:
    .\.venv\Scripts\python.exe -m streamlit run app.py

Open the Local URL printed in the terminal. Keep that terminal running. Ctrl+C stops the app.

Overview shows the project workflow. Predict runs the released model for a supported drug/cell selection. Evaluation -> Comparison analysis -> Training dropout 0.1 versus 0.2 shows the completed local experiment. Explainability provides SHAP and Integrated Gradients. Methods & deploy provides method coverage and the research tools.

Running the app uses saved checkpoints. Training occurs through the experiment script or Colab notebook.

## 2. Open the experiment notebook

Open Google Colab. Choose File -> Upload notebook and select:
    notebooks/BIOVYRA_Dropout_Comparison.ipynb

Choose Runtime -> Change runtime type -> a GPU if available.

Run notebook cells in top-to-bottom order:
1. Read the introductory method description.
2. Install/import dependencies. Check that the device is CUDA if using GPU.
3. Upload notebooks/BIOVYRA_training_bundle.zip when the upload cell prompts.
4. Mount your own Google Drive through the next cell's authorization prompt.
5. Configure the experiment and run its planning cell.
6. Run the separate Start or resume training cell.
7. Read the complete metric and aggregate tables.
8. Run the download cell after completion. Results also remain under MyDrive/BIOVYRA_experiments.

For the initial controlled test use:
    MODE = "holdout"
    RATES = [0.1, 0.2]
    SEEDS = [42, 43, 44]
    EPOCHS = 60
    FOLDS = 10
    BATCH_SIZE = 256

The notebook uses an experiment-specific directory name. A resumed run must retain the same mode, rates, seeds, epochs, folds, device, batch size, code and data. Completed fits are verified by file hashes and skipped. An incomplete fit restarts from epoch one. Optimizer/epoch-level resume is unavailable.

## 3. Assess the first experiment

Check all of the following across seeds:
- GDSC assay MAE, MSE, RMSE, R2 and PCC.
- External CCLE errors on the same model-specific rows.
- Deterministic-to-MC gap.
- MC SD, observed interval coverage and interval width.
- Counts of pairs improved and worsened.
- Training curves and the epoch selected by inner tuning.

The local 25-epoch test improved GDSC slightly with p=0.2 but worsened CCLE and increased the average deterministic-to-MC gap. A consistent benefit across the chosen target task is needed before adopting the setting.

Hyperparameter selection should use inner tuning or nested selection. Reporting the rate chosen after inspecting multiple test comparisons requires disclosing that reuse. Fresh independent final evaluation remains necessary.

## 4. Run generalization experiments

Use a separate configuration/run for each mode:
- MODE="cv", three seeds, FOLDS=10 gives 60 total fits for two dropout rates.
- Five seeds with MODE="cv" gives 100 fits for two rates. PathDSP's repeated-CV concept is reproduced only in its split structure; the current training recipe and supplied feature representation still differ.
- MODE="drug" tests groups of drugs excluded from training and tuning.
- MODE="cell" tests groups of cells excluded from training and tuning.
- MODE="lodo", one seed, two rates gives 288 fits on the current 144-drug GDSC table.
- MODE="loco", one seed, two rates gives 638 fits on the current 319-cell table.

The planning cell prints the exact planned fit count. Start with one seed for exhaustive runs, inspect resource/time behavior, then extend repetitions as appropriate. Colab session limits may require resuming.

GDSC-to-CCLE results assess transfer between supplied assay datasets. They do not imply that all biological cell identities are unseen.

## 5. Read the saved files

protocol.json records configuration, feature order, input hash and completion count.
metric_comparison.csv contains per-model, source and inference-method metrics.
pooled_oof_metrics.csv appears after complete pair CV and combines one held-out prediction per GDSC pair per seed.
paired_improvement_counts.csv compares rates on identical rows.
Each seed/fold/rate has a model, scaler, training history and both datasets' prediction tables.
Each completed fit has a hash manifest. A changed or missing completed output causes resume to stop.
Do not aggregate repeated CCLE predictions as independent samples. They are predictions from different trained models on the same external dataset.

## 6. Bring results back for model review

Download the full ZIP, including manifests, protocol, memberships, scalers, checkpoints, histories and prediction tables. Save it in a separate research directory in the project.

Review the intended prediction task, tuning selection, repeated-seed performance, subgroup errors, external transfer and calibration. A candidate's dropout probability, feature order and scaler must be restored with its weights. Loading only a .pt file is insufficient to establish preprocessing compatibility.

Installing a serving model requires updating its artifact metadata/manifest, checking held-out predictions, and regression-testing API, UI, Z-score references, explanations and reports. The existing experimental checkpoints remain evidence files pending that review.

## 7. Local alternative

For a new local experiment:
    .\.venv\Scripts\python.exe scripts/compare_training_dropout.py --output research/dropout_holdout_multiseed --mode holdout --rates 0.1 0.2 --seeds 42 43 44 --epochs 60 --device cpu --plan-only

Start/continue using the exact same arguments plus --resume, omitting --plan-only:
    .\.venv\Scripts\python.exe scripts/compare_training_dropout.py --output research/dropout_holdout_multiseed --mode holdout --rates 0.1 0.2 --seeds 42 43 44 --epochs 60 --device cpu --resume

Use a new output directory when changing experiment settings.

## Corrected PPT review completed

Oncopath Final Forever last ppt.pptx became available and all 12 slides were reviewed.
Slides 4–5 report the original paper CV, LODO, LOCO and external-study results.
Slides 9–10 retain the friend's original tenfold reproduction RMSE 0.426, R2 0.874 and MAE 0.3156. They provide no new completed dropout-0.2 evaluation.
Slide 11 acknowledges relative Q25/Q75 labels and uncalibrated dropout intervals. Slides 6 and 8 still describe a 95% interval/confidence feature, whose coverage needs empirical validation.
Evaluation -> Comparison analysis -> Paper and supplied notebook reference metrics now lists the published CV/LODO/LOCO figures and the reported notebook result with explicit protocol labels.
The Colab run order above applies to the corrected deck.
