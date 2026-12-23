# BIOVYRA training review and execution guide
Updated 19 November 2026

## Findings from the supplied notebook and presentation

The screenshot matches the notebook's cell 24 output. The underlying run finishes in cell 4 and reports MSE 0.1817553, RMSE 0.4263277, R2 0.8745744 and PCC 0.9353058. Cell 24 adds MAE 0.3156 from the saved response/prediction table.

The notebook's later cells 32–33 create a separate code directory and replace Dropout(p=0.1) with Dropout(p=0.2). Cells 34–35 report that /content/input.txt is absent. The supplied notebook has no subsequent successful training invocation or completed 0.2 evaluation. It establishes a code change, while the supplied numerical result belongs to the earlier run.

The source displayed in cell 27 uses four hidden layers with widths 1000, 800, 500 and 100 and dropout 0.1 after each. Its comment lists five hidden layers but the executable architecture has four. Cells 28–29 show tenfold cross-validation and pooled out-of-fold metrics.

The original script uses Adam, learning rate 0.0004, batch size 12, up to 800 epochs, Kaiming initialization and RMSE loss. BIOVYRA's released GDSC recipe uses Xavier initialization, AdamW and MSE with a larger batch and its saved prepared-feature representation. These differences can affect errors even when widths match.

The original displayed script picks its exported best-fold model by test-fold RMSE. That selection uses test outcomes. A deployment checkpoint should instead be selected by training/validation evidence and evaluated on an untouched final test.

The shared Drive folder was accessible in the browser. It listed input.txt, training_log.txt, a code-backup directory and a results directory. Results listed the tenfold Loss.txt, Prediction.txt and best_model.pt files, dated 2 November. The prediction-table download failed, so its raw rows were not independently recomputed here. The folder inventory alone cannot establish a completed 0.2 run.

The presentation quotes the paper's MAE 0.24, RMSE 0.35, unseen-drug RMSE 0.98 and unseen-cell RMSE 0.59. These are published reference values with different protocols. The presentation's own tenfold reproduction is RMSE 0.426 and MAE 0.3156. That inconsistency appears in the earlier deck. The corrected 12-slide deck removes that note and retains MAE 0.3156. Its claimed sub-5-ms performance requires a reproducible benchmark including the intended preprocessing and serving path.

## What a dropout experiment must measure

Training dropout 0.2 randomly suppresses 20% of activations at each dropout call. PyTorch rescales retained activations during training. Ordinary inference disables dropout. MC inference deliberately activates the configured dropout for repeated stochastic outputs.

Distinguish three quantities:
- Absolute error between the point estimate and the measured response.
- Absolute difference between deterministic output and MC mean.
- SD across MC draws, and measured-response containment within the reported range.

A smaller deterministic/MC difference alone does not establish smaller assay prediction error. Different dropout rates can change model regularization, learned weights, bias and spread. A useful rate must be evaluated across identical splits, tuning rules and several seeds.

## Experiment delivered

scripts/compare_training_dropout.py trains fresh 0.1 and 0.2 FNNs with identical initialization seed, batch order, split membership, fitting scalers, optimizer settings, early-stopping rule and evaluation rows.

Modes:
- holdout uses one random 80/20 outer pair split, with inner tuning.
- cv uses shuffled K-fold pair validation and saves pooled out-of-fold metrics.
- drug and cell hold out groups of drugs or cells.
- lodo and loco refit once for every individual drug or cell line.
- Inner validation uses disjoint groups for grouped modes.

Every model is separately trained with its stated probability. Each model saves weights, fitting scaler, training history and all measured-pair predictions. A protocol records configuration, versions, feature names and the input archive hash. The script reports GDSC test and GDSC-to-CCLE external errors. For each it saves deterministic and 30-pass MC outputs, SD, empirical percentiles, mean ±1.96 SD, prediction errors and empirical coverage.

Cross-validation external CCLE rows are repeated for each fold model. They remain model-specific transfer evaluations. Only GDSC pooled out-of-fold predictions have one test estimate per pair per seed.

The experiment uses the current 1,031-feature BIOVYRA bundle and modified training recipe. It is a controlled local architecture experiment, with its limits disclosed. It does not duplicate all historical PathDSP settings.

## Running in Colab

1. Open notebooks/BIOVYRA_Dropout_Comparison.ipynb using Colab's Upload notebook option.
2. Choose a GPU runtime if available.
3. Run the dependency cell.
4. Run the upload cell and select BIOVYRA_training_bundle.zip.
5. Begin with MODE="holdout", RATES=[0.1,0.2], three seeds and 60 epochs.
6. After reviewing the holdout workflow, run MODE="cv" with ten folds and several seeds.
7. Run drug/cell grouped experiments. Exhaustive lodo/loco take many fits.
8. Download the complete result ZIP.
9. Review protocol, membership, tuning results, test errors, MC error and coverage, and external transfer.
10. Before installing a checkpoint, verify feature order, scaler, dropout configuration, intended source routing and inference compatibility.

Colab supplies compute. A GPU can shorten training, while fair splitting, correct preprocessing and complete metrics determine what the experiment establishes. GPU/CPU numerical results can vary.

## Application backend, entry point to result

app.py imports the presentation, data, inference, explainability and report modules. It sets up the page and intro, applies the selected theme, and uses the navigation selection to execute one page.

pathdsp/intro.py registers the packaged MP4 endpoint. Its file-content hash versions the video URL. portal.js handles playback, skip/replay, reduced motion and saved presentation preferences.

pathdsp/interface.py draws the BIOVYRA wordmark, theme controls, search inputs and catalogues. Search filters identifiers. Source resolution selects compatible drug and cell features. The themed illustration is loaded from ui/studio.html.

pathdsp/data.py defines the GDSC and CCLE file map. It reads the archive, joins named feature blocks, tracks available identifiers and retains the response matrix. A feature vector concatenates the selected drug and selected cell rows. The model uses those features to estimate the response. Assay lookup supplies the measured value where available.

pathdsp/model.py defines the FNN, preprocessing functions, training helpers, metrics and model bundle loading. The network is Linear -> ELU -> Dropout for four hidden blocks, then one output neuron.

pathdsp/inference.py loads cached checkpoints and metadata, validates dimensions, applies the saved scaler and runs bounded batch inference. The CCLE candidate uses its own preprocessing and reverses its internal target standardization. Pair-scope metadata identifies development exposure.

pathdsp/ic50.py converts negative-log response to concentration, loads fitting-only drug reference measurements, calculates Z and quartiles, and builds scale interpretation tables. Concentration-oriented Z and response-oriented Z have opposite signs.

pathdsp/explain.py calculates exact group Shapley values and approximate feature Gradient SHAP. Group contributions share the chosen reference baseline. pathdsp/paper_extensions.py provides Integrated Gradients with its completeness residual and the research pathway-score comparisons.

pathdsp/uncertainty.py makes a private model copy for dropout draws. Its generator is local to the analysis. It calculates draw means, SD, percentile ranges and mean ±1.96 SD. These are compared with measured responses where available.

pathdsp/biology.py and cell_context.py provide packaged annotations and supporting evidence. structures.py supplies molecular structure views. Biological annotations and gene perturbation evidence require interpretation alongside assay performance.

pathdsp/comparison_ui.py ranks candidate drugs for a cell or cells for a drug. Its references and observations retain source and fitting/test scope.

pathdsp/evaluation.py assembles selected-pair values, saved evaluations, rankings, SHAP, method notes and evidence tables. evaluation_ui.py renders the evaluation tabs and downloads. interactive.py supplies common scientific plots, hover details and zoom controls.

pathdsp/workspace_report.py captures generated session outputs. pdf_report.py generates the compact PDF. The HTML and ZIP retain fuller tables and figures. Session prediction history resides in Streamlit session state.

api.py provides optional HTTP model serving. operations.py adds authentication configuration, validation controls, per-process limits and request timing. Dockerfile packages a non-root service with a health check.

## Frontend page walkthrough

Overview displays the intro/scientific scene and workflow cards. Select a drug and cell line leads into the Predict workflow.

Predict searches the two catalogues, runs inference on click, displays transformed and concentration estimates, available measurement and reference Z. The two gauges show mean-relative position and quartile-relative bands. Hover/tap reads band bounds and fitting-panel proportions. The reference-band section provides explanations and a CSV download. MC, supporting evidence, matched comparisons, batch upload and session history are additional controls.

Evaluation shows selected-pair evidence, drug comparisons, local explanations, score definitions and IC50 scales. Comparison analysis shows saved deterministic/MC results, per-pair errors, transfer agreement and the offline blend experiment. Report generation collects the current outputs and prepares downloads.

Explainability exposes SHAP theory, a selected pair, exact group contributions, waterfalls, a contribution network and optional feature explanations. Top 10/20 and category filters control display. Integrated Gradients is an additional explanation check.

Methods & deploy describes architecture, source inputs, training scope and deployment configuration. Research tools run expression ssGSEA, pathway-method comparisons, mutation/CNV gene-set analysis, the saved separate ensemble and metadata lookup. The literature table distinguishes implemented components and reproduction needs.

Theme controls set Light, Dark or Default. Reduce motion changes animation behavior. A subset of broad browser theme checks still needs completed live verification after recent CSS changes.

## Why the paper and our scores differ

The paper reports repeated random CV and exhaustive held-out-entity experiments. The friend's notebook reports a particular tenfold run. The current release's headline is a fixed historical pair holdout. Data representation, feature count, split seeds, preprocessing, initialization, optimizer, loss, batch size, epoch limit and stopping rule all matter. CCLE also has assay differences and response censoring.

Compare paper reference values with clearly named protocol rows. Compare new 0.1 and 0.2 candidates directly on their shared test rows. Select tuning settings before inspecting the final test. Keep every candidate's complete evidence so errors, spread and generalization can all be assessed.

## Completed local paired experiment

A one-seed 25-epoch comparison completed for dropout 0.1 and 0.2. Both rates used identical fitting/tuning/test membership and the same training recipe. This is an exploratory random pair holdout with a different tuning split and training budget from the released checkpoint.

| Cohort and method | RMSE p=0.1 | RMSE p=0.2 |
|---|---:|---:|
| GDSC deterministic | 0.43144 | 0.42974 |
| GDSC MC mean | 0.43330 | 0.42784 |
| External CCLE deterministic | 1.03193 | 1.11207 |
| External CCLE MC mean | 1.02012 | 1.08496 |

For GDSC, mean deterministic-to-MC gap rose from 0.03658 to 0.04448. Mean MC SD rose from 0.16650 to 0.16963. Empirical central draw-range coverage rose from 54.25% to 55.59%. Mean ±1.96 SD coverage rose from 60.20% to 60.74%.

Dropout 0.2 improved deterministic absolute error for 3,805 of 7,547 GDSC pairs and worsened it for 3,742. It improved 3,909 of 10,602 external CCLE pairs and worsened 6,693. The mixed generalization results do not justify promoting this candidate on the present evidence.

Inspect research/dropout_comparison_20261119 for both checkpoints, scalers, learning histories, complete measured-pair output tables, paired error differences, metrics and the comparison plot. Evaluation -> Comparison analysis also includes the completed experiment metrics.

Three experiment-specific tests passed, covering CV test membership, drug-exclusion boundaries and the configured dropout probability. Notebook Python cells compiled and the shipped training bundle imported successfully in a separate extracted directory. Colab execution and full repeated CV/LODO/LOCO experiments have not been performed in this update.


## Corrected presentation review

The replacement Oncopath Final Forever last ppt.pptx was reviewed after it became available. It has 12 slides. The updated performance comparison removes the earlier unavailable-MAE note and the claim of an identical evaluation setting. It still reports the original tenfold result, with no completed 0.2 training metrics.
Published CV/LODO/LOCO values are now listed in the Evaluation comparison reference expander and complete evidence tables. These rows are identified by source and evaluation protocol.
The deck still contains a claim of 95% intervals/confidence while its limitations slide acknowledges uncalibrated intervals. Empirical measured-response coverage must determine the interval interpretation.
The positive/negative sign of a raw log response also depends on concentration units. Larger negative-log response indicates lower concentration; its sign alone does not establish a drug-specific relative class.
The previous notebook, training bundle and run-order guide remain the executable deliverables for the controlled experiment.
