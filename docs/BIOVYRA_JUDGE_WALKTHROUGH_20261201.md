# BIOVYRA demonstration and architecture walkthrough

## Current evidence and changes

Latest completed experimental tenfold CV blend mean-fold scores: MAE0.2869225,MSE0.1501592,RMSE0.3874428,R2 0.8962981,PCC0.9468868. Pooled scores are separate (RMSE0.3875044,R2 0.896378). Experimental Spearman cannot be recovered from summary metrics; original prediction ZIP is no longer in Downloads. Released model GDSC holdout7547 pairs: MAE0.3097115,MSE0.1761251,RMSE0.4196727,R2 0.8800463,PCC0.9385103,Spearman0.9144304. Published PathDSP repeated-CV reference: MAE0.24,RMSE0.35,R2 0.92,PCC0.96; no MSE/Spearman reference supplied. Dataset/protocol/version differences remain. Do not mix experimental CV with serving model performance.

December1 changes: BIOVYRA browser title; Overview workflow/evidence explorer with interactive stages, pooled/mean-fold switch and evidence JSON download; theme-token surfaces, card depth and subtle hover tilt; reduced-motion CSS retained. Inference weights, preprocessing and target calculations unchanged. Rendering/navigation/aggregation tests passed for the new explorer. Live browser light/dark visual review is not yet performed; don't call the whole UI newly verified.

## Open and demonstrate

Open PowerShell in the project directory. Run `.\.venv\Scripts\python.exe -m streamlit run app.py`. Open the Local URL printed, usually http://localhost:8501. Keep terminal running. Restart after code changes. The optional API is a separate process: `.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000`. Swagger reference is http://127.0.0.1:8000/docs. Streamlit uses Python inference directly; it does not require the optional API server to run.

1. Intro: user's BIOVYRA video, transition and replay. Reduce motion and theme select are available. Scientific3D scenes are illustrative, not simulations of drug action or patient biology.
2. Overview: click the workflow/evidence expander. Select a stage to explain input availability, preparation, inference, interpretation and verification. Switch between pooled and mean-fold tables; explain they are different aggregation methods. Download evidence. Three main workflow cards guide the product story.
3. Predict: search drug and cancer-cell-line catalogues; submit prediction. The saved model runs on numeric features, not on the typed names alone. The app displays the selected route, response, converted IC50, relative reference instruments and available observation. History stores recent session predictions and can be exported. No observation means no per-pair measured error can be claimed.
4. Q25/Q75: same-drug fitting reference, not universal clinical thresholds. Positive target Z on negative-log IC50 points toward relative sensitivity; the concentration-oriented display Z has the opposite sign. Above targetQ75 points to sensitivity and below targetQ25 to resistance; concentration directions reverse. Classification and relative position do not enter the regression loss.
5. Uncertainty: MC dropout repeats predictions with dropout active; mean/SD and ranges describe model draws. Width and measured coverage must be assessed. Mean±1.96SD is not proof of calibrated observation coverage or a confidence probability for one patient.
6. Evaluation: selected-pair comparisons, drug ranking, validation, scale and comparison-analysis tabs. Serving holdout, external CCLE transfer, joint candidate and uploaded experiments answer distinct questions. Exports include evidence and model identity. Research plots may expose error tails; retain them rather than hide difficult cases.
7. Explainability: group Shapley across5 groups, approximate feature SHAP, optional Integrated Gradients and pathway context. Signed contributions explain model behavior; they do not prove causation. Report top10/20 features as model attributions, not experimentally validated biomarkers.
8. Methods & deploy: input architecture, original versus current methods, research extensions, source limitations and operational information. The platform does not rerun the complete upstream NetPEA/permutation preprocessing when making a prediction.

## Backend path through the files

`app.py`: configures Streamlit, invokes intro/theme, caches resources and dispatches section UI. The Overview evidence module does not participate in model inference.

`pathdsp/data.py`: reads the versioned core archive, validates numeric matrices and identifiers, intersects available feature entities, joins response metadata and constructs feature vectors. Five groups total1031 dimensions: CHEM256,DGNet196,EXP187,MUT196,CNV196. The187-expression limitation is retained openly. App inference can load compact drug/cell feature tables without materializing every pair.

`pathdsp/inference.py`: loads saved model/preprocessing resources, checks feature compatibility, chooses source-specific route, runs bounded batches and returns predictions/evidence. GDSC uses released GDSC model; CCLE uses a separately trained joint candidate. Joint within-source results must not be described as independent GDSC-only transfer.

`pathdsp/model.py`: FNN layers1031->1000->800->500->100->1, ELU and dropout. Saved fit-only median/mean/SD preprocessing is reused. Training is separate from opening the app. Experimental scripts are research pipelines and do not install their checkpoints automatically.

`pathdsp/ic50.py`: target/concentration conversion and same-drug references. Supplied targets interpreted as negative-log10 IC50; concentration units remain qualified by source assumption. Unit verification remains an evidence gap.

`pathdsp/uncertainty.py`: private MC-dropout execution avoids changing the shared inference model. Uncertainty cannot establish independent clinical correctness.

`pathdsp/explain.py` and `paper_extensions.py`: model explanations. Group-level Shapley and approximate gradients differ in cost/meaning. Integrated Gradients uses a reference baseline and completeness check.

`pathdsp/evaluation.py`, `evaluation_ui.py`, `milestone.py`: evidence assembly and display. December evidence includes the completed one-repetition CV without implying model deployment. `pdf_report.py` generates research reports; `workspace_report.py` assembles output records. Exports retain limitations.

`pathdsp/interface.py`, `interactive.py`, `lab_visuals.py`, `ui/lab.css`, `ui/studio.html`: theme, navigation,3D illustrative scenes, response instruments and chart interaction. Existing explicit controls and Reduce motion are intended to make visual exploration manageable. Rendering performance depends on device; visuals are not benchmark proof.

## Optional API

FastAPI `api.py` exposes GET /health/live (process alive), GET /health/ready (resources and sample inference operate), GET /v1/intended-use (research boundaries), GET /v1/model-card (model/evidence metadata), POST /v1/predict (validated pair requests, maximum256). Unknown request fields are forbidden. `operations.py` provides bounded per-process controls and optional hosted-research secret enforcement. Local127.0.0.1 binding is for the user's computer. Public hosting still needs TLS, appropriate auth, ingress controls, deployment-specific load/security/recovery checks and monitoring. A successful health check is not clinical or production certification.

## What judges can honestly conclude

Implemented: interactive research interface, saved inference, evidence exports, interpretability, relative reference displays, experimental comparison and optional bounded API. Measured model enhancements exist, but published numerical targets are unmet. Prospective patient outcomes, treatment selection, doses, independent interval calibration and production capacity are not established. Doctors may inspect the research evidence, but this cell-line prototype should not direct patient care or replace wet-lab/clinical validation. Production readiness requires evidence from the intended hosted environment, not just code or an attractive dashboard.

Suggested statement: "BIOVYRA is an interactive research interface for pathway-based cancer-cell-line drug-response estimates. It combines saved model inference, transparent comparison, model explanations and reproducible exports. Its current experimental enhancement improves a matched baseline, while independent clinical validity and superiority over the published benchmark remain unproven."
