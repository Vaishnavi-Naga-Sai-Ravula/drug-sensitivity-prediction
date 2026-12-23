# PathDSP implementation and verification handover

6 November 2026 · local project folder only

## Implemented application changes

| Area | Implementation | Evidence |
|---|---|---|
| Intro | Original supplied 7.93-second video, muted playback, immediate Skip, natural end transition, Replay, autoplay/error fallback, session persistence, system reduced-motion skip | `scripts/check_transformation_browser.py` |
| Overview | Preserved molecule/cell/pathway scenes; added interactive DNA helix, entrance reveal, pause, pointer depth, reduced motion and animation cleanup | Browser screenshots in `.local_training/transformation_browser/` |
| Predict | Combined GDSC/CCLE catalogue, name-only options, real-value animated IC50 needle gauge, precise concentration axis, observed marker, z-score marker, provenance, applicability and missing-response status | Browser Afatinib example and numerical tests |
| Molecular structure | Lazy PubChem name lookup and atom/bond 3D view, with offline Afatinib conformer (CID 10184653, 59 atoms) | `app_data/structures/Afatinib.json`; source link in UI |
| Evaluation | Preserved five tabs; selected-pair parity across GDSC/CCLE/mixed routes; filterable and sortable rankings; real metrics, split evidence, comparative models, downloadable evidence | `outputs/transformation/export_verification.json` |
| Explainability | Both catalogues, correct model-specific preprocessing and inverse response transform for local SHAP, real contribution graph, narrative reports, feature/group explanations | Additivity and serving parity checks |
| Biological explorer | 5,314 exact-name DGIdb records for 142 catalogue drugs; source table, downloadable evidence, optional 3D drug–gene graph | `app_data/drug_gene_evidence_provenance.json` |
| Methods | Clickable stage descriptions, animated data flow, interactive 3D architecture schematic, actual 1,031 input and 1000/800/500/100 hidden dimensions | Browser Methods page; precomputed-feature labels |
| Themes/accessibility | Navy/teal dark mode, light mode, legible search and dropdown surfaces, responsive controls, motion alternatives, text/table alternatives for scientific plots | Browser desktop/mobile checks |
| Reports | Removed the three requested redundant standalone sections and associated filler. Retained Research validation findings, complete CSVs, source tables, real figures and evidence ZIP | HTML/ZIP checks and generated sample report |
| Ranking | Removed patient-health column from displayed and raw ranking tables. Added observation status, applicability, source/model routing and uncertainty status | Numerical/report tests |
| Engineering | Shared serving/explanation preparation, bounded cached resources, existing semaphore/API limits, defensive public lookup, explicit XSRF/CORS, Docker context exclusions and tested Windows package reference | API/regression checks; `constraints-windows-tested.txt` |

## Scientific findings

The processed matrices define the response as negative log10 IC50. Conversion is `10**(-target)`. Molar pIC50 would be six units higher if the original unit is μM; it is not silently substituted. The supplied paper describes log-transformed IC50 and the CCLE 8 μM cap, but the exact original assay protocols and concentration units are not independently established by the processed archive. Concentrations remain explicitly conditional on the supplied μM convention.

Display z-scores remain `(log10(IC50) - same-drug GDSC-fit mean) / same-drug GDSC-fit SD`. Zero is a reference mean; signs describe relative concentration, without universal clinical thresholds. Fitting rows alone define these references. Model weights and stored experimental observations were preserved.

Afatinib × ACH-000681 reproduces target −1.1390219, concentration approximately 13.77 μM and z-score +0.7044. The local Model.csv maps this cell to A549 / A549_LUNG / SIDM00903. SIDM00903 has no complete feature profile in the bundled GDSC catalogue; the CCLE response matrix contains no Afatinib observation. Consequently the displayed estimate is an exploratory cross-source extrapolation, not a measured value or a confirmed accurate response. Cell split membership alone does not validate this combination.

The complete missing-response inventory contains 8,204 GDSC and 392 CCLE feature-compatible pairs with empty experimental response entries. All these entries have identifiers in the corresponding response matrix, so the direct cause is an empty response entry rather than a failed join. Daporinad has 155 such GDSC cells and BI-2536 has 311. No available observation was replaced by a prediction; no error was calculated from missing ground truth.

Matching feature names enables computation, not proof of assay equivalence. A new diagnostic forces GDSC drug features with CCLE cell features for six exact shared drug names on candidate-held-out CCLE cells. Across 525 measured pairs, MAE is 0.2811, RMSE 0.5016 and pooled R² 0.7937. Per-drug and lineage results and a training-only per-drug mean baseline are retained in the diagnostic outputs. Paclitaxel and Sorafenib have negative per-drug R². This post-development diagnostic does not validate GDSC-only drugs such as Afatinib and is not untouched final certification.

The training-only per-drug mean baseline has MAE 0.2848, RMSE 0.4910 and R² 0.8024 on that diagnostic subset. The model has slightly lower MAE but worse RMSE/R²; this does not support claiming uniform superiority. Pooled results can conceal weak within-drug performance.

The served CCLE model was trained with other CCLE cell lines. Its score remains distinguished from the historical GDSC-only external transfer score. Historical research candidates' conformal intervals are not shown as intervals for the serving models. SHAP is model attribution, not biological causation; DGIdb associations and PubChem conformers are separately labeled evidence.

## Verification and generated artifacts

- All 46 scientific, API, data-integrity, recovery, research, UI and report regression tests passed: `outputs/transformation/test_results.log`.
- Real Chrome acceptance checks: `.local_training/transformation_browser/results.json`, covering natural video completion, Skip/Replay, both themes, five pages, prediction, mobile layout and media/motion fallbacks.
- Final browser results are also retained at `outputs/transformation/browser_acceptance.json`. The exported HTML was rendered with internet access disabled: 25 charts and 39 complete embedded CSV downloads, with the candidate comparison present and no JavaScript page errors (`offline_report_check.json`).
- Serving versus evaluation/export agreement: `outputs/transformation/export_verification.json`. Group SHAP additivity residuals are below 1e−4. HTML and ZIP exports retain all table rows and pass archive integrity checks.
- Complete example HTML report and evidence ZIP: `outputs/transformation/pathdsp_evaluation_report.html` and `pathdsp_evaluation_evidence.zip`.
- Audit, missing response inventory and diagnostics: `outputs/transformation/scientific_audit.json`, `missing_response_inventory.csv`, `cross_source_validation.json`, `cross_source_heldout_predictions.csv`, and `cross_source_lineage_metrics.csv`.
- Local warm four-pair inference took approximately 0.16–0.18 seconds in the recorded audit. A separate eight-request, four-worker smoke test took approximately 2.89 seconds with consistent finite outputs. This is not a production load or scalability certification; report generation and SHAP take longer.

## Local run and deployment boundaries

Use the project environment: `.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1`. Restart an already-running app after updating Python modules, since old imports can remain cached. The browser acceptance instance uses port 8513.

The insecure-origin flag in the screenshot was confirmed in existing external Chrome processes. It is not needed by this project. Tests launch a clean headless Chrome instance on localhost without that flag. Existing user browser processes/security settings were not modified.

The Docker context now excludes raw datasets, archives, the virtual environment, PPTs, unrelated videos and secrets while retaining the core data, model packages, packaged annotations and supplied intro. Docker is not installed in this environment, so a container build has not been verified. No cloud deployment, GitHub push or public publishing was performed.

Remaining scientific limits are explicit: no clinical validation, patient predictions, verified serving uncertainty intervals, universally valid sensitivity cutoffs, guaranteed drug/assay identity, or independent validation of every cross-source combination. A name-matched PubChem conformer is not proof of the original assay compound's exact salt/stereoisomer or binding pose. Missing experimental responses require genuine new measurements or a properly mapped external assay dataset. These limits cannot be removed by presentation changes.

## Principal modified/new files

Application: `app.py`, `pathdsp/interface.py`, `intro.py`, `lab_visuals.py`, `structures.py`, `evaluation.py`, `evaluation_ui.py`, `workspace_report.py`, `inference.py`, `ic50.py`.

Assets/data: `ui/intro/`, `ui/ic50_gauge.html`, `ui/architecture.html`, `ui/molecule.html`, `app_data/structures/`, `app_data/drug_gene_evidence*`.

Validation/packaging: `scripts/audit_transformation.py`, `validate_cross_source.py`, `prepare_drug_gene_evidence.py`, `verify_transformation_exports.py`, `check_transformation_browser.py`, `tests/test_transformation.py`, updated regression expectations, `.streamlit/config.toml`, `.dockerignore`, `constraints-windows-tested.txt`.
