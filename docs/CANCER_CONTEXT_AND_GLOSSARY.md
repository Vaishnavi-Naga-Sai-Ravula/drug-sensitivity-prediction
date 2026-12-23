# Cancer context, comparison and glossary update

Cancer type is annotation from the supplied DepMap Model.csv, not a model prediction, drug indication or patient diagnosis. Matching uses exact ModelID (ACH) or SangerModelID (SIDM); conflicts and missing values are not guessed. The compact deployable app_data/cell_annotations.csv contains only cell-model annotations, with source/package hashes in its provenance JSON. Patient/donor columns are excluded. There is no new live database dependency.

## Where to find the additions

- Predict: cell-line context below the selectors; prediction CSV contains the annotation and provenance fields. Feature uploads with a cell column receive the same exact-match annotations.
- Evaluation: context below the pair selectors and a context table in the full report and evidence exports.
- Explainability: context beside the chosen cell-line explanation.
- Predict → Compare research candidates · same cell line: select up to eight drugs from the combined GDSC/CCLE catalogue, then run the matched-cell comparison. Predicted/measured IC50, relative Z, relative response direction, disagreement and reference source are separate. Mixed-source rows are explicitly exploratory. Reference ratios are withheld for mixed-source or different-model-route combinations.
- Every page: the Model & glossary expander includes 28 definitions and a glossary CSV download.
- Evaluation full downloadable report: dedicated Cell-line cancer context and Model & glossary sections. Comparison results generated in the session are retained in the session tables, with full CSV downloads. Print/PDF uses the same HTML report content.
- Small icons appear in the Overview, Predict, Evaluation, Explainability and Methods headings, plus context, comparison and glossary headings. Navigation values and working scene/player behavior are unchanged.

## Coverage and examples

795 of 797 selectable cell IDs have exact supplied metadata matches. SIDM00054 and SIDM00427 have no exact match and show unavailable. Exact matching does not mean every subtype field is populated. Unavailable subtypes are preserved; receptor status and finer clinical classifications are not inferred.

Examples from the supplied metadata:

| Cell ID | Model name | Disease/subtype |
|---|---|---|
| ACH-000001 | NIH:OVCAR-3 | High-Grade Serous Ovarian Cancer |
| ACH-000019 | MCF-7 | Invasive Breast Carcinoma |
| ACH-000097 | ZR-75-1 | Breast Invasive Ductal Carcinoma |
| ACH-000042 | Panc 02.03 | Pancreatic Adenocarcinoma |
| ACH-000108 | KP-3 | Adenosquamous Carcinoma of the Pancreas |

Relative Z < 0 denotes lower IC50 than the same-drug reference mean (relative sensitivity direction); Z > 0 denotes higher IC50 (relative resistance direction); zero is the mean. These are descriptive panel-relative labels, not validated clinical categories. Different drugs have different reference panels, so their Z-scores do not form a common clinical efficacy ranking. Opposite predicted/measured signs remain flagged rather than altered.

The annotation is descriptive metadata only. Models, features, observations and response calculations remain unchanged. These usability additions do not establish clinical safety, independent generalization or hosted production capacity. See the readiness and identity-audit documents for the unresolved evidence gates.

## Verification and example exports

Prediction-scale and metadata checks: 13 tests passed. Interface/navigation: six tests passed. Metadata plus report/export checks: ten tests passed. The combined-catalogue comparison regression passed, including withholding mixed-source reference ratios. These runs overlap; their counts are not distinct-test totals. Python compilation passed. Cancer annotations are explicitly included in the Docker build context.

A real example report is saved at outputs/cancer_context/example_research_report.html, with three-drug comparison and glossary CSVs alongside it. The example is for ACH-000001 with 17-AAG, Erlotinib and Paclitaxel. It is a cell-line research report, not a treatment recommendation.
