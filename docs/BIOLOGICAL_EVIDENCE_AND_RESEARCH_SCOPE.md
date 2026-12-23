# Cancer context, comparisons and evidence origin

This release remains a cell-line research prototype. Cancer annotations, drug–gene associations and CRISPR scores improve traceability and hypothesis exploration; they do not make the application clinically validated or production-certified. See the readiness and identity-audit documents for open gates.

## Where the requested features appear

- **Predict:** exact-matched lineage, cancer/disease type and subtype below the selectors; the prediction CSV retains these annotations and source status.
- **Predict → Compare research candidates · same cell line:** choose one to eight drugs from the combined catalogue. The table separately shows predicted/measured IC50, relative Z, response direction, disagreement, reference source, feature coverage and biological cross-check availability. CSV/session-report exports retain the full rows. Different drugs have different reference panels; relative Z is not a common efficacy ranking.
- **Predict and Explainability → 🧪 Evidence origin & biological cross-check:** distinguishes the model estimate, an exact-pair measured assay record if supplied, and supporting CRISPR/drug-associated-gene overlap. Every matching scored gene is retained in the table and CSV.
- **Evaluation/full report:** includes the selected cell's cancer context, glossary, biological evidence-origin table and CRISPR cross-check. The evidence ZIP includes the corresponding complete CSVs. Print/PDF of the generated HTML uses the same sections.
- **Every page → 📖 Model & glossary:** shared definitions, including IC50, units, response transformations, relative Z, SHAP, ssGSEA, NetPEA/RWR, metrics, CRISPR gene effect and gene-dependency probability. Small section-heading icons preserve existing navigation and scene behavior.

## Sources and matching

Cancer annotations come from the supplied DepMap Model.csv. 795 of 797 selectable identifiers have exact annotation matches. Missing/conflicting fields are not guessed. Cell metadata describes model origin, not a diagnosis inferred from a chosen drug or an approved drug indication.

Drug-associated genes come from the packaged DGIdb evidence table, including its named underlying databases, versions and interaction types. These associations can include transport, metabolism and other relationships; not every gene is a pharmacological target, and the association is not assumed to be inhibition or treatment effectiveness.

The new screening cross-check uses supplied CRISPRGeneEffect.csv and CRISPRGeneDependency.csv. It packages exact catalogue-relevant ACH models and exact unique gene-symbol/header matches. GDSC SIDM identifiers use unique exact Model.csv links. A cell without a mapped screening row, or a gene without a matched measurement, remains unavailable. No fuzzy aliases, substituted cell lines, averages or invented measurements are used.

The package includes 514 screened models and 1,357 genes, with 686,968 finite values in each of the two score matrices. Source hashes, original gene headers, compact-package hashes, matching rules and limitations are in app_data/biology/provenance.json. Raw files are processed offline; deployment uses only the compact package. Supplied source release identity has not been independently authenticated. No patient/donor fields are packaged. Rebuild with `python scripts/package_biological_crosscheck.py` and restart the app to clear in-memory evidence caches.

## What the evidence does and does not mean

1. **Model estimate:** biologically informed statistical inference from chemistry and pathway/omics features. It remains a prediction.
2. **Measured IC50:** an existing experimental response for the exact pair, if available. Its use in training/validation/test is still disclosed; being measured does not make a comparison independent.
3. **CRISPR cross-check:** processed screening evidence about the consequence of knocking out a gene in the matched cell model. Lower gene-effect scores generally indicate greater growth depletion under that screen. Gene-dependency probability is not the probability of drug success. No threshold or drug-sensitive/resistant classification is inferred from these scores.
4. **Mechanistic or clinical validation:** not established. Gene knockout differs from drug inhibition, exposure, off-target effects and toxicity. Neither SHAP nor an annotation overlap proves that a pathway causes response or that a patient will benefit.

The cross-check does not change trained weights, input features, IC50 predictions, measured responses, Z-scores or evaluation metrics. Evidence-loading failures return an explicit unavailable status and do not replace or fabricate numerical predictions.

## What would establish stronger biology

A stronger research programme needs authenticated assay provenance and identities, independent dose–response experiments with replicates and dose/time controls, and drug-specific target-engagement or perturbation/rescue experiments where justified. These require laboratory collaborators and measured results; software cannot manufacture them. Patient treatment use additionally needs representative clinical evidence, governance, quality/risk management and applicable regulatory review. The app does not currently provide patient treatment recommendations.

References: [DepMap model metadata](https://depmap.org/portal/data_page/) · [DepMap dependency-score interpretation](https://forum.depmap.org/t/dependency-threshold/498) · [DGIdb scope and limitations](https://beta.dgidb.org/).

## Verification and example deliverables

Seventeen biology/metadata/prediction/IC50 checks and eleven UI/evaluation/API checks passed (overlapping scientific scope; counts are not independent validation studies). EGFR gene-effect and dependency-probability values for ACH-000001 were checked directly against both large raw files and match the compact package. A real Erlotinib/17-AAG/Paclitaxel comparison for ACH-000001, complete HTML research report and evidence ZIP are in outputs/biology_examples/. Missing screening rows and unknown identifiers remain unavailable. No clinical validation or new prediction-accuracy claim is made.
