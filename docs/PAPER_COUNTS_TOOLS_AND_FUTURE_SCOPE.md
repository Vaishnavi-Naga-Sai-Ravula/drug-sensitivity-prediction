# Actual implementation, base-paper coverage and future scope

Verified from the supplied PDF, processed-data bundle, serving metadata and recorded split memberships on 10 November 2026. Reproduce the counts with `python scripts/audit_project_inventory.py`; machine-readable evidence is in outputs/project_inventory.json.

## Data actually used

| Source | Response table | Feature-ready catalogue | Usable measured pairs |
|---|---|---|---:|
| GDSC | 153 drugs × 319 cell IDs | 144 drugs × 319 cell IDs | 37,732 |
| CCLE | 24 drugs × 478 cell IDs | 23 drugs × 478 cell IDs | 10,602 |

There are 40,365 finite GDSC responses and 11,067 finite CCLE responses before the complete-feature join. The feature-ready catalogue has 161 distinct drug names and 797 source cell IDs in total; different source IDs can refer to the same biological cell, so 797 is not a verified independent-biological-cell count. Nine GDSC drugs and CCLE L-685458 lack complete required features. The paper itself describes excluding nine GDSC drugs without usable target/network information; the headline 153 does not mean all 153 had complete DG-Net inputs.

## Pathways versus feature columns

There are 196 unique pathway labels across the supplied pathway modalities. DG-Net, MUT-Net and CNV-Net each have 196 columns; EXP has 187. These are repeated representations of the same pathway catalogue, not 775 distinct pathways. CHEM contributes 256 fingerprint bits. Total model inputs: 256 + 196 + 187 + 196 + 196 = 1,031.

The paper describes 196 expression pathways as well (1,040 total inputs). Nine expression pathway columns are absent from both supplied EXP matrices; their exact names are recorded in project_inventory.json. They were not filled with invented scores, and existing model dimensions were not changed.

## Models and validation

Only PathDSP-family FNNs serve predictions: the released GDSC checkpoint and a separately source-calibrated joint GDSC+CCLE checkpoint routed for CCLE. Both use hidden widths 1000/800/500/100, ELU and 0.1 dropout. DeepDSC is not a serving model. Separately labeled research experiments include mean, Ridge, ExtraTrees, histogram gradient boosting and ensembles; these are not silently substituted into serving.

The serving GDSC checkpoint uses one pair split: 27,166 fitting, 3,019 validation and 7,547 test rows, approximately 72/8/20%. The original historical holdout was reused during model selection, so it is not untouched final certification. The joint candidate partitions cells separately within source: CCLE has 334 training, 48 validation and 96 test cells, with 7,407/1,061/2,134 response pairs. It also trains on GDSC responses. The existing candidate has known cross-source biological identity overlap, now disclosed; future joint training uses globally linked identities.

The PDF specifies tenfold cross-validation repeated five times, plus exhaustive leave-one-drug-out and leave-one-cell-line-out refits. That is not the current serving evaluation. Existing grouped research holdouts are different experiments.

`scripts/validate_repeated_fnn.py` now provides isolated repeated-CV research validation with fit-only preprocessing and inner early stopping. Its default plan is 10 folds × 5 repeats. `research/repeated_cv_plan_20261110/` records all 50 planned fits and explicitly zero completed fits. It uses the modified Xavier/AdamW/MSE recipe and available 1,031 inputs, so even a completed run would be a qualified reproduction, not exact author-code Kaiming/Adam/RMSE replication. It never promotes a model into artifacts/.

Example (new directory required):

```text
python scripts/validate_repeated_fnn.py --output research/new-repeated-cv --folds 10 --repeats 5 --epochs 60
```

## Tools and their actual roles

| Role | Tools |
|---|---|
| Application UI and Python application logic | Streamlit |
| Neural-network training/inference | PyTorch |
| Arrays, tables and scientific calculations | NumPy, pandas, SciPy |
| Splitting, imputation, preprocessing and research baselines | scikit-learn |
| Statistical/model explanations | SHAP; exact custom five-group Shapley enumeration |
| Plots and interactive scenes | Matplotlib, Seaborn, Plotly; local HTML/CSS/JavaScript |
| Optional HTTP inference service | FastAPI, Uvicorn |
| Original upstream chemistry | PubChem/PubChemPy and RDKit are described in the author pipeline; the app loads prepared fingerprints and does not regenerate them at inference |
| Original upstream pathways | GSEApy/ssGSEA and NetPEA/RWR describe prepared feature generation; only a reusable RWR helper is implemented locally, not the complete historical raw-data/permutation workflow |
| Optional public compound view | Direct PubChem PUG REST through Python's standard HTTP client; no PubChemPy requirement for this lookup |
| Supporting biological data | Packaged DepMap model annotations and CRISPR scores, DGIdb association records with provenance |

Media/transcription packages installed to review the friend's presentation are analysis-only tools, not prediction dependencies. XGBoost and CatBoost are not active serving dependencies. No extra published comparison model was installed merely to match the paper's benchmark table.

## Public data and keys

The existing PubChem public endpoint was verified for CID 10184653 (Afatinib), returning molecular formula C24H25ClFN5O3 and its InChIKey. The request required no API key and did not alter any training/input data. PubChem does not offer API keys to bypass its request limits. Official documentation: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest .

Sanger's documented API is https://api.cellmodelpassports.sanger.ac.uk (https://depmap.sanger.ac.uk/documentation/api/). Two exact-model requests from this environment ended with the remote connection closing before a response. No successful live Sanger metadata integration is claimed. Current cancer names come from the supplied, packaged DepMap Model.csv, with exact ID mapping and provenance. A token was not invented, borrowed or placed in frontend code. If a future restricted provider requires credentials, provision them through environment/secret management and follow its licence/access rules.

Additional API access can improve metadata coverage and provenance; it does not establish improved predictive accuracy. External datasets must be endpoint/assay/unit compatible, identity checked, versioned and independently evaluated before use for training or validation. New metadata must not silently change model features or Z references.

## Future scope added to the application and reports

1. **Raw genomic integration:** versioned expression/mutation/CNV ingestion and compatible gene/pathway preprocessing, first for controlled research samples. Current uploads still require prepared model features. Real-time patient-specific clinical predictions require suitable governance, representative validation and applicable review; they are not an enabled feature.
2. **Tissue metadata mapping:** Sanger exact-ID refresh with source versions, conflict review and cached fallback. Full cancer/disease names and subtypes are already added directly to ranking exports from local annotations. Live API verification remains open.
3. **Advanced ensembles:** evaluate XGBoost plus FNN using out-of-fold stacking/blending, training-only model selection and untouched evaluation. No accuracy gain or serving replacement is claimed before evidence exists.

The shared paper-coverage table is displayed in Methods & deploy and downloadable reports. Full historical raw-feature regeneration, 50 repeated-CV fits, exhaustive LODO/LOCO, the exact paper-era matched CCLE subset and all retrained feature-combination experiments are not marked complete. Exact replication needs the historical inputs, gene sets/network versions, mappings and supplementary settings. New MSigDB/STRING releases are valuable research variants but cannot be mislabeled the original paper's dataset.

## Verification completed

Ten scope, metadata and report/evaluation tests passed. A separate application check verified that all three future directions and the paper-coverage table render without an exception. The repeated-CV runner completed a two-fold, one-epoch smoke experiment under .local_training/repeated_cv_smoke_20261110; this is only a code-path check, not converged validation or the paper protocol. The 10-fold × 5-repeat plan still records zero completed fits. Both serving weight files match their pre-existing audit hashes. Compilation passed. No current model, measured response or displayed Z-reference was replaced.
