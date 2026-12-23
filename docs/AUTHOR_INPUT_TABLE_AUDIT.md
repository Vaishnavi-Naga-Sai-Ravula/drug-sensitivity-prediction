# Role of input.txt in the project

GDSC and CCLE remain the underlying response datasets. The local input/input.txt is a supervised, prepared GDSC table, not neural-network weights and not an independent third dataset. The copy under PathDSP-main/PathDSP/input.txt is byte-identical.

The full-file audit found 37,732 unique measured drug–cell pairs, 144 drugs, 319 cell IDs, 1,031 input feature columns and a response column named resp. Its five groups are CHEM 256, TARGETnNEIGHBOR 196 (DG-Net), EXP 187, MUT 196 and CNV 196. The two identifier columns plus inputs and response give 1,034 table columns total.

Every pair is present in the feature-ready GDSC bundle, no eligible GDSC pairs are absent, and responses agree within float32 parsing tolerance. CHEM, MUT and CNV features match the bundle. DG-Net and EXP values differ; across all 144 drugs / 319 cells, each differing column is explained by an affine transformation with maximum residual below 4.0e-7. This is consistent with a preprocessing/rescaling difference, not additional biological features. The exact historical normalization provenance has not been established.

Consequences:

- Continue using the versioned compact GDSC/CCLE bundle and its saved preprocessing for serving. Do not insert differently scaled input.txt values into that checkpoint's existing input scaler.
- Retain input.txt as an author-ready GDSC reference for separate reproduction experiments. Use explicit column mapping and fitting-only transformations; do not mix or double-count the two representations as independent training data.
- CCLE remains a distinct source for transfer evaluation and the separately labeled joint candidate. This input.txt supplies no CCLE cohort.
- Prepared inputs are sufficient for new model training and repeated CV. Raw files are required to reconstruct feature generation from the beginning, not to fit the existing feature-based FNN.
- This file also has only 187 expression pathways, so it does not restore the nine expression columns described in the paper but absent from the supplied matrices. It does not prove that any particular CV experiment was performed.
- No serving weights, observations, predictions or displayed Z-score references were changed by the audit.

Reproduce with `python scripts/audit_author_input.py`. Full counts, per-group comparisons, tolerances, source hashes and affine diagnostics are in outputs/author_input_audit.json. The two identical 593 MB source tables are not required in the deployed application.
