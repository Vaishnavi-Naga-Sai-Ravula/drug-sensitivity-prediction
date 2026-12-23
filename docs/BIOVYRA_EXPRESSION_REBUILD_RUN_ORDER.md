# CPU expression reconstruction before further GPU searches

Verified completed CV: mean-fold MAE0.286923,MSE0.150159,RMSE0.387443,R2 0.896298,PCC0.946887 for the primary inner-validation blend. Baseline RMSE0.398746. All exported hashes, pooled metrics and exact one-time outer-held-out coverage verified. Targets remain unmet. No serving model promoted.

## Concrete data finding

The187-expression feature block lacks9 PID pathways relative to the196 drug-pathway block/paper-described196 EXP features. In the available user-supplied2026.1 PID gene sets, each missing pathway contains10–14 genes. GSEApy ssGSEA defaults min_size15. A test reproduces exclusion of small gene sets at15 and inclusion at1. This supports a possible omission mechanism, not proof of the historical settings, the original gene-set version or the cause of the prediction-error gap.

Author references identify GDSC RNA-seq study E-MTAB-3983 and historical model_list_20200204.csv. The public mapping covers all319 target IDs. The accessible processed RNA-seq data covers317; SIDM00104 and SIDM00517 have no matched RNA-seq sample. Do not erase these cells or invent values. Original RMA download could not be reached from this environment. Current EBI processed RNA-seq is an alternative reconstruction source, not evidence that it duplicates the original paper input.

## New files and run order

notebooks/BIOVYRA_Expression_Rebuild.ipynb and notebooks/BIOVYRA_Expression_Rebuild_bundle.zip. Use a standard CPU Colab runtime, accelerator=None. No old results ZIP needed. No neural epochs, model fitting or GPU credits.

2 install;3 upload the one matching bundle (duplicate suffix accepted, Files-panel option supported);4 mount Drive/configure;6 download public processed TPM data (~380MB, cached in Drive);8 rebuild;9 inspect coverage/consistency;10 download the evidence ZIP. No manual epoch repetition is required. If download is interrupted, rerun the download cell; incomplete .part data is restarted. A complete cached source is reused.

The full Atlas static TPM file contains grouped five-number summaries. The script uses the median, applies log2(TPM+1), averages duplicate gene-symbol/cell entries and computes rank-based ssGSEA with min_size1, max_size2000, weight0.25 and no permutations. The gene sets are modern2026.1 definitions. These stated choices do not establish an exact historical reconstruction.

Outputs: gene-expression arrays,319-row pathway table (missing values retained), measured gene-set overlap and min-size sensitivity,317-cell consistency checks against existing187 columns, missing-cell IDs, source/code/data hashes and source notes. Source expression stays in Drive and is not duplicated in the export. No target labels enter feature construction. Nothing is installed into the application automatically.

## Next decision

Review gene/cell mapping and cross-feature consistency before any new GPU run. Modern definitions, missing samples and different enrichment settings may prevent direct replacement. Then define a measured data-augmentation experiment preserving all original response rows and fitting-only imputation where justified. Recovery alone cannot prove accuracy improved; do not claim targets achieved or filter difficult cases to reach them. New data/protocol work replaces further blind parameter searches.

## Verification

Three tests: missing/invalid entries are not fabricated, aggregation preserves measured cells only, and the small-gene-set filter mechanism is reproduced with real GSEApy. Notebook code compiles. An extracted bundle is tested end-to-end with synthetic inputs only; synthetic outputs are not study data or accuracy evidence. Real public mapping and expression headers/availability were checked. The full380MB reconstruction has not run locally.

Sources: author GDSC_DataParser repository; EBI E-MTAB-3983 study and public file listing; GSEApy ssGSEA API documentation. Exact source links are included in the bundle and notebook.
