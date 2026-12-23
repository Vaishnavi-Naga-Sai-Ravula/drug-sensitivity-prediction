# Clarifications and architecture refresh — 11 November 2026

The serving model uses 1,031 inputs: 256 CHEM, 196 DG-Net, 187 EXP, 196 MUT-Net and 196 CNV-Net. The supplied input.txt also has 1,031 features. The paper-described 196 EXP columns would give 1,040, but nine expression pathways are absent from the available prepared files.

## MC dropout

At inference, dropout masks randomly disable a subset of units in each dropout layer, not exactly one neuron. Thirty passes produce a draw mean and sample SD. The optional diagnostic retains the deterministic serving output and does not replace its Z-score or gauge. Both empirical draw percentiles and mean ± 1.96 SD are displayed separately.

Mean ± 1.96 SD is a normal-approximation spread summary, not automatically a calibrated 95% prediction interval. The MC mean always lies inside that range by construction. Testing whether the model point lies inside its own range does not test error against an unknown experiment. Small spread can accompany a systematically wrong model. SD / sqrt(30) measures sampling error of the estimated draw mean under independent draws; it does not measure uncertainty about a true assay response. No High/Low clinical trust badge is justified by either calculation alone. The existing retrospective audit found only 52.7% measured-response containment in the empirical central draw range on 256 reused-holdout examples; this is not new independent calibration.

## Quartiles

Current classification compares the response Z-score against Q25/Q75 Z cutoffs obtained from the same drug's fitting-only log10(IC50) reference. For log concentration x, Z=(x-mean)/SD. Since SD is positive, transforming both observations and cutoffs preserves ordering and the same quartile classification. Standardization supplies a relative scale; it does not create clinical validity or fix model error. Negative-log concentration reverses ordering, so its displayed cut points are reversed consistently.

The reference is drug-specific and source-labeled, not a universal concentration cutoff. Thresholds never use held-out measurements to fit the reference. Missing observations remain unavailable. Four or more finite fitting values and non-tied quartiles are required. Exact cut-point ties are assigned to the middle group. Empirical ties can prevent exact 25/50/25 proportions. Raw IC50 quantile interpolation is not assumed identical to back-transforming log-space interpolated cut points.

## Architecture and visuals

BASE_PAPER_ARCHITECTURE and CURRENT_PROJECT_ARCHITECTURE are root-folder SVG/PNG/DOT documentation, with additional _DARK variants. They distinguish paper-described preprocessing/evaluation, the actual served system, offline experiments and unimplemented clinical features. The diagrams are not embedded as a new app page. Run scripts/update_architecture_diagrams.py to regenerate and add --check to detect watched-source drift. Conceptual labels need human review; this is not an automatic architecture-discovery service.

Interactive chart backgrounds, foreground text and default palettes now adapt explicitly to the active theme. Existing scientific chart data and 3D scenes are unchanged. Charts are retained for their analytical purpose rather than adding unrelated decoration or arbitrary pie slices. Reduced-motion support remains available.

## Remaining scope

Repeated tenfold CV × five repeats is planned, not completed; the two-fold/one-epoch smoke run is not the paper's evaluation. Full historical raw preprocessing and exhaustive LODO/LOCO reproduction remain incomplete. Raw patient uploads, authenticated live Sanger refresh and clinical validation cannot be marked implemented without missing source material, successful integration and appropriate patient evidence. The separate ensemble experiment is not a serving replacement. Visual improvements do not establish production capacity, scientific generalization or patient safety. See PRODUCTION_AND_CLINICAL_GATES.md for the remaining evidence gates.

Verification: eight focused quartile/dropout/checkpoint/scope tests passed and diagram regeneration/check succeeded. Further report test status is recorded in outputs/theme_report_checks_20261111.log; do not interpret any software test as clinical certification.

## Additional saved-error visualization

Evaluation now has an optional Explore saved prediction errors in 3D section. A button renders at most 1,500 reproducibly sampled saved GDSC holdout rows, with measured response, predicted response and absolute log error as coordinates; hover retains exact drug/cell IDs. Users can rotate/zoom manually. Both themes use readable scene backgrounds and grids. It is also retained in offline interactive reports. The original three evaluation charts and all numeric data are unchanged. Error height/color are derived diagnostics, not extra biological evidence. No automatic rotation is added, preserving reduced-motion preferences.

Verification update: nine focused scientific/plot/checkpoint/scope tests and six report-export tests passed. Architecture files were regenerated and the source snapshot check passed. Both light architecture PNGs were visually inspected. Self-contained light/dark plot previews are in outputs/visual_review_20261111/. The live app test status is in outputs/visual_explorer_ui_20261111.log. These are software checks, not clinical certification.
