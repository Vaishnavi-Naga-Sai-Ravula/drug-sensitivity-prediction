# PathDSP transformation audit — 6 November 2026

Status: initial audit preserved below. Implementation and local acceptance checks are complete; see `TRANSFORMATION_DELIVERY.md` for the final evidence and remaining scientific/deployment limits.

## Architecture and evidence

- Streamlit `app.py` routes Overview, Predict, Evaluation, Explainability and Methods. `pathdsp/interface.py` supplies shared styling and catalogue search; `ui/molecule.html` supplies illustrative canvas scenes.
- FastAPI `api.py` exposes bounded pair requests; `pathdsp/inference.py` caches model resources and limits concurrent inference. Deployment still requires TLS and access controls.
- The served data source is `app_data/pathdsp_core.zip`, not the loose raw downloads. GDSC and CCLE processed features are separate. The 14Cols workbook is excluded.
- GDSC uses `artifacts/model.pt`; CCLE and mixed-source combinations use `artifacts/ccle_adapted`. Both preserve the PathDSP FNN architecture. The latter uses source-specific preprocessing and per-source/per-drug target references.
- Processed filenames define negative log10 IC50. Original concentration units and assay protocols remain unverified in `research/provenance_audit.json`; numerical consistency does not independently establish units. Never relabel this target as molar pIC50.
- Display z-scores standardize positive log10 IC50 using released GDSC fitting pairs only. A positive score means higher concentration relative to that reference. Zero is the reference mean. This is not a validated clinical classification.
- Matching 1,031 feature column names enables computation but does not demonstrate cross-assay equivalence. Mixed-source combinations lack matching held-out evaluation. Their outputs are exploratory extrapolations; candidate cell-line split membership alone cannot validate them.
- The CCLE candidate trained with other CCLE cell lines. Its held-out CCLE results must not be described as independent GDSC-only external validation. Historical audit JSON files refer to older checkpoints and must retain their historical scope.
- Missing responses must stay missing. Normalized name matching currently cannot establish aliases or biological identity across source identifier systems. No measured errors can be calculated without a response.
- SHAP group attribution is exact over five groups, feature attribution approximate. Neither proves biological causality. Upstream ssGSEA/NetPEA features are precomputed, not regenerated during requests.

## Confirmed presentation issues

- Export includes redundant Overview and Methods prose and a standalone metrics/audit section requested for removal.
- Ranking includes a patient health column despite having no patient records.
- Dark theme screenshot shows pale selection surfaces and low-contrast Show controls. CSS selectors require browser-level verification.
- Current scenes are illustrative, not verified molecular coordinates or biological interaction networks. They must remain labeled as such.
- Supplied Veo file exists (4,322,956 bytes); it has not yet been integrated or playback-verified.
- The screenshot's insecure-origin flag is a browser launch flag. No occurrence was found in the inspected project scripts/configuration; its external launcher still needs investigation.

## Priority and remaining acceptance work

1. Reproduce Afatinib/ACH-000681 and inventory missing-observation categories, aliases and source/reference provenance; add numerical scientific regression coverage.
2. Simplify ranking/report presentation while retaining evidence in downloadable tables and technical documentation.
3. Integrate the supplied intro with end/skip/replay events, autoplay failure fallback and reduced-motion behavior; verify in a real browser.
4. Add real-value gauge and distinct illustrative scene/architecture views; preserve accurate chart scales and attribution semantics.
5. Check all five pages in both themes, keyboard/mobile/motion behavior, downloads, API limits and regressions; measure latency/memory before making performance claims.

No production-readiness or clinical-readiness claim is supported by this initial audit. The complete transformation acceptance checklist remains open.
