# Reference and intro correction verification

The intro asset ui/intro/intro.mp4 is byte-identical to the supplied project-root corrected MP4. Its portable URL is content-versioned. Existing ended, skip, replay, audio and reduced-motion logic is preserved.

17-AAG has no row or alias match in the packaged GDSC response/feature catalogue. It is present in the supplied CCLE response matrix. The fallback uses only CCLE candidate training cells from artifacts/ccle_adapted/split_membership.csv, excluding validation/test cells. It never pools GDSC and CCLE measurements. Both the model output and response use the supplied negative-log10 concentration convention; raw source µM remains assumed. The Z-score itself is invariant to a constant unit shift when the same unit is used throughout the reference.

Reference SD uses ddof=0, at least two finite measurements and SD > 1e-12. Formula: Z = (-prediction - mean_log10) / SD_log10. Lower Z means lower concentration relative to that same-drug panel, not a clinical response classification.

## 17-AAG × ACH-000001
{
  "predicted_neglog10_ic50": 0.9355618953704834,
  "predicted_ic50_uM_assuming_source_unit": 0.11599469184875488,
  "observed_neglog10_ic50": 0.609185198537193,
  "model_split": "CCLE held-out test cell line; not used for candidate fitting",
  "ic50_zscore_reference_source": "CCLE candidate training-cell measurements; population SD (ddof=0)",
  "predicted_ic50_zscore": -0.23742246898661565,
  "observed_ic50_zscore": 0.27841627877070485,
  "ic50_zscore_reference_fit_pairs": 334,
  "ic50_zscore_reference_mean_log10": -0.7853421580615847,
  "ic50_zscore_reference_sd_log10": 0.6327107032037778
}

## 5-Fluorouracil × ACH-000007
{
  "predicted_neglog10_ic50": -1.2644360065460205,
  "predicted_ic50_uM_assuming_source_unit": 18.383831024169922,
  "observed_neglog10_ic50": null,
  "model_split": "cross-source feature pair; CCLE fit cell line; its other responses were used to fit the candidate",
  "ic50_zscore_reference_source": "GDSC fitting measurements; population SD (ddof=0)",
  "predicted_ic50_zscore": -0.881292947673911,
  "observed_ic50_zscore": null,
  "ic50_zscore_reference_fit_pairs": 230,
  "ic50_zscore_reference_mean_log10": 1.9471384795139666,
  "ic50_zscore_reference_sd_log10": 0.7746600886457499
}

## Erlotinib × ACH-000109
{
  "predicted_neglog10_ic50": 0.9249042868614197,
  "predicted_ic50_uM_assuming_source_unit": 0.11887641996145248,
  "observed_neglog10_ic50": 1.1239080421975816,
  "model_split": "CCLE fit cell line; its other responses were used to fit the candidate",
  "ic50_zscore_reference_source": "GDSC fitting measurements; population SD (ddof=0)",
  "predicted_ic50_zscore": -3.7726435728437657,
  "observed_ic50_zscore": -4.14509794285447,
  "ic50_zscore_reference_fit_pairs": 223,
  "ic50_zscore_reference_mean_log10": 1.0908332074232265,
  "ic50_zscore_reference_sd_log10": 0.534303719756174
}

Unmeasured pairs continue through the existing trained feature-based inference route; measurements are looked up independently. Unknown names alone are rejected. New entities require the same 1,031 aligned prepared chemistry/pathway/omics features and saved source-specific preprocessing, through the existing batch input route. Mixed-source and evaluation warnings are retained.

The duplicate concentration-axis chart is removed from the prediction UI, static report figures and interactive report charts. Numeric values and same-drug distributions remain. No trained weights were changed; no accuracy improvement is claimed.

Validation: 16 focused science/report tests passed; edge checks cover transformed zero, absent observations/references, invalid spread, unsupported identifiers, and intro asset identity. Browser verification passed: all five pages in both themes, natural 7.93-second intro completion, skip/replay, reduced motion, autoplay failure, actual versioned video-request failure, mobile layouts, 17-AAG and 5-Fluorouracil screenshot cases, and a separate Erlotinib extreme-score check. No page errors. Evidence: outputs/reference_fix_browser_verified.log, outputs/reference_fix_erlotinib_browser.log, outputs/reference_fix_intro_failure.log.