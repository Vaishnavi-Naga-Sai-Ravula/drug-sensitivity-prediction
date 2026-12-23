# Prediction, theme and 3D checks

Predict runs the saved model for a supported pair before looking up a response. Model estimate and Measured response each show the transformed target, converted IC50, and relative Z-score. The inverse is (10^{-p}) for the supplied negative log target. The concentration display and download label μM as assumed because the processed release lacks original assay-unit metadata.

| Pair | Model −log₁₀(IC50) | Model IC50 | Measured −log₁₀(IC50) | Measured IC50 | Relative Z |
|---|---:|---:|---:|---:|---|
| 17-AAG × ACH-000001 | 0.936 | 0.116 μM | 0.609 | 0.2459 μM | Unavailable for both |
| 5-Fluorouracil × ACH-000007 | −1.264 | 18.38 μM | Unmeasured | Unmeasured | Model −0.881 |

17-AAG is present in the CCLE candidate's internal target-scaling metadata. The released GDSC fitting membership contains neither 17-AAG nor tanespimycin. The public Z-score convention uses same-drug GDSC fitting measurements, so the CCLE scaling statistics are kept separate. The second pair is a mixed-source estimate and has no matching observed response in the bundled matrices.

The gauge uses the local IC50_Guage.png composition. It centers valid Z-scores on zero, places positive Z to the red left and negative Z to the green right, and expands symmetrically for extreme scores. The gauge switches to a neutral log-concentration scale when the reference is unavailable. Errors require a measured response in a comparable source context.

Theme choices are Default (Dark), Dark, and Light. The app saves the preference separately from the selector widget, so replaying the intro does not discard the preference. A fresh session resolves to dark. The existing intro video retains the original file hash.

The Overview scene includes a tilted DNA helix, the verified Afatinib conformer, conceptual layered cells, a feature atlas organized by the five model input groups, and a sourced drug–gene network. Scenes retain pause, reset, offscreen animation suspension and a rendering fallback.

Verification used the 47-test regression suite and Chromium at desktop and 390-pixel viewport widths. Browser checks covered the two screenshot cases, zero/positive/negative Z math in regression tests, gauge sizing, theme persistence, intro flow and navigation across all pages. This work does not establish an accuracy improvement or clinical applicability.
