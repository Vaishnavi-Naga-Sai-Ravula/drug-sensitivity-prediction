# Interpretation clarification — 11 November 2026

The main prediction, measured response, relative Z reference and serving weights are preserved.

## Monte Carlo dropout

Training dropout randomly masks a proportion of activations; a pass does not necessarily remove exactly one neuron. MC dropout keeps stochastic masking active for repeated inference. This application uses 30 draws on a private copy, with a private random generator, and reverses the saved response transform before summarizing them.

For draws p1 through p30, the sample mean is their sum / 30 and the sample SD uses denominator 29. The UI now shows both empirical 2.5th/97.5th draw percentiles and mean ± 1.96 × sample SD. The latter describes an approximate normal draw-spread range; it is not automatically a calibrated observation prediction interval or a confidence interval for the mean. An approximate mean standard error would divide SD by sqrt(30), answering a different question about Monte Carlo mean precision rather than experimental response uncertainty.

Checking whether a deterministic estimate lies inside a range constructed from the same model does not establish confidence or correctness. A narrow distribution can be confidently wrong. Independent measured outcomes, coverage and width evaluation, distribution-shift checks and separate calibration are needed. The saved retrospective audit had only 52.7% observed containment for empirical draw ranges on 256 reused-holdout examples; this must not be reported as 95% clinical coverage. The new normal-approximation range has not been independently calibrated either. No High/Low clinical trust badge is assigned.

## Q25 and Q75

The system calculates quartiles from same-drug fitting log10(IC50) measurements and transforms them into Z cutoffs using that same reference mean and positive SD. Actual classification uses Z when available. Since Z is a positive affine transformation of log concentration, the reference ordering and linear quantiles are equivalent. This is not a fixed Z=−1/+1 rule. Negative-log IC50 reverses order; concentration cutoffs are back-transformed log cutoffs, not independently interpolated raw-IC50 quartiles.

The reference is drug-specific and explicitly sourced, not one universal concentration threshold. Lower quartile denotes lower concentration relative to that panel; upper quartile denotes higher concentration; boundary values go to the middle. Ties or insufficient spread can invalidate categories. Quantiles describe a panel, not biologically validated sensitive/intermediate/resistant classes. Normalization changes units/reference, not the truth or accuracy of predictions. Neither approach guarantees precise results for every input.

## Features, validation and architecture

The current model has 1,031 inputs, including 187 expression pathways; the paper describes 1,040 including 196 expression pathways. Both local author input.txt copies also have 1,031 inputs. Full repeated five-times-tenfold CV, exhaustive leave-one-out refits and historical raw-feature regeneration remain incomplete, as the paper-coverage table discloses.

Root-folder BASE_PAPER_ARCHITECTURE and CURRENT_PROJECT_ARCHITECTURE are supplied as SVG, PNG and editable DOT. Regenerate with scripts/update_architecture_diagrams.py after changes; --check detects watched-source drift. The diagrams distinguish serving, offline experiments and unimplemented clinical features. They do not promise automatic conceptual maintenance or clinical readiness.

The existing application already includes 3D illustrative scenes, animated response gauges, interactive SHAP, bar/line plots, confusion matrix, correlation heatmap and theme-aware plotting. The added dropout histogram follows the selected dark/light theme. Decorative views must not replace scientific checks. Patient-specific raw ingestion and clinical use require compatible features, governance, independent validation and appropriate expertise; not all future scope can be safely implemented from currently supplied files.

Reference: [Gal and Ghahramani, MC dropout](https://proceedings.mlr.press/v48/gal16.html).
