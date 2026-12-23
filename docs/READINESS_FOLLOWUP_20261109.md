# Readiness follow-up — 9 November 2026

Decision: research prototype. Clinical validation and public production capacity remain unproven. This follow-up advances verification rather than reclassifying the tool as safe for treatment decisions.

## New finding: cross-source biological identity exposure

The supplied Model.csv links DepMap ACH identifiers to Sanger SIDM identifiers. The old joint candidate split assigned roles separately by dataset, so different identifiers could represent the same biological cell line in training and test.

The exact unique-link audit found:

- 6 of 96 CCLE test cells mapped to GDSC train/validation cells: 137 of 2,134 CCLE test response pairs.
- 3 GDSC test cells mapped to CCLE train/validation cells.
- 16 CCLE test-cell identities remained unresolved; absence of a name match is not proof of independence.

This limits claims of globally unseen biological cell lines. It does not mean the same source-specific response row was copied into training, and it does not automatically invalidate every source-specific assay prediction. The saved CCLE subsets are reported descriptively, not used to tune or certify the model. The mapping is supplied metadata, not independently authenticated identity evidence.

Reproduce with `python scripts/audit_cross_source_identity.py`. Outputs include hashes, row counts, mapped identifiers and subset error metrics under `outputs/readiness_identity/`. No patient identifiers are exported by this audit.

## Correction implemented for future training

`scripts/train_domain_adapted.py` now groups known exact-linked biological cells globally across sources before assigning train/validation/test roles. The architecture and active serving weights remain unchanged. The new default changes future experiment partitions; old seed-only reproductions must account for this methodology change.

`research/global_identity_plan_20261109/` records the proposed roles and mapping hash. Its verification checks that known exact links have no cross-source train/validation versus test exposure. It is a plan, not a newly trained model or a new independent external dataset. Unresolved aliases and donor relationships require further curation.

Reproduce a separate plan in a new directory:

```text
python scripts/train_domain_adapted.py --output research/new-global-plan --split-plan-only
```

The prediction evidence/API exposes the current joint model's identity limitation. Existing numerical predictions, observations, checkpoints and Z-scores are unchanged.

## Existing uncertainty and operational evidence

There are research conformal intervals for separate experimental candidates in `research/validation-20261030/`. They are not intervals for the serving checkpoint. They cannot be attached to it as if they had been independently calibrated.

The saved tuning-selected unseen-drug candidate (histogram gradient boosting) had R² −0.887 and 90%-nominal interval coverage approximately 72%, with median concentration error 7.74-fold. This is a separate research experiment, not a serving-FNN score. It provides evidence against claiming universal new-drug generalization or guaranteed 90% coverage under entity shift. The both-unseen tuning winner was the mean baseline, further limiting novelty/generalization claims. Reusing these tests for repeated tuning would weaken them further.

The saved runtime benchmark is a short warmed Linux run. It does not establish capacity for the current Windows app, current model bundle, actual host, sustained user traffic or uptime. A production claim still needs a specified workload, host, security/access design, latency/error objectives, soak/overload/recovery tests and operational ownership.

## Gates that remain open

1. Verify assay units, dose limits/censoring and source provenance; curate unresolved biological identities.
2. Freeze intended research use and a statistical protocol, acquire an untouched compatible study, and evaluate once. New splits of already used repository data are not a substitute.
3. Fit uncertainty/abstention on separate calibration data and verify coverage and failure behavior on independent tests, including drugs and cancer lineages.
4. Validate actual hosting, authentication, shared rate limits, security, monitoring, backups, recovery, accessibility and cost under a stated workload.
5. For patient decisions, undertake a clinician-led programme with appropriate governance, clinical studies, quality/risk management and applicable regulatory permissions. None of these can be supplied by changing prediction signs or passing unit tests.

[IMDRF final Good Machine Learning Practice principles](https://www.imdrf.org/documents/good-machine-learning-practice-medical-device-development-guiding-principles) specifically address representative data, independent testing, user information and lifecycle monitoring. This project has not demonstrated compliance or clinical approval.

## Verification results

Six focused identity/readiness/evidence tests passed. The new split plan has zero known mapped other-source development exposures; unresolved identities remain. Compilation passed. All 51 of 51 individual tests have recorded passes across diagnostic and isolated module runs, including report generation, UI, checkpoint consistency, API controls, recovery and input validation. The combined process exited without a final suite result, and the cause remains unresolved; it is not represented as a successful full-process stability test. Logs and aggregate coverage are under outputs/readiness_module_tests/ and outputs/readiness_test_coverage_20261109.json.
