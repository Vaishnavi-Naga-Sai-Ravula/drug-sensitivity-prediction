# Readiness assessment — 8 November 2026

Current decision: research prototype only. Neither general production capacity nor clinical safety is proven. Do not use outputs to choose a patient's treatment, dose or prognosis. Doctors may inspect it as research, not as validated clinical decision support. Passing software tests does not prove clinical benefit.

## Findings from this project

- Model metadata explicitly records reuse of a historical GDSC holdout during model selection. That set cannot supply independent final certification.
- Original GDSC-only external CCLE performance is poor. The newer CCLE candidate uses CCLE training responses; its held-out-cell result is useful but is not independent cross-study validation.
- Supported inputs describe cell lines, not patients. No verified patient outcomes, clinical workflow study, prospective validation or clinical approval evidence was supplied.
- Raw concentration units remain qualified as assumed. Assay protocol covariates are incomplete. CCLE assay caps/censoring require explicit treatment before biological response claims.
- Relative Z=0 is a reference mean, not a validated clinical decision threshold. Matching signs does not establish accuracy; opposite signs must be disclosed. SHAP is explanatory association, not proof of mechanism.
- API authentication/rate limits and artifact integrity controls exist. API authentication is optional by default, rate limiting is per process, and a short local benchmark does not prove public-host throughput, uptime, privacy or security.
- Calibrated prediction intervals and a validated out-of-distribution abstention policy are absent.

`outputs/readiness_audit.json` recomputes error tails from the saved evaluation rows, retains file hashes, and records explicit clinical/production status. These are descriptive results, not acceptance thresholds or independent patient evidence.

## Required gates and evidence

| Gate | Work and evidence needed | Responsible expertise |
|---|---|---|
| Intended use | Define users, input specimen, cancers/drugs, decision, exclusions and jurisdiction. Keep current release research-only. | Research lead, oncology and regulatory specialists |
| Assay provenance | Verify source units, log transformations, drug/cell identity mappings, dose ceilings, censored measurements, preprocessing and dataset rights. Preserve traceable versions. | Bioinformatics and assay scientists |
| Independent generalization | Freeze model and protocol before obtaining untouched data. Audit cross-source biological cell identity overlap; splitting separately by source alone does not prove independence. Test unseen cells, drugs and both, plus drug/lineage error tails, clustered confidence intervals and simple baselines. | Independent statistician and ML team |
| Uncertainty and abstention | Use separate calibration data; test interval coverage/width and abstention on untouched groups and shifted assays. Set acceptance criteria before testing. Do not calibrate on the final test. | Statistical ML and assay experts |
| Research hosting | Deploy privately first; require authentication at ingress, TLS, shared rate limits, resource bounds, dependency/security review, logging without sensitive payloads, monitoring, tested backups/rollback and incident response. | Security/operations team |
| Scalability | Define expected concurrent users, traffic, hardware and latency/availability objectives; run reproducible sustained mixed-workload, overload and recovery tests against the actual host. Record p95/p99, errors, memory and queue behavior. | Operations and product owner |
| Usability/accessibility | Test clinicians/researchers and assistive technology, keyboard use, themes and mobile; verify users understand measured versus estimated, missingness, reference source and uncertainty. | Human-factors/accessibility specialists |
| Clinical validation | Obtain appropriate institutional/ethics/privacy approvals and representative patient evidence with prespecified meaningful endpoints. Validate integration into the actual workflow, failure modes and benefit/risk. A prospective non-interventional study may precede any interventional use. | Oncology investigators, ethics board, statistician |
| Clinical release | Establish applicable medical-device requirements, quality/risk management, independent review, required regulatory permissions and post-deployment surveillance for the defined jurisdiction/use. | Qualified regulatory, quality and clinical teams |

No software patch can replace missing clinical studies or guarantee zero errors. Feasibility for research is demonstrated by the working pipeline; clinical feasibility, effectiveness, safety and public-scale economics remain open questions.

## Changes made in this assessment

- App-wide research-use boundary and explicit disagreement warning; raw predictions, observations and Z-scores remain unchanged.
- API `/v1/intended-use` distinguishes clinical status from `/health/ready`, which checks operational inference only.
- Automated readiness evidence script, output hashes and tests for both disagreement directions, missing/nonfinite values and zero.

## Authoritative evaluation framework

- [IMDRF clinical evaluation](https://www.imdrf.org/documents/software-medical-device-samd-clinical-evaluation): clinical association, analytical validation and clinical validation are distinct evidence requirements.
- [Good machine learning practice principles](https://www.gov.uk/government/publications/good-machine-learning-practice-for-medical-device-development-guiding-principles/good-machine-learning-practice-for-medical-device-development-guiding-principles): representative data, independent testing, relevant evaluation and monitoring.

These frameworks inform the plan; this assessment is not a determination of regulatory classification or approval.

## Verification completed in this assessment

The saved-data audit completed successfully. Fourteen focused readiness, IC50, inference, API and operations tests passed with no skips (outputs/readiness_tests_verified.log). Python compilation passed for the edited app/API and audit modules. These checks validate the specified software behavior; they are not clinical or production certification. No trained artifacts were modified.
