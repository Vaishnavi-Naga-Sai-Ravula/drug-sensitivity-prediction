# Research release decisions — 14 November 2026

The selected first-release scope is a research-only cell-line exploration application. Researchers, students and clinicians can inspect research hypotheses; no patient-treatment or dose-selection use is supported. This is not a clinical release or a declaration of public production readiness.

## Scientific presentation

Lead evaluation with the original GDSC checkpoint: GDSC pair holdout and GDSC-only external CCLE transfer, preserving the historical holdout-reuse caveat and weak transfer result. Present the joint CCLE model separately as adaptation research, with its within-source evaluation and biological-identity exposure limitations. Keep mixed-source inference available as exploratory; catalogue membership alone does not establish accuracy.

Existing predictions, observed responses, IC50 conversion, relative Z/quartile rules and trained checkpoints remain unchanged. No ensemble is promoted and no CCLE fitting data are relabeled as independent external testing.

## Applicability and portability corrections

- Prediction UI, API results and prediction CSV/session exports now retain a consistent research-use category, feature-distribution warning and explicit patient-treatment unsupported flag.
- Mixed-source coverage and distribution shift remain separate warnings. A CCLE routing label no longer obscures a feature-distribution warning in evidence.
- Evidence display values are serialized as text so mixed booleans and descriptions display reliably; machine-readable result flags retain their types.
- The benchmark now reads separate GDSC/CCLE API model versions. It can use an already configured API key from the environment without printing it.

## Current local performance evidence

The loopback-only API benchmark used the current Windows/Python 3.13.7 process, two numerical threads, warmed repeated synthetic requests and the actual serving versions. The helper stopped its test server afterward. It did not publish the application or change authentication settings.

| Workload | Requests | p95 |
|---|---:|---:|
| Single pair | 30 | 225.8 ms |
| Batch of 256 repeated pairs | 5 | 1,333.2 ms |
| Eight clients, single-pair requests | 64 | 2,526.6 ms |

All 64 concurrent requests succeeded, approximately 4.05 requests/second over that short phase. Invalid IDs returned 422. These include HTTP/application serialization and evidence work, not just neural-network compute. They are not comparable as identical workloads to the historical Linux microbenchmark. Neither this run nor its success establishes sustained hosted capacity, WAN latency, uptime, failure recovery or a clinical response-time requirement. Hardware/workload/traffic expectations must be defined before a production SLO can be passed.

Raw measurements and exact model versions: outputs/local_runtime_benchmark_20261114.json. Historical benchmark evidence was not overwritten.

## Verification and remaining gates

Twelve applicability, evidence, transformation and checkpoint tests passed in outputs/research_release_checks_20261114.log. A separate app test confirmed the prediction label and theme switching. Final evidence/API/operations/checkpoint checks are in outputs/research_release_final_checks_20261114.log. Architecture snapshots were regenerated and checked after edits.

Open scientific gates remain: authenticated assay units/censoring/identity mapping, untouched external study, appropriate calibration and subgroup evaluation. Open operational gates remain: defined host and workload, authenticated ingress/TLS/shared rate limiting, security review, sustained/overload/recovery tests, monitoring, retention and incident ownership, and user/accessibility evaluation. Patient use additionally requires a clinician-led evidence and governance programme with applicable regulatory review. These are not solved by additional visual polish or by normalizing IC50.

Reference framework: https://www.imdrf.org/documents/good-machine-learning-practice-medical-device-development-guiding-principles . No compliance or approval is claimed.
