# Hosted research preparation — 14 November 2026

Scope: improve the existing research software without changing serving predictions, measured responses, reference Z-scores, model routes or the existing 3D scenes. This is preparation, not a certified public or clinical release.

## Changes

- An opt-in API profile, PATHDSP_DEPLOYMENT_MODE=hosted-research, requires PATHDSP_API_KEY with at least 32 characters at startup. If the key becomes absent/short at runtime, requests fail closed with 503. Missing/incorrect bearer credentials are rejected. Local research defaults remain compatible.
- Health readiness explicitly reports clinical_use_validated=false and identifies itself as inference health only.
- The Streamlit Docker image runs under a non-root user and has a local health probe. The image build/runtime has not been verified here; do not mark the container gate passed.
- Both theme palettes retain existing 3D scenes and analytical plots. Keyboard focus outlines and touch-target heights were added without changing chart data or predictions.
- Architecture documentation is regenerated after this change.

## Use the hosted API profile correctly

Provision a unique randomly generated secret through the host's secret manager/environment; do not commit or paste a real key into source or frontend code. The shared key is a basic service boundary, not per-user authorization. This API profile does not authenticate Streamlit. Protect both services with appropriately configured TLS/authenticated ingress before exposure. Request limits remain per-process; replicas need shared ingress limits. Do not trust client-supplied forwarding headers without a trusted proxy design.

Do not set the profile as proof that a deployment is safe. Define the intended users, host, expected concurrency/batches, latency/availability/error objectives and incident owner, then test sustained mixed workloads, overload, recovery, authorization, dependency vulnerabilities and backup/rollback on that actual deployment. No public publishing was performed.

## Scientific gates remain open

Preserve the original GDSC-only external CCLE test separately from the joint-trained CCLE candidate and exploratory mixed-source inference. Historical holdout reuse, cross-source biological identity overlap, unresolved assay provenance, uncalibrated serving uncertainty, incomplete full-paper reproduction and missing patient-outcome validation remain. New animations, authentication or passing software tests do not close these gaps.

Research users may explore hypotheses within these limits. Patient diagnosis, treatment/dose selection or clinical response claims require clinician-led intended-use definition, appropriate governance, representative independent clinical studies, quality/risk management and applicable regulatory review. No universal zero-error or patient-safety guarantee is made.

## Verification

Seven focused API/operations/readiness/checkpoint tests passed (outputs/research_hardening_20261114.log). Architecture regeneration and its source snapshot check passed. Docker was not found in this environment, so image build and container runtime were not tested; hosted load/security/recovery and clinical gates remain open.
