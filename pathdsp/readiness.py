"""Explicit intended-use boundary, independent of service liveness/readiness."""

def research_applicability(route, cross_source=False, shifted=False):
    """Conservative evidence category, independent of the numerical response."""
    flags=[]
    if cross_source:flags.append('Mixed-source combination outside evaluated pair coverage')
    if shifted:flags.append('Feature-distribution warning')
    if cross_source:
        category='Exploratory mixed-source inference'
    elif str(route).upper()=='CCLE':
        category='CCLE adaptation research estimate'
    else:
        category='GDSC research estimate'
    return {'research_use_category':category,
            'distribution_warning':bool(shifted),
            'applicability_flags':'; '.join(flags) or 'No additional heuristic flag; individual accuracy is not established',
            'patient_treatment_supported':False}

def intended_use_status():
    return {
        'release_scope': 'research prototype',
        'clinical_use_validated': False,
        'production_capacity_proven': False,
        'supported_use': 'Explore drug response in supported cancer cell-line feature profiles.',
        'unsupported_use': ['patient treatment selection', 'dose selection', 'patient prognosis'],
        'blocking_evidence': [
            'No patient-outcome or prospective clinical validation supplied.',
            'GDSC historical holdout reused during model selection; fresh independent validation required.',
            'CCLE joint-model test is within-source, not independent GDSC-only transfer.',
            'Exact supplied cell identity links reveal cross-source development exposure in existing candidate test cells; unresolved identities remain.',
            'Prediction intervals and abstention thresholds are not independently validated.',
            'Source concentration units remain qualified as assumed.',
            'Sustained hosted load, security, recovery and monitoring require deployment validation.',
        ],
    }


def relative_direction_agreement(predicted_z, observed_z):
    """Compare directions without inventing biological cutoffs or changing values."""
    import math
    if predicted_z is None or observed_z is None:
        return 'Not assessable: a measured response and valid reference are required.'
    if not all(math.isfinite(float(x)) for x in (predicted_z, observed_z)):
        return 'Not assessable: nonfinite relative score.'
    if predicted_z * observed_z < 0:
        return ('Disagreement: model estimate and measurement lie on opposite sides of the '
                'same-drug reference mean. Neither sign establishes clinical sensitivity or resistance.')
    if predicted_z == 0 or observed_z == 0:
        return 'At least one value is at the reference mean; no clinical category is established.'
    return 'Same relative direction; this does not establish accurate magnitude or clinical response.'
