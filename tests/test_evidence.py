import unittest
from pathdsp.evidence import prediction_evidence

class EvidenceTests(unittest.TestCase):
    def test_candidate_shift_flag_survives_source_routing(self):
        result=prediction_evidence('CCLE','x','y',True,drug_feature_source='GDSC',cell_feature_source='CCLE')
        self.assertTrue(result['distribution_warning'])
        self.assertFalse(result['patient_treatment_supported'])
        self.assertIn('mixed-source',result['research_use_category'])
        self.assertIn('distribution warning',result['applicability'])
    def test_scope_and_unavailable_uncertainty_cannot_be_mistaken_for_clinical_validation(self):
        evidence=prediction_evidence('CCLE','x','y')
        self.assertIn('source-calibrated',evidence['applicability'])
        self.assertIn('held-out-cell-line',evidence['validation_scope'])
        self.assertIn('Unavailable',evidence['prediction_interval_status'])
        self.assertIn('not validated',evidence['clinical_use_status'])
        self.assertEqual(len(evidence['model_sha256']),64)
        self.assertIn('requires assay verification',evidence['target_definition'])

    def test_comparison_keeps_observations_and_assumed_units_separate(self):
        import pandas as pd
        from pathdsp.comparison_ui import comparison_chart
        frame=pd.DataFrame({'drug':['a','b'],'predicted_ic50_uM_assuming_source_unit':[10.,20.],
                            'observed_neglog10_ic50':[-2.,None]})
        chart=comparison_chart(frame)
        self.assertEqual(list(chart.data[0].y),[10.,20.])
        self.assertEqual(list(chart.data[1].y),[100.])
        self.assertEqual(list(chart.data[1].x),['a'])
