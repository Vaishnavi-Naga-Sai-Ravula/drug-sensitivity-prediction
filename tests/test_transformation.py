import math
import unittest
from unittest.mock import patch
import numpy as np
from pathdsp.ic50 import concentration_from_target,ic50_zscore
from pathdsp.inference import dataset_resource,predict_pairs,prepare_pair_context
from pathdsp.interface import resolve_catalogue_pair


class TransformationScienceTests(unittest.TestCase):
    def test_prediction_remains_available_with_missing_reference_or_measurement(self):
        measured, unmeasured = predict_pairs('CCLE',[
            ('17-AAG','ACH-000001'), ('5-Fluorouracil','ACH-000007'),
        ])['results']
        self.assertAlmostEqual(measured['predicted_neglog10_ic50'],0.936,places=3)
        self.assertAlmostEqual(concentration_from_target(measured['observed_neglog10_ic50']),0.2459,places=4)
        self.assertIsNotNone(measured['predicted_ic50_zscore'])
        self.assertIsNotNone(measured['observed_ic50_zscore'])
        self.assertAlmostEqual(unmeasured['predicted_ic50_uM_assuming_source_unit'],18.384,places=3)
        self.assertAlmostEqual(unmeasured['predicted_ic50_zscore'],-0.881,places=3)
        self.assertIsNone(unmeasured['observed_neglog10_ic50'])
        self.assertIsNone(unmeasured['absolute_log_error'])

    def test_gene_annotations_are_packaged_records_with_provenance(self):
        import json,hashlib
        from pathlib import Path
        from pathdsp.lab_visuals import drug_gene_evidence
        root=Path(__file__).resolve().parents[1]
        provenance=json.loads((root/'app_data/drug_gene_evidence_provenance.json').read_text())
        self.assertEqual(hashlib.sha256((root/'app_data/drug_gene_evidence.csv').read_bytes()).hexdigest(),provenance['packaged_sha256'])
        table=drug_gene_evidence()
        self.assertEqual(len(table),provenance['records'])
        self.assertIn('EGFR',table.loc[table.catalogue_drug.eq('Afatinib'),'gene_name'].tolist())

    def test_bundled_public_structure_has_real_three_dimensional_coordinates(self):
        from pathdsp.structures import fetch_structure
        record=fetch_structure('Afatinib')
        self.assertEqual(record['id']['id']['cid'],10184653)
        self.assertEqual(len(record['atoms']['aid']),59)
        self.assertEqual(len(record['coords'][0]['conformers'][0]['z']),59)

    def test_target_roundtrip_and_sign_are_distinct_from_molar_pic50(self):
        for concentration in (.001,.1,1,8,13.77,1000):
            y=-math.log10(concentration)
            self.assertAlmostEqual(concentration_from_target(y),concentration)
            self.assertAlmostEqual(10**(6-(y+6)),concentration)
        ref={'mean_log10_ic50':1.,'sd_log10_ic50':.5}
        self.assertEqual(ic50_zscore(-1.,ref),0)
        self.assertEqual(ic50_zscore(-2.,ref),2)
        self.assertEqual(ic50_zscore(0.,ref),-2)

    def test_cross_source_context_matches_serving_and_never_invents_observations(self):
        bundles={name:dataset_resource(name) for name in ('GDSC','CCLE')}
        _,view=resolve_catalogue_pair(bundles,'Afatinib','ACH-000681')
        model,metadata,pred,scaled,shifted,scale,mean=prepare_pair_context(view,'Afatinib','ACH-000681')
        row=predict_pairs('GDSC',[('Afatinib','ACH-000681')])['results'][0]
        self.assertAlmostEqual(float(pred[0]),row['predicted_neglog10_ic50'],places=5)
        self.assertAlmostEqual(row['predicted_ic50_zscore'],.7044,places=3)
        self.assertIsNone(row['observed_neglog10_ic50'])
        self.assertIsNone(row['absolute_log_error'])
        self.assertTrue(row['cross_source_features'])
        self.assertEqual(scaled.shape,(1,1031))
        self.assertGreater(scale,0)

    def test_response_gauge_accepts_positive_negative_and_zero_targets(self):
        from pathdsp.lab_visuals import response_gauge
        with patch('pathdsp.lab_visuals.st.plotly_chart') as display, patch('pathdsp.lab_visuals.st.caption'):
            for value in (-1.,0.,1.):response_gauge(value,None,value)
            self.assertEqual(display.call_count,3)
            for call in display.call_args_list:
                self.assertTrue(call.args[0].to_json())
