import unittest,json,hashlib
from pathlib import Path
import pandas as pd
from pathdsp.biology import biological_evidence,merge_crosscheck

class BiologyTests(unittest.TestCase):
    def test_crosscheck_preserves_scores_without_inferring_drug_response(self):
        annotations=pd.DataFrame({'gene_name':['A','A','B'],
            'interaction_types':['inhibitor','','activator'],
            'interaction_source_db_name':['source1','source2','source3']})
        table=merge_crosscheck(annotations,{'A':-1.2},{'A':.9})
        self.assertEqual(table.gene.tolist(),['A'])
        self.assertEqual(table.iloc[0].gene_effect,-1.2)
        self.assertEqual(table.iloc[0].dependency_probability,.9)
        self.assertNotIn('sensitivity',table.columns)
        self.assertEqual(table.iloc[0].reported_interaction_types,'inhibitor')

    def test_unmeasured_and_unknown_pairs_are_not_fabricated(self):
        summary,table=biological_evidence('not-a-real-drug','not-a-real-cell')
        self.assertTrue(table.empty)
        self.assertIn('No exact',summary['measurement_evidence'])
        self.assertEqual(summary['biological_crosscheck_genes'],0)
        self.assertIn('Not established',summary['biological_validation_status'])

    def test_real_packaged_overlap_is_traceable_and_not_a_prediction(self):
        summary,table=biological_evidence('Erlotinib','ACH-000001',.609)
        self.assertIn('statistical',summary['prediction_origin'])
        self.assertIn('assay response present',summary['measurement_evidence'])
        self.assertIn('not',summary['biological_validation_status'].lower())
        self.assertEqual(summary['biological_crosscheck_genes'],len(table))
        if not table.empty:
            self.assertTrue(table.dependency_probability.dropna().between(0,1).all())
        root=Path(__file__).resolve().parents[1]/'app_data/biology'
        provenance=json.loads((root/'provenance.json').read_text())
        for name,digest in provenance['packaged_sha256'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest)
