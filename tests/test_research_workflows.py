import unittest
import numpy as np
import pandas as pd
from pathdsp.research_workflows import expression_upload,run_ssgsea,ensemble_pair,parse_sanger

class ResearchWorkflowTests(unittest.TestCase):
    def test_raw_expression_is_scored_and_invalid_inputs_rejected(self):
        frame=pd.DataFrame({'sample_A':np.arange(1,31,dtype=float),'sample_B':np.arange(30,0,-1,dtype=float)},index=['GENE'+str(i) for i in range(30)])
        raw=frame.to_csv().encode();gmt=('SET_A\tdemo\t'+'\t'.join(frame.index[:10])+'\nSET_B\tdemo\t'+'\t'.join(frame.index[15:25])).encode()
        scores,coverage,manifest=run_ssgsea(raw,gmt)
        self.assertEqual(len(scores),4);self.assertEqual(manifest['samples'],2)
        self.assertTrue(np.isfinite(pd.to_numeric(scores.ES)).all())
        self.assertIn('Not established',manifest['prediction_compatibility'])
        bad=frame.copy();bad.iloc[0,0]=np.nan
        with self.assertRaises(ValueError):expression_upload(bad.to_csv().encode())
        with self.assertRaises(ValueError):run_ssgsea(raw,b'BAD\tdemo\tMISSING')
        with self.assertRaises(ValueError):expression_upload(b'gene,sample,sample\nG,1,2\n')

    def test_live_ensemble_reproduces_saved_candidate_prediction(self):
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        saved=pd.read_csv(root/'research/fnn_xgboost_candidate_20261110/tune_selected_blend_test_predictions.csv').iloc[0]
        result=ensemble_pair(saved.drug,saved.cell)
        self.assertAlmostEqual(result.iloc[2].predicted_neglog10_ic50,saved.predicted_neglog10_ic50,places=5)
        self.assertEqual(result.research_cell_role.tolist(),['test']*3)
        self.assertEqual(result.drug.tolist(),[saved.drug]*3)
        self.assertIn('research_scaler.npz',result.iloc[0].artifact_sha256)

    def test_sanger_requires_exact_identity_and_linked_tissue(self):
        record={'data':{'id':'SIDM00105','attributes':{'name':'MODEL'},'relationships':{'tissue':{'data':{'type':'tissue','id':'ovary'}}}},
                'included':[{'id':'ovary','type':'tissue','attributes':{'name':'Ovary'}}]}
        self.assertEqual(parse_sanger(record,'SIDM00105')['tissue'],'Ovary')
        with self.assertRaises(ValueError):parse_sanger(record,'SIDM00003')
