import unittest
import numpy as np
import torch
import pandas as pd
from types import SimpleNamespace
from unittest.mock import patch
from pathdsp.ic50 import quartile_summary,quartile_threshold_table,ic50_zscore
from pathdsp.uncertainty import mc_dropout

class DiagnosticTests(unittest.TestCase):
    def test_quartile_band_is_not_forced_to_match_mean_sign(self):
        # Mean-relative and percentile-relative interpretations answer different questions.
        ref={'q25_log10_ic50':-1.,'q75_log10_ic50':1.,'fit_pairs':20,
             'mean_log10_ic50':0.,'sd_log10_ic50':2.}
        result=quartile_summary(.2,-.2,ref)
        self.assertLess(ic50_zscore(.2,ref),0)
        self.assertGreater(ic50_zscore(-.2,ref),0)
        self.assertIn('Middle',result['predicted_reference_quartile'])
        self.assertIn('Middle',result['observed_reference_quartile'])
        self.assertIsNone(quartile_summary(1,None,None)['reference_q25_zscore'])

    def test_cell_ranking_uses_one_route_and_keeps_unmeasured_responses_missing(self):
        from pathdsp.comparison_ui import cell_line_ranking
        bundle=SimpleNamespace(drug_index={'d':0},cell_ids=['a','b'])
        def predict(source,pairs):
            return {'results':[{'drug':d,'cell':c,'model_route':source,'cross_source_features':False,
                                'predicted_neglog10_ic50':1. if c=='a' else 2.,
                                'observed_neglog10_ic50':None if c=='b' else 1.}
                               for d,c in pairs]}
        with patch('pathdsp.comparison_ui.dataset_resource',return_value=bundle),patch('pathdsp.comparison_ui.predict_pairs',side_effect=predict):
            source,frame=cell_line_ranking('D','GDSC')
        self.assertEqual(source,'GDSC');self.assertEqual(frame.cell.tolist(),['b','a'])
        self.assertTrue(pd.isna(frame.iloc[0].observed_ic50_uM_assuming_source_unit))
        self.assertEqual(frame.research_rank.tolist(),[1,2])

    def test_z_quartiles_and_negative_log_cutoffs_keep_one_concentration_direction(self):
        ref={'q25_log10_ic50':-1.,'q75_log10_ic50':1.,'fit_pairs':8,
             'mean_log10_ic50':.2,'sd_log10_ic50':2.}
        result=quartile_summary(2,-2,ref)
        self.assertAlmostEqual(result['reference_q25_zscore'],-.6)
        self.assertAlmostEqual(result['reference_q75_zscore'],.4)
        self.assertAlmostEqual(result['reference_q25_ic50_uM_assuming_source_unit'],.1)
        self.assertAlmostEqual(result['reference_q75_ic50_uM_assuming_source_unit'],10.)
        self.assertIn('Lower',result['predicted_reference_quartile'])
        self.assertIn('Upper',result['observed_reference_quartile'])
        table=quartile_threshold_table(result)
        self.assertEqual(table.iloc[0]['−log10(IC50) at the same cut point'],1.)
        self.assertEqual(table.iloc[1]['−log10(IC50) at the same cut point'],-1.)
        self.assertLess(ic50_zscore(2,ref),result['reference_q25_zscore'])
        # A skewed panel need not have symmetric quartile Z cutoffs.
        self.assertNotEqual(abs(result['reference_q25_zscore']),abs(result['reference_q75_zscore']))
    def test_quartile_direction_boundaries_ties_and_missingness(self):
        ref={'q25_log10_ic50':-1.,'q75_log10_ic50':1.,'fit_pairs':8}
        self.assertIn('Lower',quartile_summary(2,None,ref)['predicted_reference_quartile'])
        self.assertIn('Upper',quartile_summary(-2,None,ref)['predicted_reference_quartile'])
        self.assertIn('Middle',quartile_summary(1,None,ref)['predicted_reference_quartile'])
        self.assertIn('Unmeasured',quartile_summary(0,None,ref)['observed_reference_quartile'])
        self.assertIn('Unavailable',quartile_summary(0,0,{'fit_pairs':9,'q25_log10_ic50':1.,'q75_log10_ic50':1.})['predicted_reference_quartile'])

    def test_dropout_is_repeatable_and_does_not_mutate_model_or_global_rng(self):
        model=torch.nn.Sequential(torch.nn.Linear(3,12),torch.nn.ELU(),torch.nn.Dropout(.3),torch.nn.Linear(12,1)).eval()
        x=np.ones((2,3),dtype=np.float32)
        with torch.no_grad():before=model(torch.from_numpy(x)).numpy().copy()
        rng=torch.random.get_rng_state().clone()
        first=mc_dropout(model,x,30,42,2.,3.)
        second=mc_dropout(model,x,30,42,2.,3.)
        raw=mc_dropout(model,x,30,42)
        np.testing.assert_allclose(first['draws'],raw['draws']*2.+3.,rtol=1e-6)
        np.testing.assert_array_equal(first['draws'],second['draws'])
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertFalse(model[2].training)
        with torch.no_grad():np.testing.assert_array_equal(before,model(torch.from_numpy(x)).numpy())
        self.assertTrue((first['sd']>0).all())
        np.testing.assert_allclose(first['normal_low'],first['mean']-1.96*first['sd'])
        np.testing.assert_allclose(first['normal_high'],first['mean']+1.96*first['sd'])
        self.assertIn('Uncalibrated',first['status'])
