import unittest
import numpy as np
import pandas as pd
from pathdsp.drug_effect_audit import fit_baselines,baseline_predictions,relative_response,metrics

class DrugEffectAuditTests(unittest.TestCase):
    def test_fitting_only_references_and_unseen_fallbacks(self):
        meta=pd.DataFrame({'drug':['a','a','b','b'],'cell':['x','y','x','y']})
        stats=fit_baselines(meta,[1,3,5,7])
        test=pd.DataFrame({'drug':['a','unseen'],'cell':['x','unseen']})
        predictions=baseline_predictions(test,stats)
        np.testing.assert_allclose(predictions['drug_mean'],[2,4])
        np.testing.assert_allclose(predictions['cell_mean'],[3,4])
        z,fallbacks=relative_response([3,4],test,stats)
        np.testing.assert_allclose(z,[-1,0]);self.assertEqual(fallbacks,1)
        self.assertEqual(stats['drug_mean']['a'],2)

    def test_invalid_spread_or_nonfinite_values_do_not_create_scores(self):
        meta=pd.DataFrame({'drug':['a','a'],'cell':['x','y']})
        with self.assertRaises(ValueError):fit_baselines(meta,[1,np.nan])
        stats=fit_baselines(meta,[1,1])
        with self.assertRaises(ValueError):relative_response([1,2],meta,stats)
        self.assertIsNone(metrics([1,1],[1,1])['r2'])
        self.assertLess(metrics([0,1],[10,10])['r2'],0)
