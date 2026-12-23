import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scripts import run_matched_cv_50 as runner
from scripts import run_validated_search_50 as trainer


def small_model(inputs,recipe):
    return torch.nn.Sequential(torch.nn.Linear(inputs,8),torch.nn.ELU(),torch.nn.Dropout(.1),torch.nn.Linear(8,1))


class MatchedCVTests(unittest.TestCase):
    def test_each_pair_is_outer_test_once_and_inner_roles_are_disjoint(self):
        tests=[]
        for _,roles in runner.fold_roles(100,42,10):
            tests.extend(roles['test'])
            self.assertFalse(set(roles['fit'])&set(roles['tune']))
            self.assertFalse(set(roles['fit'])&set(roles['test']))
            self.assertFalse(set(roles['tune'])&set(roles['test']))
        np.testing.assert_array_equal(np.sort(tests),np.arange(100))

    def test_completed_cv_outputs_cover_all_pairs_and_freeze(self):
        x=np.random.default_rng(4).normal(size=(100,4)).astype('float32')
        bundle=SimpleNamespace(X=x,y=x[:,0],feature_names=list('ABCD'),
          meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]}))
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            def call(action):
                args=['test','--output',str(output),'--action',action,'--epochs','1','--folds','2','--device','cpu']
                with patch.object(sys,'argv',args),patch.object(runner,'build_dataset',return_value=bundle),patch.object(runner,'make_network',side_effect=small_model),patch.object(trainer,'make_network',side_effect=small_model):runner.main()
            call('plan')
            for _ in range(5):call('train')
            self.assertFalse((output/'fold_metrics.csv').exists())
            call('finalize')
            rows=pd.read_csv(output/'out_of_fold_predictions.csv')
            self.assertEqual(len(rows),100)
            self.assertFalse(rows.pair_id.duplicated().any())
            self.assertEqual(len(pd.read_csv(output/'fold_metrics.csv')),6)
            before=(output/'final_results.json').read_bytes()
            call('train')
            self.assertEqual(before,(output/'final_results.json').read_bytes())
            self.assertFalse(json.loads(before)['mean_fold_acceptance']['serving_promotion_approved'])


if __name__=='__main__':unittest.main()
