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
from scripts import screen_expression_neural as runner
from scripts import run_validated_search_50 as trainer


def small_network(inputs,recipe):
    return torch.nn.Sequential(torch.nn.Linear(inputs,8),torch.nn.ELU(),torch.nn.Dropout(.1),torch.nn.Linear(8,1))


class ExpressionNeuralScreenTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(100,190)).astype('float32')
        bundle=SimpleNamespace(X=x,y=x[:,0],feature_names=[f'CHEM__C{i}' for i in range(3)]+[f'EXP__P{i}' for i in range(187)],
            meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]}))
        recovered=pd.DataFrame(rng.normal(size=(10,196)),index=[f'C{i}' for i in range(10)],columns=[f'P{i}' for i in range(196)])
        recovered.loc['C9']=np.nan
        return bundle,recovered

    def test_variants_preserve_rows_and_missing_indicator(self):
        bundle,recovered=self.fixture()
        variants=runner.feature_variants(bundle,recovered)
        self.assertEqual(variants['original'][0].shape,(100,190))
        self.assertEqual(variants['append_nine'][0].shape,(100,200))
        self.assertEqual(variants['replace_expression'][0].shape,(100,200))
        np.testing.assert_array_equal(variants['append_nine'][0][:,-1],bundle.meta.cell.eq('C9').astype(float))
        self.assertTrue(np.isnan(variants['append_nine'][0][9,-10:-1]).all())
        with self.assertRaisesRegex(ValueError,'All target cells'):
            runner.feature_variants(bundle,recovered.drop(index='C9'))

    def test_gate_requires_material_rmse_and_nonworse_mae(self):
        rows=pd.DataFrame([dict(fold=f,variant=name,rmse=score,mae=mae,mse=score**2,r2=1-score**2,pcc=.95) for f in [1,2,3] for name,score,mae in [('original',.4,.3),('append_nine',.399,.299),('replace_expression',.39,.31)]])
        result=runner.screen_gate(rows.groupby('variant')[['rmse','mae','mse','r2','pcc']].mean(),rows)
        self.assertFalse(result['screen_passed'])
        self.assertFalse(result['published_targets_assessed'])

    def test_bounded_screen_completes_without_outer_test_outputs(self):
        bundle,recovered=self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            def call(action):
                args=['test','--output',str(output),'--action',action,'--epochs','1','--device','cpu']
                with patch.object(sys,'argv',args),patch.object(runner,'build_dataset',return_value=bundle),patch.object(runner.pd,'read_csv',return_value=recovered),patch.object(trainer,'make_network',side_effect=small_network):runner.main()
            call('plan')
            for _ in range(10):call('train')
            self.assertEqual(len(list(output.glob('*/done.json'))),9)
            call('summarize')
            result=json.loads((output/'screen_results.json').read_text())
            self.assertFalse(result['outer_test_evaluated'])
            self.assertFalse(result['serving_promotion_approved'])
            self.assertFalse(list(output.glob('*test*predictions*')))
            before=(output/'screen_results.json').read_bytes();call('train')
            self.assertEqual(before,(output/'screen_results.json').read_bytes())


if __name__=='__main__':unittest.main()
