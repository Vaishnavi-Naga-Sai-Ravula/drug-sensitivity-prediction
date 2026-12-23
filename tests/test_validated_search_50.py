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
from scripts import run_validated_search_50 as runner


def small_network(inputs,recipe):
    return torch.nn.Sequential(torch.nn.Linear(inputs,8),torch.nn.ELU(),torch.nn.Dropout(.1),torch.nn.Linear(8,1))


class ValidatedSearchTests(unittest.TestCase):
    def test_epoch_resume_matches_continuous_run(self):
        torch.set_num_threads(2)
        x=np.random.default_rng(7).normal(size=(100,4)).astype('float32')
        y=x[:,0];roles=runner.split_roles(100)
        with tempfile.TemporaryDirectory() as directory, patch.object(runner,'make_network',side_effect=small_network):
            first=Path(directory)/'chunked';second=Path(directory)/'continuous'
            self.assertIsNone(runner.train_chunk(first,x,y,np.zeros(100,dtype='float32'),roles,runner.RECIPES['baseline'],42,2,'cpu',1))
            runner.train_chunk(first,x,y,np.zeros(100,dtype='float32'),roles,runner.RECIPES['baseline'],42,2,'cpu',1)
            runner.train_chunk(second,x,y,np.zeros(100,dtype='float32'),roles,runner.RECIPES['baseline'],42,2,'cpu',2)
            a=torch.load(first/'best_model.pt',weights_only=True);b=torch.load(second/'best_model.pt',weights_only=True)
            for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_roles_are_disjoint_and_drug_offsets_ignore_reserved_targets(self):
        roles=runner.split_roles(100)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(roles.values()))),np.arange(100))
        for a in roles:
            for b in roles:
                if a!=b:self.assertFalse(set(roles[a])&set(roles[b]))
        meta=pd.DataFrame({'drug':['A','A','B','B']})
        first=runner.drug_offsets(meta,np.array([1.,2.,3.,4.]),np.array([0,2]))[0]
        second=runner.drug_offsets(meta,np.array([1.,200.,3.,400.]),np.array([0,2]))[0]
        np.testing.assert_array_equal(first,second)

    def test_gate_does_not_approve_serving_or_hide_metric_regression(self):
        base=dict(mae=.3,mse=.16,rmse=.4,r2=.89,pcc=.94)
        bad=dict(mae=.31,mse=.15,rmse=.387,r2=.90,pcc=.95)
        self.assertFalse(runner.candidate_gate(base,bad)['matched_baseline_nonregression'])
        great=dict(mae=.2,mse=.09,rmse=.3,r2=.95,pcc=.97)
        gate=runner.candidate_gate(base,great)
        self.assertTrue(gate['published_numeric_targets_met'])
        self.assertFalse(gate['serving_promotion_approved'])

    def test_search_advances_and_finalization_freezes(self):
        x=np.random.default_rng(4).normal(size=(100,4)).astype('float32')
        bundle=SimpleNamespace(X=x,y=x[:,0],feature_names=list('ABCD'),
            meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]}))
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            def call(action):
                args=['test','--output',str(output),'--action',action,'--epochs','1','--device','cpu','--max-new-epochs','1']
                with patch.object(sys,'argv',args),patch.object(runner,'build_dataset',return_value=bundle),patch.object(runner,'make_network',side_effect=small_network):runner.main()
            call('plan')
            for _ in range(12):
                call('train')
                if (output/'status.json').exists() and json.loads((output/'status.json').read_text())['training_complete']:break
            self.assertEqual(len(list(output.glob('*_seed42/done.json'))),5)
            self.assertFalse((output/'final_metrics.csv').exists())
            call('finalize')
            self.assertTrue((output/'evidence_manifest.json').exists())
            before=(output/'final_results.json').read_bytes()
            call('train')
            self.assertEqual(before,(output/'final_results.json').read_bytes())


if __name__=='__main__':unittest.main()
