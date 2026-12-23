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
from scripts import screen_update_budget as runner
from scripts import update_budget_trainer as trainer


def row(rmse=.4,mae=.3,pcc=.94):
    return dict(pairs=10,mae=mae,mse=rmse**2,rmse=rmse,r2=1-rmse**2,pcc=pcc)


class UpdateBudgetTests(unittest.TestCase):
    def test_selection_and_confirmation_require_nonregression(self):
        control=row()
        self.assertIsNone(runner.select_batch(control,[dict(batch_size=64,**row(.399)),dict(batch_size=32,**row(.39,mae=.31))]))
        self.assertEqual(runner.select_batch(control,[dict(batch_size=64,**row(.39,mae=.29,pcc=.95))]),64)
        base=pd.DataFrame([dict(fold=f,**row()) for f in [1,2,3]])
        candidate=pd.DataFrame([dict(fold=f,**row(.39,mae=.29,pcc=.95)) for f in [1,2,3]])
        self.assertTrue(runner.confirmation_gate(base,candidate)['screen_passed'])

    def test_early_rejection_skips_confirmation(self):
        self.pipeline(False,2)

    def test_qualifying_batch_gets_only_two_confirmation_fits(self):
        self.pipeline(True,4)

    def pipeline(self,improves,expected_fits):
        x=np.random.default_rng(5).normal(size=(100,4)).astype('float32')
        data=SimpleNamespace(X=x,y=x[:,0],feature_names=list('ABCD'),
             meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]}))
        controls=pd.DataFrame([dict(fold=f,**row()) for f in [1,2,3]])
        calls=[]
        def fake_fit(folder,*args,batch_size=256):
            path=folder/'done.json'
            if not path.exists():calls.append(folder.name);path.write_text('{}')
            return row(.39,mae=.29,pcc=.95) if improves else row(.5,mae=.4,pcc=.9)
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            def call(action):
                args=['test','--output',str(output),'--action',action,'--epochs','1','--device','cpu']
                with patch.object(sys,'argv',args),patch.object(runner,'build_dataset',return_value=data),patch.object(runner,'load_controls',return_value=(controls,{'software_fixture':True})),patch.object(runner,'train_chunk',side_effect=fake_fit):runner.main()
            call('plan')
            for _ in range(6):
                call('train')
                if json.loads((output/'status.json').read_text()).get('training_complete'):break
            self.assertEqual(len(calls),expected_fits)
            call('summarize')
            result=json.loads((output/'screen_results.json').read_text())
            self.assertEqual(result['screen_passed'],improves)
            self.assertFalse(result['outer_test_evaluated'])
            before=(output/'screen_results.json').read_bytes();call('train')
            self.assertEqual(before,(output/'screen_results.json').read_bytes())

    def test_batch_steps_and_exact_epoch_resume(self):
        def small(inputs,recipe):return torch.nn.Sequential(torch.nn.Linear(inputs,8),torch.nn.ELU(),torch.nn.Dropout(.1),torch.nn.Linear(8,1))
        torch.set_num_threads(2)
        x=np.random.default_rng(9).normal(size=(40,4)).astype('float32');y=x[:,0]
        roles=dict(fit=np.arange(32),tune=np.arange(32,40))
        recipe={'init':'xavier','loss':'mse','centered':True}
        with tempfile.TemporaryDirectory() as directory,patch.object(trainer,'make_network',side_effect=small):
            a=Path(directory)/'chunked';b=Path(directory)/'full'
            trainer.train_chunk(a,x,y,np.zeros(40,dtype=np.float32),roles,recipe,42,2,'cpu',1,batch_size=8)
            trainer.train_chunk(a,x,y,np.zeros(40,dtype=np.float32),roles,recipe,42,2,'cpu',1,batch_size=8)
            trainer.train_chunk(b,x,y,np.zeros(40,dtype=np.float32),roles,recipe,42,2,'cpu',2,batch_size=8)
            first=torch.load(a/'best_model.pt',weights_only=True);second=torch.load(b/'best_model.pt',weights_only=True)
            for key in first:torch.testing.assert_close(first[key],second[key],rtol=0,atol=0)
            history=pd.read_csv(a/'history.csv')
            self.assertEqual(history.iloc[-1].completed_optimizer_steps,8)


if __name__=='__main__':unittest.main()
