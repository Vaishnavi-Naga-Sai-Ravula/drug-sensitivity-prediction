import unittest
import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from scripts.compare_training_dropout import partitions, inner_partition, fit_model, metrics


class DropoutExperimentTests(unittest.TestCase):
    def test_completed_run_resumes_and_detects_changed_outputs(self):
        from scripts.compare_training_dropout import main
        x=np.random.default_rng(12).normal(size=(40,4)).astype('float32')
        meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(40)],'cell':[f'C{i%10}' for i in range(40)]})
        bundle=SimpleNamespace(X=x,y=x[:,0],meta=meta,feature_names=['A','B','C','D'])
        with TemporaryDirectory() as folder:
            output=Path(folder)/'experiment'
            args=['experiment','--output',str(output),'--epochs','1','--batch-size','16']
            with patch('sys.argv',args),patch('scripts.compare_training_dropout.build_dataset',return_value=bundle):
                main()
            protocol=json.loads((output/'protocol.json').read_text())
            self.assertEqual(protocol['completed_fits'],2)
            before=(output/'metric_comparison.csv').read_bytes()
            with patch('sys.argv',args+['--resume']),patch('scripts.compare_training_dropout.build_dataset',return_value=bundle),patch('scripts.compare_training_dropout.fit_model',side_effect=AssertionError('Completed fit retrained')):
                main()
            self.assertEqual(before,(output/'metric_comparison.csv').read_bytes())
            with (output/'seed_42_fold_1_p0.1_GDSC_predictions.csv').open('a') as stream:
                stream.write('changed')
            with patch('sys.argv',args+['--resume']),patch('scripts.compare_training_dropout.build_dataset',return_value=bundle):
                with self.assertRaisesRegex(ValueError,'changed or is missing'):
                    main()

    def test_cv_covers_each_pair_once(self):
        meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]})
        plan=list(partitions(meta,'cv',42,10))
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _,_,test in plan])),np.arange(100))
        for fold,development,test in plan:
            fit,tune=inner_partition(meta,development,'cv',42+fold)
            self.assertFalse(set(fit)&set(tune))
            self.assertFalse(set(np.r_[fit,tune])&set(test))

    def test_lodo_excludes_one_drug_in_both_development_roles(self):
        meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]})
        plan=list(partitions(meta,'lodo',42,10))
        self.assertEqual(len(plan),10)
        for fold,development,test in plan:
            fit,tune=inner_partition(meta,development,'lodo',42+fold)
            self.assertEqual(meta.iloc[test].drug.nunique(),1)
            self.assertFalse(set(meta.iloc[fit].drug)&set(meta.iloc[test].drug))
            self.assertFalse(set(meta.iloc[fit].drug)&set(meta.iloc[tune].drug))

    def test_training_uses_configured_probability(self):
        torch.set_num_threads(2)
        x=np.random.default_rng(42).normal(size=(20,4)).astype('float32')
        y=x[:,0]
        model,history,score=fit_model(x,y,np.arange(16),np.arange(16,20),.2,42,1,'cpu',8)
        self.assertEqual([layer.p for layer in model.modules() if isinstance(layer,torch.nn.Dropout)],[.2]*4)
        self.assertEqual(len(history),1)
        self.assertTrue(np.isfinite(score))
        self.assertAlmostEqual(metrics([0,1],[0,2])['mse'],.5)
