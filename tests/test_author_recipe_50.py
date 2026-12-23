import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import sys
import numpy as np
import torch
from scripts import train_author_recipe_50 as runner


class AuthorRecipeTests(unittest.TestCase):
    def test_loss_and_initialization(self):
        self.assertAlmostEqual(float(runner.rmse_loss(torch.tensor([[0.],[2.]]),torch.tensor([[0.],[0.]]))),
                               float(np.sqrt(2+1e-6)),places=6)
        with self.assertRaisesRegex(ValueError,'broadcasting'):
            runner.rmse_loss(torch.zeros(2,1),torch.zeros(2))
        model=runner.make_model(4,.1)
        for layer in model.modules():
            if isinstance(layer,torch.nn.Linear):
                torch.testing.assert_close(layer.bias,torch.full_like(layer.bias,.01))

    def test_epoch_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            x=np.random.default_rng(5).normal(size=(40,4)).astype('float32')
            data=root/'data.npz'
            np.savez(data,X=x,y=x[:,0],drug=np.array([f'D{i//10}' for i in range(40)]),
                     cell=np.array([f'C{i%10}' for i in range(40)]),feature_names=np.array(list('ABCD')))
            def run(name,chunk,resume=False):
                args=['run','--data',str(data),'--output',str(root/name),'--epochs','2',
                      '--max-new-epochs',str(chunk),'--device','cpu']+(['--resume'] if resume else [])
                with patch.object(sys,'argv',args):runner.main()
            run('chunked',1)
            self.assertFalse((root/'chunked/metrics.csv').exists())
            run('chunked',1,True)
            run('full',0)
            first=torch.load(root/'chunked/best_model.pt',weights_only=True)
            second=torch.load(root/'full/best_model.pt',weights_only=True)
            for key in first:
                torch.testing.assert_close(first[key],second[key],rtol=0,atol=0)
            self.assertTrue((root/'chunked/completion.json').is_file())


if __name__=='__main__':
    unittest.main()
