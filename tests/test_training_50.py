import unittest, tempfile, json, sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scripts import compare_training_50 as runner

class Training50Tests(unittest.TestCase):
    def test_chunk_resume_and_optimizer_guard(self):
        x=np.random.default_rng(12).normal(size=(40,4)).astype('float32')
        bundle=SimpleNamespace(X=x,y=x[:,0],meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(40)],'cell':[f'C{i%10}' for i in range(40)]}),feature_names=list('ABCD'))
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'run'
            args=['test','--output',str(out),'--epochs','1','--batch-size','16','--optimizer','adam','--max-new-fits','1']
            with patch.object(sys,'argv',args),patch.object(runner,'build_dataset',return_value=bundle):runner.main()
            self.assertEqual(json.loads((out/'protocol.json').read_text())['completed_fits'],1)
            self.assertFalse((out/'paired_improvement_counts.csv').exists())
            original_fit=runner.fit_model
            with patch.object(sys,'argv',args+['--resume']),patch.object(runner,'build_dataset',return_value=bundle),patch.object(runner,'fit_model',wraps=original_fit) as fit:
                runner.main()
                self.assertEqual(fit.call_count,1)
            self.assertEqual(json.loads((out/'protocol.json').read_text())['completed_fits'],2)
            self.assertTrue((out/'paired_improvement_counts.csv').is_file())
            args[args.index('--optimizer')+1]='adamw'
            with patch.object(sys,'argv',args+['--resume']),patch.object(runner,'build_dataset',return_value=bundle):
                with self.assertRaisesRegex(ValueError,'optimizer'):runner.main()

if __name__=='__main__':unittest.main()
