import json
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scripts.extend_original_epochs import verified_source_checkpoint,continuation_gate
from scripts import extend_original_epochs as extension
from scripts import run_validated_search_50 as trainer


def small_network(inputs,recipe):
    return torch.nn.Sequential(torch.nn.Linear(inputs,8),torch.nn.ELU(),torch.nn.Dropout(.1),torch.nn.Linear(8,1))


class EpochExtensionTests(unittest.TestCase):
    def test_full_extension_workflow_preserves_source(self):
        x=np.random.default_rng(7).normal(size=(100,4)).astype('float32')
        bundle=SimpleNamespace(X=x,y=x[:,0],feature_names=list('ABCD'),meta=pd.DataFrame({'drug':[f'D{i//10}' for i in range(100)],'cell':[f'C{i%10}' for i in range(100)]}))
        from pathdsp.model import standardize_fit,standardize_transform
        with tempfile.TemporaryDirectory() as directory,patch.object(trainer,'make_network',side_effect=small_network):
            source=Path(directory)/'source';source.mkdir();output=Path(directory)/'extended'
            protocol=dict(epochs=50,folds_screened=[1,2,3],device='cpu',torch_version=str(torch.__version__),
                data_sha256=hashlib.sha256((extension.ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),
                code_sha256={'pathdsp/model.py':hashlib.sha256((extension.ROOT/'pathdsp/model.py').read_bytes()).hexdigest()},feature_names={'original':bundle.feature_names})
            (source/'protocol.json').write_text(json.dumps(protocol));(source/'status.json').write_text(json.dumps({'training_complete':True}))
            for fold,roles in list(extension.fold_roles(100,42,10))[:3]:
                folder=source/f'fold{fold}_original';scaler=standardize_fit(x[roles['fit']]);scaled=standardize_transform(x,*scaler)
                offset,reference,fallback=trainer.drug_offsets(bundle.meta,bundle.y,roles['fit'])
                trainer.train_chunk(folder,scaled,bundle.y,offset,roles,trainer.RECIPES['drug_centered'],42+fold,1,'cpu',1)
                # Simulate an epoch50 source solely to exercise the continuation interface; not study data.
                state=torch.load(folder/'last_epoch.pt',weights_only=True)
                state['epoch']=50;state['history']=[dict(state['history'][0],epoch=i) for i in range(1,51)]
                torch.save(state,folder/'last_epoch.pt');pd.DataFrame(state['history']).to_csv(folder/'history.csv',index=False)
                done=json.loads((folder/'done.json').read_text());done['sha256']['history.csv']=hashlib.sha256((folder/'history.csv').read_bytes()).hexdigest();(folder/'done.json').write_text(json.dumps(done))
                np.savez(folder/'preprocessing.npz',medians=scaler[0],means=scaler[1],scales=scaler[2])
                reference.to_csv(folder/'fitting_drug_reference.csv');(folder/'feature_metadata.json').write_text(json.dumps({'fitting_global_response_mean':fallback}))
                member=bundle.meta.copy();member['role']=''
                for role,indices in roles.items():member.loc[indices,'role']=role
                member.to_csv(folder/'membership.csv',index=False)
            hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            (source/'evidence_manifest.json').write_text(json.dumps({'sha256':hashes}))
            def call(action):
                args=['test','--source-run',str(source),'--output',str(output),'--action',action,'--max-epochs','51','--device','cpu']
                with patch.object(sys,'argv',args),patch.object(extension,'build_dataset',return_value=bundle):extension.main()
            call('plan')
            for _ in range(4):call('train')
            call('summarize')
            self.assertTrue((output/'extension_results.json').is_file())
            self.assertFalse(json.loads((output/'extension_results.json').read_text())['outer_test_evaluated'])
            for name,expected in hashes.items():self.assertEqual(hashlib.sha256((source/name).read_bytes()).hexdigest(),expected)

    def test_copied_full_checkpoint_continues_exactly(self):
        torch.set_num_threads(2)
        X=np.random.default_rng(3).normal(size=(40,4)).astype('float32');y=X[:,0]
        roles={'fit':np.arange(30),'tune':np.arange(30,40)}
        with tempfile.TemporaryDirectory() as directory,patch.object(trainer,'make_network',side_effect=small_network):
            source=Path(directory)/'source';new=Path(directory)/'new';continuous=Path(directory)/'continuous'
            trainer.train_chunk(source,X,y,np.zeros_like(y),roles,trainer.RECIPES['drug_centered'],42,1,'cpu',1)
            checkpoint=verified_source_checkpoint(source,1)
            new.mkdir();shutil.copy2(checkpoint,new/'last_epoch.pt')
            trainer.train_chunk(new,X,y,np.zeros_like(y),roles,trainer.RECIPES['drug_centered'],42,2,'cpu',1)
            trainer.train_chunk(continuous,X,y,np.zeros_like(y),roles,trainer.RECIPES['drug_centered'],42,2,'cpu',2)
            a=torch.load(new/'best_model.pt',weights_only=True);b=torch.load(continuous/'best_model.pt',weights_only=True)
            for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,'epoch'):verified_source_checkpoint(source,2)
            (source/'best_model.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):verified_source_checkpoint(source,1)

    def test_gate_rejects_tradeoff_and_marks_validation_only(self):
        old=pd.DataFrame([dict(fold=i,mae=.3,mse=.16,rmse=.4,r2=.89,pcc=.94) for i in [1,2,3]])
        new=old.assign(mae=.31,mse=.15,rmse=.387,r2=.9,pcc=.95)
        result=continuation_gate(old,new)
        self.assertFalse(result['material_validation_improvement'])
        self.assertFalse(result['published_targets_assessed'])
        self.assertFalse(result['serving_promotion_approved'])
        self.assertTrue(continuation_gate(old,new.assign(mae=.29))['material_validation_improvement'])


if __name__=='__main__':unittest.main()
