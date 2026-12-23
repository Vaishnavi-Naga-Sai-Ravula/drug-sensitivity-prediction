import unittest
import numpy as np
import pandas as pd
import torch
from pathdsp.paper_extensions import compare_pathway_scores, integrated_gradients


class PaperExtensionTests(unittest.TestCase):
    def test_diffrank_direction_ties_and_fdr(self):
        frame=pd.DataFrame({'gene':[f'G{i}' for i in range(20)],'A':range(20),'B':range(19,-1,-1)})
        gmt='HIGH\tdescription\t'+'\t'.join(f'G{i}' for i in range(15,20))
        result=compare_pathway_scores(frame.to_csv(index=False).encode(),gmt.encode()).set_index('sample')
        self.assertLess(result.loc['A','diffrank'],0)
        self.assertGreater(result.loc['A','rank_biserial'],0)
        self.assertGreater(result.loc['B','diffrank'],0)
        self.assertTrue(result.mann_whitney_fdr.between(0,1).all())
        self.assertGreaterEqual(result.loc['A','mann_whitney_fdr'],result.loc['A','mann_whitney_p'])

    def test_integrated_gradients_linear_completeness_and_model_state(self):
        model=torch.nn.Linear(3,1)
        model.weight.data.copy_(torch.tensor([[2.,-1.,3.]]))
        model.bias.data.fill_(4)
        model.train()
        before=torch.random.get_rng_state()
        table,diagnostics=integrated_gradients(model,[1.,2.,3.],['A','B','C'],target_scale=2)
        values=table.set_index('feature').integrated_gradients
        np.testing.assert_allclose(values.loc[['A','B','C']],[4,-4,18],atol=1e-5)
        self.assertLess(abs(diagnostics['completeness_residual']),1e-5)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))

    def test_invalid_pathway_input(self):
        with self.assertRaises(ValueError):
            compare_pathway_scores(b'gene,A\nG,1',b'x\tdesc\tG')
