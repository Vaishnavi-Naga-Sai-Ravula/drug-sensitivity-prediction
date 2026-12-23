import unittest
import numpy as np
import torch
from scripts.dropout_experiment import partition, network


class DropoutExperimentTests(unittest.TestCase):
    def test_grouped_partitions_exclude_groups_in_both_stages(self):
        groups=np.repeat(np.arange(30),4)
        fit,valid,test=partition(len(groups),groups,42)
        self.assertEqual(len(set(fit)|set(valid)|set(test)),len(groups))
        for a,b in ((fit,valid),(fit,test),(valid,test)):
            self.assertFalse(set(groups[a]) & set(groups[b]))

    def test_rates_keep_initial_weights_and_eval_predictions_identical(self):
        torch.manual_seed(7); a=network(5,.1).eval()
        torch.manual_seed(7); b=network(5,.2).eval()
        for x,y in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(x,y))
        x=torch.ones((3,5))
        self.assertTrue(torch.equal(a(x),b(x)))
        self.assertEqual([m.p for m in b.modules() if isinstance(m,torch.nn.Dropout)],[.2]*4)


if __name__=='__main__': unittest.main()
