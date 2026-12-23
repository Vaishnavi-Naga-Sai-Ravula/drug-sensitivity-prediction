import unittest
import numpy as np
from pathdsp.project_scope import future_scope_table,paper_coverage_table
from scripts.validate_repeated_fnn import partitions

class ProjectScopeTests(unittest.TestCase):
    def test_fifty_fold_plan_has_disjoint_roles_and_one_test_assignment_per_repeat(self):
        plans=list(partitions(100,10,5,42));self.assertEqual(len(plans),50)
        for repeat in range(5):
            tests=[]
            for r,f,fit,tune,test in plans:
                if r!=repeat:continue
                self.assertFalse(set(fit)&set(tune));self.assertFalse(set(fit)&set(test));self.assertFalse(set(tune)&set(test))
                self.assertEqual(set(fit)|set(tune)|set(test),set(range(100)))
                tests.extend(test.tolist())
            self.assertEqual(sorted(tests),list(range(100)))
        again=list(partitions(100,10,5,42))
        np.testing.assert_array_equal(plans[0][-1],again[0][-1])

    def test_future_scope_does_not_claim_unimplemented_clinical_features(self):
        future=future_scope_table().to_string(index=False)
        self.assertIn('Proposed',future);self.assertIn('clinical validation',future)
        self.assertIn('out-of-fold',future);self.assertIn('not a serving model',future)
        coverage=paper_coverage_table().set_index('Paper component')
        self.assertEqual(coverage.loc['Repeated tenfold CV','Status'],'Not completed')
        self.assertEqual(coverage.loc['Raw feature generation','Status'],'Not fully reproduced')
