import unittest
import numpy as np
import pandas as pd
from scripts.tune_uploaded_holdout import fitting_drug_reference, reference_values, blend_weight


class UploadedHoldoutTuningTests(unittest.TestCase):
    def test_reference_ignores_held_out_targets_and_has_unknown_fallback(self):
        meta = pd.DataFrame({'drug': ['A', 'A', 'B', 'B', 'C']})
        y = np.array([1., 3., 10., 12., 100.])
        ref, fallback = fitting_drug_reference(meta, y, np.array([0, 2]), shrinkage=1)
        changed = y.copy()
        changed[[1, 3, 4]] = -10000
        ref2, fallback2 = fitting_drug_reference(meta, changed, np.array([0, 2]), shrinkage=1)
        pd.testing.assert_series_equal(ref, ref2)
        self.assertEqual(fallback, fallback2)
        self.assertEqual(reference_values(meta, ref, fallback)[4], fallback)

    def test_blend_is_bounded_and_degenerate_predictions_are_safe(self):
        actual = np.array([0., 1., 2.])
        baseline = np.zeros(3)
        self.assertEqual(blend_weight(actual, baseline, actual), 1.)
        self.assertEqual(blend_weight(actual, baseline, -actual), 0.)
        self.assertEqual(blend_weight(actual, baseline, baseline), 0.)


if __name__ == '__main__':
    unittest.main()
