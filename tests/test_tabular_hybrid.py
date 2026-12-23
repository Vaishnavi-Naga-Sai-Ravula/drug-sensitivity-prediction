import unittest
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scripts.run_tabular_hybrid import fitting_offsets,convex_weight,align_source_predictions


class TabularHybridTests(unittest.TestCase):
    def test_offsets_exclude_nonfitting_targets(self):
        meta=pd.DataFrame({'drug':['A','A','B','C']})
        first=fitting_offsets(meta,np.array([1.,2.,3.,4.]),np.array([0,2]))
        second=fitting_offsets(meta,np.array([1.,200.,3.,400.]),np.array([0,2]))
        np.testing.assert_array_equal(first,second)
        self.assertEqual(first[3],2.)

    def test_prediction_alignment_uses_pairs_not_row_position(self):
        original=pd.DataFrame({'drug':['B','A'],'cell':['C2','C1'],'candidate':[2.,1.]})
        meta=pd.DataFrame({'drug':['A','B'],'cell':['C1','C2']})
        np.testing.assert_array_equal(align_source_predictions(original,meta).candidate,[1.,2.])
        with self.assertRaisesRegex(ValueError,'membership'):
            align_source_predictions(original,meta.assign(cell=['wrong','C2']))
        self.assertEqual(convex_weight(np.array([1.,2.]),np.array([0.,0.]),np.array([1.,2.])),1.)

    def test_both_losses_fit_numeric_and_categorical_inputs_on_cpu(self):
        rng=np.random.default_rng(4)
        X=pd.DataFrame({'feature':rng.normal(size=80),'DrugID':[f'D{i%4}' for i in range(80)],'CellID':[f'C{i%10}' for i in range(80)]})
        y=X.feature.to_numpy()+np.arange(80)%4
        for loss in ['RMSE','MAE']:
            model=CatBoostRegressor(iterations=3,depth=3,loss_function=loss,eval_metric='RMSE',thread_count=2,allow_writing_files=False,verbose=False)
            model.fit(X.iloc[:60],y[:60],cat_features=['DrugID','CellID'],eval_set=(X.iloc[60:],y[60:]))
            self.assertTrue(np.isfinite(model.predict(X)).all())


if __name__=='__main__':unittest.main()
