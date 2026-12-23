from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import gseapy
from scripts.rebuild_expression_features import parse_measurement,read_expression


class ExpressionRebuildTests(unittest.TestCase):
    def test_measured_median_and_missing_data_are_not_fabricated(self):
        self.assertEqual(parse_measurement('1,2,3,4,5'),3.)
        self.assertEqual(parse_measurement('0,0,0,0,0'),0.)
        for value in ['', 'NaN','1,3,2,4,5','-1']:
            with self.assertRaises(ValueError):parse_measurement(value)

    def test_cell_and_gene_aggregation_preserve_only_measured_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'raw.tsv'
            pd.DataFrame({'Gene Name':['A','A','B'],'g1':['1,1,1,1,1','3,3,3,3,3','7,7,7,7,7']}).to_csv(path,sep='\t',index=False)
            expression=read_expression(path,pd.DataFrame({'group_id':['g1'],'cell':['C1']}),['C1','C2'])
            self.assertEqual(expression.columns.tolist(),['C1'])
            self.assertAlmostEqual(expression.loc['A','C1'],1.5)
            self.assertAlmostEqual(expression.loc['B','C1'],3.)

    def test_small_pathway_filter_can_be_reproduced_and_disabled(self):
        expression=pd.DataFrame(np.random.default_rng(5).uniform(0,10,size=(50,3)),index=[f'G{i}' for i in range(50)],columns=['C1','C2','C3'])
        sets={'SMALL':['G1','G2','G3'],'LARGE':[f'G{i}' for i in range(5,30)]}
        first=gseapy.ssgsea(data=expression,gene_sets=sets,min_size=1,max_size=2000,permutation_num=0,threads=2,outdir=None,seed=42)
        second=gseapy.ssgsea(data=expression,gene_sets=sets,min_size=15,max_size=2000,permutation_num=0,threads=2,outdir=None,seed=42)
        self.assertIn('SMALL',set(first.res2d.Term))
        self.assertNotIn('SMALL',set(second.res2d.Term))
        self.assertTrue(np.isfinite(first.res2d.NES.astype(float)).all())


if __name__=='__main__':unittest.main()
