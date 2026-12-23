import unittest
from pathdsp.gene_set_workflow import overrepresentation

class GeneSetWorkflowTests(unittest.TestCase):
    def test_overlap_probabilities_and_adjustment_are_real(self):
        table,provenance=overrepresentation('A\nB','A\nB\nC\nD',b'P1\tref\tA\tB\nP2\tref\tC\tD')
        self.assertEqual(table.iloc[0].overlap_symbols,'A; B')
        self.assertAlmostEqual(table.iloc[0].p_value,1/6)
        self.assertAlmostEqual(table.iloc[0].BH_adjusted_p,1/3)
        self.assertTrue(table.BH_adjusted_p.between(0,1).all())
        self.assertIn('not RWR/NetPEA',provenance['limitation'])
    def test_invalid_background_and_duplicate_pathways_are_rejected(self):
        for genes,background,gmt in [('A','B\nC',b'P\tx\tA'),('A','A',b'P\tx\tA'),('A','A\nB',b'P\tx\tA\nP\tx\tB')]:
            with self.assertRaises(ValueError):overrepresentation(genes,background,gmt)
