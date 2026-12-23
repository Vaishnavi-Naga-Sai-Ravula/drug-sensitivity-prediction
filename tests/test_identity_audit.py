import unittest
import pandas as pd
from pathdsp.identity_audit import exact_model_links,audit_membership,globally_grouped_splits

class IdentityAuditTests(unittest.TestCase):
    def test_new_partitions_keep_linked_cells_together_across_sources(self):
        from types import SimpleNamespace
        bundles={
            'GDSC':SimpleNamespace(meta=pd.DataFrame({'cell':[f'SIDM{i}' for i in range(50)]})),
            'CCLE':SimpleNamespace(meta=pd.DataFrame({'cell':[f'ACH-{i}' for i in range(50)]})),
        }
        links={f'ACH-{i}':f'SIDM{i}' for i in range(50)}
        result=globally_grouped_splits(bundles,links,42)
        for role in ('train','valid','test'):
            self.assertEqual(result['GDSC'][role].tolist(),result['CCLE'][role].tolist())
        rows=[int(i) for role in result['GDSC'].values() for i in role]
        self.assertEqual(sorted(rows),list(range(50)))

    def test_ambiguous_links_are_not_invented(self):
        frame=pd.DataFrame({'ModelID':['ACH-1','ACH-2','ACH-3','ACH-3','ACH-4','ACH-5'],
                            'SangerModelID':['SIDM1','SIDM1','SIDM3','SIDM4','SIDM5',None]})
        self.assertEqual(exact_model_links(frame),{'ACH-4':'SIDM5'})

    def test_other_source_training_and_selection_exposure_are_flagged(self):
        frame=pd.DataFrame([
            ('GDSC','SIDM1','train'),('CCLE','ACH-1','test'),
            ('GDSC','SIDM2','valid'),('CCLE','ACH-2','test'),
            ('GDSC','SIDM3','test'),('CCLE','ACH-3','test'),
            ('CCLE','ACH-4','test'),('CCLE','ACH-5','test')],
            columns=['dataset','cell','model_split'])
        result=audit_membership(frame,{'ACH-1':'SIDM1','ACH-2':'SIDM2','ACH-3':'SIDM3','ACH-4':'SIDM4'})
        result=result[result.dataset.eq('CCLE')].set_index('cell').identity_audit_status
        self.assertEqual(result['ACH-1'],'other-source development exposure')
        self.assertEqual(result['ACH-2'],'other-source development exposure')
        self.assertEqual(result['ACH-3'],'mapped counterpart also test')
        self.assertEqual(result['ACH-4'],'mapped counterpart absent from candidate membership')
        self.assertEqual(result['ACH-5'],'unresolved identity')
