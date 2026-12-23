import hashlib,json,unittest
from pathlib import Path
import pandas as pd
from pathdsp.cell_context import cell_annotation,build_annotations,relative_response_label
from pathdsp.glossary import glossary_table

class CellContextTests(unittest.TestCase):
    def test_packaged_annotations_match_provenance_and_omit_patient_fields(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'app_data/cell_annotations.csv'
        provenance=json.loads((root/'app_data/cell_annotations_provenance.json').read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),provenance['packaged_sha256'])
        table=pd.read_csv(path)
        self.assertEqual(len(table),797)
        self.assertNotIn('PatientID',table.columns)
        data=cell_annotation('ACH-000001')
        self.assertEqual(data['cancer_subtype'],'High-Grade Serous Ovarian Cancer')
        self.assertEqual(cell_annotation('not-a-cell')['cancer_type'],'Unavailable')

    def test_ambiguous_or_missing_metadata_never_invents_a_cancer(self):
        model=pd.DataFrame([
            ['ACH-1','SIDM1','A','Breast','Type A','Subtype A','A'],
            ['ACH-2','SIDM1','B','Pancreas','Type B','Subtype B','B']],
            columns=['ModelID','SangerModelID','CellLineName','OncotreeLineage','OncotreePrimaryDisease','OncotreeSubtype','OncotreeCode'])
        result=build_annotations(model,['SIDM1','SIDM2']).set_index('cell_id')
        self.assertEqual(result.loc['SIDM1','annotation_status'],'Conflicting source annotations')
        self.assertEqual(result.loc['SIDM1','cancer_type'],'Unavailable')
        self.assertEqual(result.loc['SIDM2','cancer_subtype'],'Unavailable')

    def test_labels_and_glossary_keep_research_scope(self):
        self.assertIn('Relatively sensitive',relative_response_label(-.1))
        self.assertIn('Relatively resistant',relative_response_label(.1))
        self.assertIn('mean',relative_response_label(0))
        self.assertIn('Unavailable',relative_response_label(None))
        glossary=glossary_table().set_index('Term')['Meaning in this project']
        self.assertIn('not a patient dose',glossary['IC50'])
        self.assertIn('not a clinical cutoff',glossary['Relative IC50 Z-score'])
        self.assertIn('not inferred',glossary['Lineage, disease type and subtype'])

    def test_report_section_contains_real_context_and_keyword_definitions(self):
        from pathdsp.workspace_report import section_content
        html=section_content({'context':{'cell':'ACH-000001'}})
        self.assertIn('High-Grade Serous Ovarian Cancer',html)
        self.assertIn('Model & glossary',html)
        self.assertIn('IC50',html)
        self.assertIn('patient dose',html)
        self.assertIn('Relative IC50 Z-score',html)
