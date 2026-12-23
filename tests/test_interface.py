import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from pathdsp.interface import search_options, searchable_catalogue_options, resolve_catalogue_pair
from pathdsp.data import DatasetBundle, CrossSourceDatasetView

def workspace_app():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120)
    app.session_state['intro_finished']=True
    return app.run()

class SearchTests(unittest.TestCase):
    def test_partial_case_insensitive_and_no_invented_ids(self):
        self.assertEqual(search_options(['Drug-B', 'drug-A', 'Other'], ' DRUG '), ['drug-A', 'Drug-B'])
        self.assertEqual(search_options(['A549'], 'unknown'), [])

    def test_catalogue_search_shows_unique_names_without_source_labels(self):
        catalogues={
            'GDSC':SimpleNamespace(drug_ids=['5-Fluorouracil'],cell_ids=['SIDM00003']),
            'CCLE':SimpleNamespace(drug_ids=['5-Fluorouracil','Other'],cell_ids=['ACH-000001']),
        }
        drugs=searchable_catalogue_options(catalogues,'5','drug')
        self.assertEqual(drugs,['5-Fluorouracil'])
        self.assertEqual(searchable_catalogue_options(catalogues,'14Cols','cell'),[])
        self.assertEqual(searchable_catalogue_options(catalogues,'ach','cell'),['ACH-000001'])

    def test_name_only_pair_resolution_preserves_gdsc_priority_and_ccle_fallback(self):
        def bundle(name, drugs, cells, drug_values, cell_values):
            return DatasetBundle(
                name=name, X=None, y=np.empty(0), meta=pd.DataFrame(columns=['drug','cell','dataset']),
                feature_names=['CHEM__1','EXP__1'], feature_groups={'CHEM':[0],'EXP':[1]},
                drug_features=np.asarray(drug_values,dtype=np.float32), cell_features=np.asarray(cell_values,dtype=np.float32),
                drug_ids=drugs, cell_ids=cells,
                drug_index={value.casefold():i for i,value in enumerate(drugs)},
                cell_index={value.casefold():i for i,value in enumerate(cells)},
                response=pd.DataFrame(np.nan,index=drugs,columns=cells),
            )
        gdsc=bundle('GDSC',['Shared drug','GDSC-only drug'],['Shared cell'],[[1],[2]],[[10]])
        ccle=bundle('CCLE',['Shared drug','CCLE-only drug'],['Shared cell','CCLE-only cell'],[[1],[3]],[[20],[30]])
        catalogues={'GDSC':gdsc,'CCLE':ccle}
        self.assertEqual(resolve_catalogue_pair(catalogues,'Shared drug','Shared cell'),('GDSC',gdsc))
        self.assertEqual(resolve_catalogue_pair(catalogues,'CCLE-only drug','CCLE-only cell'),('CCLE',ccle))
        source, view=resolve_catalogue_pair(catalogues,'GDSC-only drug','CCLE-only cell')
        self.assertEqual(source,'CCLE')
        self.assertIsInstance(view,CrossSourceDatasetView)
        np.testing.assert_array_equal(view.pair_features('GDSC-only drug','CCLE-only cell'),[2,30])
        self.assertIsNone(view.observed_response('GDSC-only drug','CCLE-only cell'))

    def test_landing_navigation_and_search(self):
        app = workspace_app()
        app.selectbox(key="theme_choice").set_value("dark").run()
        self.assertFalse(app.exception)
        app.selectbox(key="theme_choice").set_value("light").run()
        next(b for b in app.button if b.label.startswith('Enter the prediction lab')).click().run()
        self.assertEqual(app.radio[0].value, 'Predict')
        self.assertEqual(len(app.radio), 1, 'Prediction has no separate GDSC/CCLE source switch.')
        drug_name, cell_name = '5-Fluorouracil', 'SIDM00003'
        drug = next(option for option in app.selectbox(key="predict_catalogue_drug").options if drug_name == str(option))
        cell = next(option for option in app.selectbox(key="predict_catalogue_cell").options if cell_name == str(option))
        self.assertTrue(any('17-AAG' == str(option) for option in app.selectbox(key="predict_catalogue_drug").options))
        self.assertFalse(any('·' in str(option) for option in app.selectbox(key="predict_catalogue_drug").options))
        app.text_input[0].set_value(drug_name.swapcase()).run()
        app.text_input[1].set_value(cell_name.swapcase()).run()
        self.assertIn(drug, app.selectbox(key="predict_catalogue_drug").options)
        self.assertIn(cell, app.selectbox(key="predict_catalogue_cell").options)
        app.selectbox(key="predict_catalogue_drug").set_value(drug)
        app.selectbox(key="predict_catalogue_cell").set_value(cell)
        next(button for button in app.button if button.label == 'Predict response').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('IC50 (μM assumed)' == metric.label for metric in app.metric))
        self.assertTrue(any('Relative IC50 Z-score' == metric.label for metric in app.metric))
        app.text_input[0].set_value('no-such-drug-xyz').run()
        predict_button=next(button for button in app.button if button.label == 'Predict response')
        self.assertTrue(predict_button.disabled)
        self.assertFalse(app.exception)
        app.text_input[0].set_value('').run()
        app.text_input[1].set_value('').run()

    def test_serving_mode_does_not_allow_retraining(self):
        from unittest.mock import patch
        with patch.dict('os.environ', {'PATHDSP_ENABLE_TRAINING':'1'}, clear=True):
            app = workspace_app()
            app.radio[0].set_value('Methods & deploy').run()
            training = next(button for button in app.button if 'Train model' in button.label)
            self.assertTrue(training.disabled)
            self.assertFalse(app.exception)

if __name__ == '__main__':
    unittest.main()

class ComparisonTests(unittest.TestCase):
    def test_comparison_persists_and_captures_complete_session_results(self):
        app=workspace_app()
        app.radio[0].set_value('Predict').run()
        choices=app.multiselect[0].options[:2]
        app.multiselect[0].set_value(choices).run()
        next(button for button in app.button if button.label=='Run matched-cell comparison').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['matched_comparison']['response']['results']),2)
        app.run()
        self.assertFalse(app.exception)
        snapshots=app.session_state['workspace_outputs']
        comparisons=[value for value in snapshots.values() if value['section']=='comparison']
        self.assertEqual(len(comparisons),1)
        self.assertEqual(len(comparisons[0]['tables']['drug_comparison']),2)
        table=comparisons[0]['tables']['drug_comparison']
        self.assertIn('cancer_subtype',table.columns)
        self.assertIn('predicted_relative_response',table.columns)
        self.assertIn('measured_relative_response',table.columns)
        self.assertTrue(table.loc[table.cross_source_features,'predicted_ic50_ratio_to_reference'].isna().all())
