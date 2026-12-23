import unittest
import numpy as np
import pandas as pd
from pathdsp.error_landscape import error_landscape

class LandscapeTests(unittest.TestCase):
    def test_saved_values_and_themes_are_preserved_without_mutation(self):
        frame=pd.DataFrame({'actual_neglog10_ic50':[0.,1.,2.],
                            'predicted_neglog10_ic50':[.2,.8,2.],
                            'drug':['a','b','c'],'cell':['x','x','y']})
        original=frame.copy(deep=True)
        light=error_landscape(frame);dark=error_landscape(frame,True)
        np.testing.assert_allclose(light.data[0].z,[.2,.2,0])
        np.testing.assert_array_equal(light.data[0].x,dark.data[0].x)
        self.assertNotEqual(light.layout.paper_bgcolor,dark.layout.paper_bgcolor)
        pd.testing.assert_frame_equal(frame,original)
        first=error_landscape(frame,max_points=2);again=error_landscape(frame,max_points=2)
        np.testing.assert_array_equal(first.data[0].x,again.data[0].x)
