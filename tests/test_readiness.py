import unittest
from pathdsp.readiness import intended_use_status,relative_direction_agreement,research_applicability
class ReadinessTests(unittest.TestCase):
 def test_route_and_distribution_flags_do_not_imply_clinical_eligibility(self):
  for route in ('GDSC','CCLE'):
   for mixed in (True,False):
    result=research_applicability(route,mixed,True)
    self.assertFalse(result['patient_treatment_supported'])
    self.assertTrue(result['distribution_warning'])
    self.assertIn('Feature-distribution',result['applicability_flags'])
    if mixed:self.assertIn('mixed-source',result['research_use_category'])
 def test_boundaries_and_direction(self):
  self.assertFalse(intended_use_status()['clinical_use_validated'])
  self.assertFalse(intended_use_status()['production_capacity_proven'])
  for p,o in [(-.237,.278),(.278,-.237),(-4,3)]:
   self.assertTrue(relative_direction_agreement(p,o).startswith('Disagreement:'))
  self.assertIn('Not assessable',relative_direction_agreement(1,None))
  self.assertIn('Not assessable',relative_direction_agreement(float('nan'),1))
  self.assertIn('reference mean',relative_direction_agreement(0,1))
  self.assertIn('does not establish',relative_direction_agreement(1,2))
