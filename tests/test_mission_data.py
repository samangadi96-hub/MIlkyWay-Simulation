import unittest
from mission_data import MISSIONS

class MissionDataTests(unittest.TestCase):
 def test_program_has_eighteen_unique_missions(self):
  self.assertEqual(len(MISSIONS),18); self.assertEqual([m.number for m in MISSIONS],list(range(1,19))); self.assertEqual(len({m.id for m in MISSIONS}),18)
if __name__ == "__main__": unittest.main()
