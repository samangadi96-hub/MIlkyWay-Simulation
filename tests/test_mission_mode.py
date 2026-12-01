import unittest
from mission_mode import MissionController

class MissionModeTests(unittest.TestCase):
 def test_controls_and_interpolation(self):
  c=MissionController(); c.start_mission("s2"); c.update(45); self.assertAlmostEqual(c.sim_years,8.025); self.assertEqual(c.get_current_caption().title,"PERIAPSIS"); self.assertIsNotNone(c.apply_camera()); c.pause_mission(); c.update(1); self.assertEqual(c.time,45); c.skip_forward(); self.assertEqual(c.time,50); c.restart_mission(); self.assertEqual(c.time,0)
 def test_invalid_id(self):
  with self.assertRaises(KeyError): MissionController().start_mission("none")
if __name__ == "__main__": unittest.main()
