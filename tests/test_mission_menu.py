import unittest
from mission_menu import MissionMenu

class MissionMenuTests(unittest.TestCase):
 def test_open_close_and_browse(self):
  m=MissionMenu(); self.assertTrue(m.show(False)); m.next(4); self.assertEqual(m.selected,1); m.previous(4); self.assertEqual(m.selected,0); self.assertFalse(m.close())
if __name__ == "__main__": unittest.main()
