import unittest
from simulation_clock import SimulationClock

class ClockTests(unittest.TestCase):
 def test_advance_pause_and_reset(self):
  c=SimulationClock(2); c.advance(3); self.assertEqual((c.sim_time,c.s_star_years),(3,6)); c.paused=True; c.advance(2); self.assertEqual(c.s_star_years,6); c.reset(); self.assertEqual((c.sim_time,c.s_star_years),(0,0))
 def test_mission_override(self):
  c=SimulationClock(); c.set_mission_time(sim_time=4,s_star_years=9); self.assertEqual((c.sim_time,c.s_star_years),(4,9))
if __name__ == "__main__": unittest.main()
