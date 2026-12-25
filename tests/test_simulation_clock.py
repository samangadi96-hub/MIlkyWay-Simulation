import unittest
from simulation_clock import SimulationClock

class ClockTests(unittest.TestCase):
    def test_advance_pause_and_reset(self):
        c = SimulationClock(2)
        c.advance(3)
        self.assertEqual((c.sim_time, c.s_star_years), (3, 6))
        c.paused = True
        c.advance(2)
        self.assertEqual(c.s_star_years, 6)
        c.reset()
        self.assertEqual((c.sim_time, c.s_star_years), (0, 0))

    def test_mission_override(self):
        c = SimulationClock()
        c.set_mission_time(sim_time=4, s_star_years=9)
        self.assertEqual((c.sim_time, c.s_star_years), (4, 9))

    def test_save_and_restore_state(self):
        c = SimulationClock()
        c.sim_time = 12.5
        c.s_star_years = 7.25
        c.speed = 4.0
        c.paused = True
        snap = c.save_state()

        c.sim_time = 99.0
        c.s_star_years = 16.0
        c.speed = 0.5
        c.paused = False

        c.restore_state(snap)
        self.assertEqual((c.sim_time, c.s_star_years, c.speed, c.paused), (12.5, 7.25, 4.0, True))

if __name__ == "__main__":
    unittest.main()
