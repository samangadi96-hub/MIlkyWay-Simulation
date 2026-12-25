import unittest
from mission_mode import Caption, Keyframe, Mission, MissionController, VisualCue


class MissionModeTests(unittest.TestCase):
    def test_controls_and_interpolation(self):
        c = MissionController()
        self.assertFalse(c.active)
        c.start_mission("s2")
        self.assertTrue(c.active)
        c.update(45)
        self.assertAlmostEqual(c.sim_years, 8.025)
        self.assertEqual(c.get_current_caption().title, "PERIAPSIS")
        self.assertIsNotNone(c.apply_camera())
        c.pause_mission()
        c.update(1)
        self.assertEqual(c.time, 45)
        c.skip_forward()
        self.assertEqual(c.time, 50)
        c.restart_mission()
        self.assertEqual(c.time, 0)
        c.stop_mission()
        self.assertFalse(c.active)

    def test_sgr_a_mission_and_finish(self):
        c = MissionController()
        c.start_mission("sgr_a")
        self.assertEqual(c.mission.duration, 52.0)
        self.assertFalse(c.mission.follow_s2)
        self.assertEqual(c.apply_target(), (0.0, 0.0, 0.0))
        c.update(52.0)
        self.assertTrue(c.is_finished())

    def test_lensing_mission_choreography_and_visual_cues(self):
        c = MissionController()
        c.start_mission("lensing")
        self.assertEqual(c.mission.duration, 55.0)
        self.assertFalse(c.mission.follow_s2)
        v0 = c.get_visual_state()
        self.assertAlmostEqual(v0["u_lensingMissionWeight"], 0.0)
        self.assertAlmostEqual(v0["u_diskIntensityScale"], 0.45)

        c.seek_mission(22.0)
        v22 = c.get_visual_state()
        self.assertAlmostEqual(v22["u_lensingMissionWeight"], 1.0)
        self.assertAlmostEqual(v22["u_diskIntensityScale"], 0.15)
        self.assertEqual(c.get_current_caption().title, "THE EINSTEIN RING")
        _, _, d22 = c.apply_camera()
        self.assertAlmostEqual(d22, 1.65)

        c.seek_mission(44.0)
        v44 = c.get_visual_state()
        self.assertAlmostEqual(v44["u_diskIntensityScale"], 1.0)
        self.assertEqual(c.get_current_caption().title, "GRAVITATIONAL MAGNIFICATION")

        c.seek_mission(55.0)
        v55 = c.get_visual_state()
        self.assertAlmostEqual(v55["u_lensingMissionWeight"], 0.0)
        self.assertTrue(c.is_finished())

    def test_horizon_mission_choreography_and_visual_cues(self):
        c = MissionController()
        c.start_mission("horizon")
        self.assertEqual(c.mission.duration, 50.0)
        self.assertFalse(c.mission.follow_s2)
        v0 = c.get_visual_state()
        self.assertAlmostEqual(v0["u_horizonMissionWeight"], 0.0)
        self.assertAlmostEqual(v0["u_horizonGuideWeight"], 0.0)

        c.seek_mission(25.0)
        v25 = c.get_visual_state()
        self.assertAlmostEqual(v25["u_horizonMissionWeight"], 1.0)
        self.assertAlmostEqual(v25["u_horizonGuideWeight"], 1.0)
        self.assertEqual(c.get_current_caption().title, "PHOTON SPHERE & SHADOW")
        _, _, d25 = c.apply_camera()
        self.assertAlmostEqual(d25, 0.30)

        c.seek_mission(38.0)
        _, _, d38 = c.apply_camera()
        self.assertAlmostEqual(d38, 0.24)
        self.assertEqual(c.get_current_caption().title, "GRAVITATIONAL REDSHIFT")

        c.seek_mission(50.0)
        v50 = c.get_visual_state()
        self.assertAlmostEqual(v50["u_horizonMissionWeight"], 0.0)
        self.assertAlmostEqual(v50["u_horizonGuideWeight"], 0.0)
        self.assertTrue(c.is_finished())

    def test_target_and_visual_cues(self):
        m = Mission(
            "custom",
            "CUSTOM",
            "Custom test mission",
            10.0,
            0.0,
            (
                Keyframe(0.0, 0.0, 1.0, 10.0, (0.0, 0.0, 0.0)),
                Keyframe(10.0, 1.0, 1.0, 20.0, (2.0, 4.0, -6.0)),
            ),
            (Caption(0.0, 10.0, "T", "Body"),),
            visual_cues=(
                VisualCue(0.0, {"u_dustOpacity": 1.0, "u_exposure": 1.0}),
                VisualCue(10.0, {"u_dustOpacity": 2.0, "u_exposure": 1.4}),
            ),
        )
        c = MissionController((m,))
        c.start_mission("custom")
        c.update(5.0)
        self.assertEqual(c.apply_target(), (1.0, 2.0, -3.0))
        vis = c.get_visual_state()
        self.assertAlmostEqual(vis["u_dustOpacity"], 1.5)
        self.assertAlmostEqual(vis["u_exposure"], 1.2)

    def test_invalid_id(self):
        with self.assertRaises(KeyError):
            MissionController().start_mission("none")


if __name__ == "__main__":
    unittest.main()
