import unittest
from timebase import Clocks, trajectory_value


class TimebaseTests(unittest.TestCase):
    def test_inference_times_identical_for_every_rate(self):
        for hz in [10, 15, 16.7, 25, 30, 50, 60]:
            clock = Clocks(hz)
            inference = [tick for tick in range(2500) if clock.events(tick)[0]]
            self.assertEqual(inference, list(range(0, 2500, 250)))

    def test_update_counts_and_bounded_quantization(self):
        for hz in [10, 15, 16.7, 25, 30, 50, 60]:
            clock = Clocks(hz)
            updates = [tick for tick in range(2500) if clock.events(tick)[1]]
            self.assertEqual(len(updates), round(hz * 10))
            for i, tick in enumerate(updates):
                self.assertLessEqual(tick / 250, i / hz + 1e-12)
                self.assertLess(i / hz - tick / 250, 1 / 250 + 1e-12)

    def test_replan_does_not_insert_an_extra_control_update(self):
        clock = Clocks(16.7)
        events = [clock.events(t) for t in range(251)]
        self.assertEqual(events[250], (True, False))

    def test_linear_motion_keeps_physical_speed(self):
        actions = [[i / 30] * 14 for i in range(50)]
        for hz in [10, 15, 16.7, 25, 30, 50, 60]:
            clock = Clocks(hz)
            for tick in range(250):
                _, update = clock.events(tick)
                if update:
                    target = trajectory_value(actions, tick / 250)
                    self.assertAlmostEqual(target[0], tick / 250)

    def test_no_silent_extrapolation(self):
        actions = [[i] * 14 for i in range(50)]
        self.assertEqual(trajectory_value(actions, 49 / 30), [49.0] * 14)
        for time in [-0.1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                trajectory_value(actions, time)

    def test_clock_cannot_skip_or_repeat_physics_ticks(self):
        clock = Clocks(25)
        with self.assertRaises(ValueError):
            clock.events(1)
        clock.events(0)
        with self.assertRaises(ValueError):
            clock.events(0)


if __name__ == "__main__":
    unittest.main()
