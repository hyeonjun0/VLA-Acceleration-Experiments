import unittest
from refresh_schedule import next_deadline, refresh_allowed


class RefreshScheduleTests(unittest.TestCase):
    def test_fractional_command_period_boundaries(self):
        for tick, expected in [
            (0, 134),
            (133, 134),
            (134, 267),
            (266, 267),
            (267, 400),
            (5031, 5067),
            (5067, 5200),
        ]:
            self.assertEqual(next_deadline(tick, 8, 30), expected)

    def test_early_inference_does_not_shift_regular_deadline(self):
        self.assertEqual(next_deadline(4934, 8, 30), next_deadline(5031, 8, 30))

    def test_no_inference_retry_at_same_state_or_same_period(self):
        self.assertTrue(refresh_allowed(5031, 4934, 5067, set(), 30))
        self.assertFalse(refresh_allowed(5031, 5031, 5067, set(), 30))
        self.assertFalse(refresh_allowed(5031, 4934, 5067, {5067}, 30))
        self.assertFalse(refresh_allowed(5067, 4934, 5067, set(), 30))


if __name__ == "__main__":
    unittest.main()
