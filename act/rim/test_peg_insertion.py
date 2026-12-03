# =============================================================================
# Module: robust_scheduling.test_peg_insertion
# Purpose: Protect fixed-path timing and force-independent insertion scoring
# =============================================================================
import unittest
import numpy as np
from peg_insertion import FACTORS, protocol, ticks_for, success_samples, stable_at


class InsertionTests(unittest.TestCase):
    """Check paired timing and physical completion boundaries without graphics or cache data."""

    def test_positive_duration_and_exact_budget(self):
        """
        Preserve every waypoint under all predeclared speed conditions.

        Parameters:
            None.
        Returns:
            None; checks target coverage, integer budget and invalid durations.
        """
        for factor in FACTORS:
            ticks = ticks_for(factor)
            self.assertEqual(len(ticks), 45)
            self.assertTrue(np.all(ticks > 0))
            self.assertEqual(ticks.sum(), round(1500 * factor))
        with self.assertRaises(ValueError):
            ticks_for(0.001)

    def test_gate_requires_depth_alignment_and_rest(self):
        """
        Reject shallow, misaligned and moving insertions while ignoring force magnitude.

        Parameters:
            None.
        Returns:
            None; checks independent geometric failures and force invariance.
        """
        spec = protocol()["success"]
        values = np.zeros((5, 23))
        values[:, :4] = [0.03, 0.001, 1.0, 0.001]
        values[1, 0] = 0.027
        values[2, 1] = 0.002
        values[3, 2] = 3.0
        values[4, 3] = 0.006
        np.testing.assert_array_equal(
            success_samples(values, spec), [True, False, False, False, False]
        )
        values[0, 4:] = 1e6
        self.assertTrue(success_samples(values, spec)[0])

    def test_continuous_stability_requires_elapsed_intervals(self):
        """
        Prevent an instantaneous endpoint from counting as100ms of stable insertion.

        Parameters:
            None.
        Returns:
            None; checks both boundaries and interruptions within the hold window.
        """
        good = np.ones(80, dtype=bool)
        self.assertFalse(stable_at(good, 49))
        self.assertTrue(stable_at(good, 50))
        good[10] = False
        self.assertFalse(stable_at(good, 60))
        self.assertTrue(stable_at(good, 61))


if __name__ == "__main__":
    unittest.main()
