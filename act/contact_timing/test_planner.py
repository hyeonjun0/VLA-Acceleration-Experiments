import unittest
import numpy as np
from planner import violations


class ForceConstraints(unittest.TestCase):
    def setUp(self):
        self.cal = dict(
            joint_ranges=[[-3, 3]] * 7,
            position_tolerance=1e-4,
            velocity_caps=[2] * 7,
            acceleration_caps=[20] * 7,
            torque_caps=[80] * 7,
            v_free=1.0,
            v_touch=0.15,
            braking_accel=1.0,
            approach_margin=0.01,
            latency_s=0.004,
            fmin=2.0,
            fmax=30.0,
            establish_timeout_ticks=250,
        )
        self.row = dict(
            arm_q=np.zeros(7),
            arm_v=np.zeros(7),
            arm_a=np.zeros(7),
            actuator=np.zeros(7),
            speed=0.1,
            distance=0.1,
            force_required=False,
            release_phase=False,
            finger_usable=np.ones(2, bool),
            pair_associated=np.ones(2, bool),
            finger_lo=np.zeros(2),
            finger_hi=np.ones(2) * 2,
            establish_age=0,
        )

    def test_no_positive_force_required_at_initial_contact(self):
        self.assertFalse(violations([self.row], self.cal, True, True))
        self.row["force_required"] = True
        self.assertIn("force_lower", violations([self.row], self.cal, True, True))

    def test_one_finger_load_cannot_replace_two_finger_grasp(self):
        self.row.update(
            force_required=True, finger_lo=np.array([20.0, 0.0]), finger_hi=np.array([22.0, 2.0])
        )
        self.assertIn("force_lower", violations([self.row], self.cal, False, True))

    def test_other_fixture_force_is_not_object_grasp(self):
        self.row.update(
            force_required=True,
            finger_lo=np.array([10.0, 10.0]),
            finger_hi=np.array([12.0, 12.0]),
            pair_associated=np.array([False, True]),
        )
        self.assertIn(
            "force_unobservable_or_wrong_pair", violations([self.row], self.cal, False, True)
        )

    def test_establishment_timeout_does_not_hold_forever(self):
        self.row["establish_age"] = 251
        self.assertIn("establishment_timeout", violations([self.row], self.cal, False, True))

    def test_stable_contact_can_move_faster_than_touch_cap(self):
        self.row.update(
            force_required=True,
            finger_lo=np.array([10.0, 10.0]),
            finger_hi=np.array([12.0, 12.0]),
            speed=0.3,
            distance=0.0,
        )
        self.assertFalse(violations([self.row], self.cal, True, True))
        self.row["force_required"] = False
        self.assertIn("approach_or_touch_speed", violations([self.row], self.cal, True, False))


if __name__ == "__main__":
    unittest.main()
