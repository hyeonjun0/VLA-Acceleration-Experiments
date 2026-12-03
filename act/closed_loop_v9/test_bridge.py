import unittest
import numpy as np
from chunk_plant import bridge_reference
from chunk_planner import entry_acceleration_jump


class BridgeTests(unittest.TestCase):
    def test_bridge_is_not_used_for_contact_loss_or_later_acceleration(self):
        decision = dict(
            tick=100,
            trials=[dict(h=0.05, violations={"joint_acceleration": -0.2})],
            preview_audit=[dict(h=0.05, factor=1.0, end_tick=101)],
        )
        self.assertTrue(entry_acceleration_jump(decision))
        decision["preview_audit"][0]["end_tick"] = 110
        self.assertFalse(entry_acceleration_jump(decision))
        decision["preview_audit"][0]["end_tick"] = 101
        decision["trials"][0]["violations"] = {"contact_entry_speed": -0.2}
        self.assertFalse(entry_acceleration_jump(decision))

    def test_start_velocity_is_not_scaled_twice(self):
        start = {
            "right": dict(goal_pos=np.array([1.0, 2.0, 3.0]), goal_ori=np.eye(3)),
            "base": dict(goal_qvel=np.array([0.2, 0.1, 0.0])),
        }
        target = {
            "right": dict(goal_pos=np.array([2.0, 3.0, 4.0]), goal_ori=np.eye(3)),
            "base": dict(goal_qvel=np.array([0.1, 0.3, 0.0])),
        }
        for rate in [0.25, 1.0, 1.5]:
            got = bridge_reference(start, target, 0.0, rate)
            np.testing.assert_array_equal(got["right"]["goal_pos"], start["right"]["goal_pos"])
            np.testing.assert_array_equal(got["base"]["goal_qvel"], start["base"]["goal_qvel"])
            end = bridge_reference(start, target, 1.0, rate)
            np.testing.assert_array_equal(end["right"]["goal_pos"], target["right"]["goal_pos"])
            np.testing.assert_allclose(end["base"]["goal_qvel"], target["base"]["goal_qvel"] * rate)


if __name__ == "__main__":
    unittest.main()
