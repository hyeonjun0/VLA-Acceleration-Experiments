# =============================================================================
# Module: robust_scheduling.test_robocasa_timing
# Purpose: Verify positive duration and one-decode-per-command adapter contracts
# =============================================================================
import unittest
from types import SimpleNamespace
import numpy as np
from robocasa_timing import (
    duration_ticks,
    GoalReplay,
    canonical_scene_xml,
    balanced_holds,
    protected_uniform_holds,
)


class TimingTests(unittest.TestCase):
    def test_positive_integer_holds(self):
        """
        Check rounding and rejection of invalid command durations.

        Parameters:
            None.
        Returns:
            None.
        """
        self.assertEqual(duration_ticks(25, 1.0), 25)
        self.assertEqual(duration_ticks(25, 0.5), 13)
        self.assertEqual(duration_ticks(25, 0.0001), 1)
        for factor in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                duration_ticks(25, factor)

    def test_decoder_runs_once_and_goals_are_frozen(self):
        """
        Verify native bookkeeping runs once while achieved-state deltas are replaced.

        Parameters:
            None.
        Returns:
            None.
        """
        controller = SimpleNamespace(goal_pos=np.zeros(3))
        calls = []

        def decode(action):
            """
            Model a native decoder whose achieved state differs during replay.

            Parameters:
                action: Relative command.
            Returns:
                None.
            """
            calls.append(np.asarray(action).copy())
            controller.goal_pos = np.ones(3) * 99

        composite = SimpleNamespace(set_goal=decode)
        native = SimpleNamespace(
            robots=[
                SimpleNamespace(
                    part_controllers={"right": controller}, composite_controller=composite
                )
            ]
        )
        adapter = GoalReplay(native)
        adapter.current = {"right": {"goal_pos": [1, 2, 3]}}
        composite.set_goal(np.zeros(3))
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(controller.goal_pos, [1, 2, 3])
        controller.goal_pos[0] = 999
        self.assertEqual(adapter.current["right"]["goal_pos"], [1, 2, 3])
        adapter.hold_existing_goal = True
        composite.set_goal(np.ones(3))
        self.assertEqual(len(calls), 1)
        adapter.close()
        self.assertIs(composite.set_goal, decode)

    def test_reject_unsupported_interpolation(self):
        """
        Prevent silently replaying incomplete interpolator state.

        Parameters:
            None.
        Returns:
            None.
        """
        controller = SimpleNamespace(interpolator_pos=object())
        native = SimpleNamespace(
            robots=[
                SimpleNamespace(
                    part_controllers={"right": controller},
                    composite_controller=SimpleNamespace(set_goal=None),
                )
            ]
        )
        with self.assertRaises(ValueError):
            GoalReplay(native)

    def test_uniform_budget_is_exact(self):
        """
        Verify matched-time schedules cannot gain or lose physics ticks.

        Parameters:
            None.
        Returns:
            None.
        """
        holds = balanced_holds(179, 2999)
        self.assertEqual(sum(holds), 2999)
        self.assertEqual(len(holds), 179)
        self.assertLessEqual(max(holds) - min(holds), 1)
        self.assertGreater(min(holds), 0)
        with self.assertRaises(ValueError):
            balanced_holds(10, 9)

    def test_xml_normalization_preserves_physics_changes(self):
        """
        Accept redundant OBJ MIME metadata while rejecting physical edits.

        Parameters:
            None.
        Returns:
            None.
        """
        a = '<mujoco><asset><mesh file="part.obj" scale="1 1 1"/></asset></mujoco>'
        b = a.replace("file=", 'content_type="model/obj" file=')
        self.assertEqual(canonical_scene_xml(a), canonical_scene_xml(b))
        self.assertNotEqual(
            canonical_scene_xml(a), canonical_scene_xml(a.replace("1 1 1", "2 1 1"))
        )

    def test_protected_budget_preserves_events(self):
        """
        Match total time without weakening endpoint and gripper event holds.

        Parameters:
            None.
        Returns:
            None.
        """
        holds = protected_uniform_holds(10, 180, {3, 9}, 25)
        self.assertEqual(sum(holds), 180)
        self.assertEqual(holds[3], 25)
        self.assertEqual(holds[9], 25)
        free = [duration for index, duration in enumerate(holds) if index not in {3, 9}]
        self.assertLessEqual(max(free) - min(free), 1)
        with self.assertRaises(ValueError):
            protected_uniform_holds(10, 50, {3, 9}, 25)


if __name__ == "__main__":
    unittest.main()
