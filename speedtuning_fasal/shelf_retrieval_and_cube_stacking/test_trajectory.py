"""Regression checks for the trajectory query and its stopping semantics."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from shelf_speed_policy import (
    DELTA_F,
    DELTA_G,
    DOMAIN_SIZE,
    SafetyScales,
    confidence_multiplier,
    one_step_speed,
)
from evaluate_shelf_retrieval import episode
from shelf_task import (
    HOLD_SCALE_M,
    HOLD_STEPS,
    HOLD_TARGET,
    LIFT_SUCCESS_Z,
    hold_sample_margin,
    hold_window_margin,
    phase_result,
)
from shelf_scene import FRONT
from trajectory import PHASES, Reference, make_references, predict_rollouts, select_query

LAYOUT = np.array([0.55, 0.18, 0.19, 1.0])


class PredictableModel:
    def __init__(self, stage):
        self.stage = stage

    def predict(self, x):
        # The first speed is carried forward; the only delayed hazard is at extraction.
        next_state = x[:, 5] if self.stage == 0 else x[:, 4]
        safety = 0.30 - x[:, 4] if self.stage == 3 else np.full(len(x), 0.20)
        return np.column_stack((next_state, safety)), np.full((len(x), 2), 0.001)


class TrajectoryTest(unittest.TestCase):
    def test_refined_speeds_use_their_own_safety_slopes(self):
        from retest_gp import CalibratedPhaseGP

        def linear_model(x):
            response = np.column_stack((2 * x[:, 4] * x[:, 5], x[:, 4] * x[:, 5]))
            return response, np.zeros_like(response)

        speeds = np.array([0.38, 0.28, 0.34, 0.38])
        model = SimpleNamespace(predict=linear_model)
        f, g = CalibratedPhaseGP.interval_slopes(
            model, LAYOUT, speeds, np.zeros(4), np.full(4, 0.01), 1.0, 1.0
        )
        np.testing.assert_allclose(f, 2 * speeds)
        np.testing.assert_allclose(g, speeds)

    def test_extra_hold_only_changes_the_training_observation(self):
        scene = SimpleNamespace(
            reset=Mock(),
            d=SimpleNamespace(xpos=np.zeros((2, 3))),
            can=1,
            palm=0,
            target_x=0.32,
            elapsed=1000,
        )
        models = [Mock() for _ in PHASES]

        def extra(scene, scale):
            scene.elapsed += HOLD_STEPS
            return -0.003

        stages = []
        kwargs = dict(planned_speeds=[0.4, 0.08, 0.4, 0.4], observe_after_success=True)
        with (
            patch(
                "evaluate_shelf_retrieval.execute",
                return_value=dict(status="ok", safety_margin=0.001, min_height_margin_m=0.03),
            ),
            patch("evaluate_shelf_retrieval.post_success_margin", side_effect=extra) as obs,
        ):
            row = episode(
                scene, LAYOUT, models, "train", 0, "planned", stages, None, update=True, **kwargs
            )
            self.assertEqual((row["success"], row["elapsed_s"]), (1, 2.0))
            self.assertEqual(stages[-1]["task_margin_m"], 0.001)
            self.assertEqual(models[-1].observe.call_args.args[1][1], -0.003)
            with self.assertRaises(ValueError):
                episode(scene, LAYOUT, models, "test", 0, "planned", [], None, **kwargs)
            self.assertEqual(obs.call_count, 1)

    def test_training_label_agrees_with_task_outcome(self):
        for stage, height, z, contacts, hold, status in [
            (0, 0.05, 1.055, 0, None, "ok"),
            (0, -0.001, 0.999, 0, None, "drop"),
            (1, 0.05, 1.055, 0, None, "missed_grasp"),
            (1, 0.05, 1.055, 1, None, "ok"),
            (2, 0.05, LIFT_SUCCESS_Z, 1, None, "ok"),
            (2, 0.05, LIFT_SUCCESS_Z - 0.001, 1, None, "lift_failed"),
            (2, 0.05, LIFT_SUCCESS_Z, 0, None, "lift_failed"),
            (3, 0.01, 1.12, 1, -0.001, "hold_failed"),
            (3, 0.01, 1.12, 1, 0.001, "ok"),
            (3, -0.001, 1.071, 0, -0.02, "drop"),
        ]:
            outcome, margin = phase_result(stage, height, z, contacts, hold)
            self.assertEqual(outcome, status)
            self.assertEqual(margin >= 0, status == "ok")

    def test_random_collection_uses_preselected_commands_and_same_deployment_rule(self):
        scene = SimpleNamespace(
            reset=Mock(),
            d=SimpleNamespace(xpos=np.zeros((2, 3))),
            can=1,
            palm=0,
            target_x=0.32,
            elapsed=0,
        )
        models = [Mock() for _ in PHASES]
        with (
            patch("evaluate_shelf_retrieval.select_query") as select,
            patch("evaluate_shelf_retrieval.execute", return_value=dict(status="ok", safety_margin=0.01)) as move,
        ):
            speeds = [0.16, 0.08, 0.28, 0.40]
            stages = []
            scales = SafetyScales(g_scale=2.0, hold_scale_m=0.04)
            episode(
                scene,
                LAYOUT,
                models,
                "random",
                0,
                "random_data",
                stages,
                None,
                update=True,
                planned_speeds=speeds,
                scales=scales,
            )
            select.assert_not_called()
            self.assertEqual([call.args[2] for call in move.call_args_list], speeds)
            for model, stage, call in zip(models, stages, move.call_args_list):
                model.observe.assert_called_once()
                self.assertEqual(call.kwargs["hold_scale_m"], 0.04)
                self.assertEqual(stage["task_margin_m"], 0.01)
                self.assertEqual(stage["safety_margin"], 0.02)
                self.assertEqual(model.observe.call_args.args[1][1], 0.02)
            select.return_value = dict(plan=[], layout=LAYOUT, objective="shortest_motion")
            result = episode(
                scene, LAYOUT, models, "test", 0, "random_data", [], None, evaluation_round=9
            )
            self.assertEqual(select.call_args.kwargs["evaluation_round"], 9)
            self.assertEqual(result["success"], 0)
            self.assertEqual(result["status"], "no_certified_trajectory")

    def test_hold_scale_applies_to_exit_hold_and_contact_observations(self):
        twist = np.zeros(6)
        for scale in (0.01, 0.04):
            sample = hold_sample_margin(HOLD_TARGET, FRONT - 0.005, 1, twist, scale)
            self.assertAlmostEqual(sample, 0.005 / scale)
            self.assertAlmostEqual(hold_window_margin([0.3] * HOLD_STEPS, scale), 0.3 * scale)
            self.assertEqual(hold_window_margin([], scale), -scale)
            self.assertEqual(phase_result(1, 0.05, 1.1, 0, None, scale), ("missed_grasp", -scale))

    def test_scale_domains(self):
        for field in ("g_scale", "hold_scale_m", "beta_f_scale", "beta_g_scale"):
            for invalid in (-1.0, np.nan, np.inf):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    SafetyScales(**{field: invalid})
        for field in ("g_scale", "hold_scale_m"):
            with self.assertRaises(ValueError):
                SafetyScales(**{field: 0.0})

    def test_continuous_hold_is_required(self):
        good = hold_sample_margin(HOLD_TARGET, FRONT - 0.05, 1, np.zeros(6))
        bad = hold_sample_margin(HOLD_TARGET, FRONT - 0.05, 0, np.zeros(6))
        self.assertGreater(good, 0)
        self.assertLess(bad, 0)
        almost = [good] * (HOLD_STEPS - 1)
        self.assertLess(hold_window_margin(almost), 0)
        self.assertLess(hold_window_margin(almost + [bad] + almost), 0)
        self.assertAlmostEqual(
            hold_window_margin(almost + [bad] + almost + [good]), good * HOLD_SCALE_M
        )

    def test_hold_requires_exit_target_and_speed_limits(self):
        stationary = np.zeros(6)
        self.assertLess(hold_sample_margin(HOLD_TARGET, FRONT, 1, stationary), 0)
        self.assertLess(
            hold_sample_margin(HOLD_TARGET + [0, 0.07, 0], FRONT - 0.05, 1, stationary), 0
        )
        for axis, limit in [(0, 0.015), (3, 0.25)]:
            twist = np.zeros(6)
            twist[axis] = limit
            self.assertLess(hold_sample_margin(HOLD_TARGET, FRONT - 0.05, 1, twist), 0)

    def test_terminal_constraint_changes_first_speed(self):
        models = [PredictableModel(k) for k in range(4)]
        self.assertEqual(one_step_speed(models, LAYOUT, 0, 0.0), 0.40)
        record = select_query(models, LAYOUT, slow_grasp=True)
        self.assertEqual(record["candidate_count"], 64)
        self.assertEqual([p["speed_mps"] for p in record["plan"]], [0.16, 0.08, 0.40, 0.40])
        self.assertTrue(all(p["certification_slack_m"] >= 0 for p in record["plan"]))

    def test_appendix_h_round_and_fixed_domain(self):
        self.assertEqual(DOMAIN_SIZE, 4 * 256)
        self.assertAlmostEqual(confidence_multiplier(1, 0.05), 4.566159082122345)
        self.assertAlmostEqual(confidence_multiplier(25, 0.05), 5.807349831267373)
        self.assertGreater(confidence_multiplier(1, 0.01), confidence_multiplier(1, 0.05))
        with self.assertRaises(ValueError):
            confidence_multiplier(0, 0.05)
        with self.assertRaises(ValueError):
            confidence_multiplier(1, 0.05, -1.0)

    def test_one_step_and_rollout_share_round_dependent_first_gate(self):
        class NearThreshold:
            def predict(self, x):
                return np.tile([0.0, 0.020], (len(x), 1)), np.tile([0.001, 0.004], (len(x), 1))

        models = [NearThreshold() for _ in PHASES]
        for t, beta_g, expected in [
            (1, 1.0, 0.40),
            (25, 1.0, None),
            (1, 4.0, None),
            (25, 0.0, 0.40),
        ]:
            scales = SafetyScales(beta_g_scale=beta_g)
            self.assertEqual(one_step_speed(models, LAYOUT, 0, 0.0, t=t, scales=scales), expected)
            paths = predict_rollouts(models, LAYOUT, t=t, scales=scales)
            self.assertTrue(np.all((paths.margins[:, 0] >= 0) == (expected is not None)))

    def test_eq7_and_eq9_at_each_step(self):
        class LinearModel:
            def predict(self, x):
                state = x[:, 4]
                mean = np.column_stack((state + 0.01, 0.12 + 0.4 * state))
                std = np.column_stack((np.full(len(x), 0.003), 0.01 + 0.001 * state))
                return mean, std

        models = [LinearModel() for _ in PHASES]
        for t, beta_f, beta_g in [(1, 1.0, 1.0), (5, 1.0, 1.0), (5, 0.25, 4.0), (5, 0.0, 1.0)]:
            scales = SafetyScales(beta_f_scale=beta_f, beta_g_scale=beta_g)
            paths = predict_rollouts(models, LAYOUT, t=t, scales=scales)
            wf = np.sqrt(beta_f * 2 * np.log(1024 * np.pi**2 * t**2 / (6 * DELTA_F)))
            wg = np.sqrt(beta_g * 2 * np.log(1024 * np.pi**2 * t**2 / (6 * DELTA_G)))
            logged = select_query(models, LAYOUT, evaluation_round=t, scales=scales)["safety"]
            self.assertAlmostEqual(logged["sqrt_beta_f"], wf)
            self.assertAlmostEqual(logged["sqrt_beta_g"], wg)
            error = 0.003 * wf * np.array([0.0, 1.0, 3.0, 7.0])
            state = np.array([0.0, 0.01, 0.02, 0.03])
            lcb = 0.12 + 0.4 * state - wg * (0.01 + 0.001 * state)
            slope = abs(0.4 - 0.001 * wg)
            np.testing.assert_allclose(paths.error[0], error)
            np.testing.assert_allclose(paths.lcb[0], lcb)
            self.assertAlmostEqual(paths.lcb_slope, slope)
            np.testing.assert_allclose(paths.margins[0], lcb - slope * error)

    def test_safe_seed_reference_does_not_authorize_unsafe_rollout(self):
        models = [PredictableModel(k) for k in range(4)]
        models[0].x = [[*LAYOUT, 0.0, 0.08]]
        models[0].y = [[0.01, 0.1]]
        models[-1].predict = lambda x: (np.full((len(x), 2), -0.01), np.zeros((len(x), 2)))
        refs = make_references(models, [LAYOUT])
        self.assertEqual([r.certified_steps for r in refs], [1])
        q = select_query(models, LAYOUT, round_number=1, references=refs)
        self.assertEqual(q["feasible_count"], 0)
        self.assertFalse(q["plan"])
        self.assertEqual(q["safety"]["prefix_counts"][-1], 0)

    def test_reference_query_uses_the_reference_input(self):
        models = [PredictableModel(k) for k in range(4)]
        anchor = Reference(LAYOUT, 0.08, 0.01)
        with patch.object(Reference, "uncertainty", return_value=1.0):
            record = select_query(models, LAYOUT + 0.001, round_number=1, references=[anchor])
        self.assertEqual(record["objective"], "reference")
        self.assertEqual(record["layout"], list(LAYOUT))
        self.assertEqual(record["plan"][0]["speed_mps"], 0.08)

    def test_no_full_safe_path_produces_no_command(self):
        models = [PredictableModel(k) for k in range(4)]

        def unsafe_terminal(x):
            return np.column_stack((x[:, 4], np.full(len(x), -0.01))), np.zeros((len(x), 2))

        models[-1].predict = unsafe_terminal
        record = select_query(models, LAYOUT)
        self.assertEqual(record["feasible_count"], 0)
        self.assertEqual(record["plan"], [])

    def test_stopped_rollout_updates_only_its_observed_prefix_after_execution(self):
        events = []
        models = [Mock() for _ in PHASES]
        for k, model in enumerate(models):
            model.observe.side_effect = lambda x, y, k=k: events.append(("observe", k))
        plan = dict(layout=list(LAYOUT), plan=[dict(speed_mps=v) for v in [0.4, 0.08, 0.16, 0.28]])
        scene = SimpleNamespace(
            reset=Mock(),
            d=SimpleNamespace(xpos=np.zeros((2, 3))),
            can=1,
            palm=0,
            target_x=0.32,
            elapsed=0,
        )

        def move(scene, k, speed, path, *, hold_scale_m):
            events.append(("execute", k, speed))
            return dict(
                status="ok" if k == 0 else "missed_grasp",
                seconds=0.1,
                safety_margin=0.05 if k == 0 else -0.02,
            )

        log = []
        with (
            patch("evaluate_shelf_retrieval.select_query", return_value=plan) as select,
            patch("evaluate_shelf_retrieval.execute", side_effect=move),
        ):
            episode(
                scene, LAYOUT, models, "active", 0, "fa_sal", [], None, update=True, queries=log
            )
        self.assertEqual(select.call_count, 1)
        self.assertEqual(
            events, [("execute", 0, 0.4), ("execute", 1, 0.08), ("observe", 0), ("observe", 1)]
        )
        self.assertEqual(log[0]["executed_points"], 2)
        self.assertEqual(len(log[0]["plan"]), 4)


if __name__ == "__main__":
    unittest.main()
