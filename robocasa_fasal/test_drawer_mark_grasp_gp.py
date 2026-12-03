import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import drawer_mark_grasp_gp as gp
from .drawer_mark_phase_attribution import IsolatedPolicy
from .phase_safety import EXTRACT


class GraspGPTests(unittest.TestCase):
    def test_default_parameters_follow_the_selected_rule(self):
        models = SimpleNamespace(), SimpleNamespace(mean_lipschitz=1.0), (1,)
        for rule, horizon, scale, strict in [
            ("information_gain", 2, 0.025, True),
            ("fastest", 8, 1.0, False),
        ]:
            options = {} if rule == "information_gain" else {"selection": rule}
            model = IsolatedPolicy({"seed": 1}, "grasp_first", models=models, **options).policies[
                EXTRACT
            ]
            self.assertEqual(
                (model.selection, model.horizon, model.full_horizon), (rule, horizon, strict)
            )
            self.assertAlmostEqual(model.g_width / model.width, scale)

    def test_transition_margin_changes_feasibility_and_preserves_acquisition(self):
        f = SimpleNamespace(
            predict=lambda x: (x[:, 0], np.full(len(x), 0.02)),
            path_information_gain=lambda x: np.exp(-100 * (x[:, 0, 5] - 0.2) ** 2),
        )
        g = SimpleNamespace(
            mean_lipschitz=1.0, noise_variance=0.25, path_information_gain=lambda x: np.ones(len(x))
        )
        models = (f, g, tuple(range(12)))
        policies = [
            gp.GraspGPPolicy(1, models=models, transition_margin_scale=k) for k in (1.0, 0.75, 0.5)
        ]
        reference = policies[0]
        hold = gp.plan_control_ticks(0, gp.PERIOD, 2)[0]
        penalty = reference.lcb_lipschitz * reference.width * 0.02 * np.hypot(1.0, 4.0 / hold)
        g.predict = lambda x: (np.where(x[:, 3] == 0, 1.0, 0.8 * penalty), np.zeros(len(x)))
        obs = dict(tick=0, pos=0.0, end=100, length=300)
        self.assertEqual([p.choose(obs, 0.3, 0.0, True) for p in policies], [1.0, 1.05, 1.05])
        self.assertEqual(policies[1].first_fast_acquisition, policies[2].first_fast_acquisition)
        for invalid in (-1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                gp.GraspGPPolicy(1, models=models, transition_margin_scale=invalid)

    def test_beta_scale_changes_f_acquisition_at_a_matched_safety_margin(self):
        f = SimpleNamespace(
            predict=lambda x: (x[:, 0], np.full(len(x), 0.02)),
            path_information_gain=lambda x: np.isclose(x[:, 0, 5], 0.08).astype(float),
        )
        g = SimpleNamespace(
            mean_lipschitz=0.0, predict=lambda x: (np.ones(len(x)), np.zeros(len(x)))
        )
        models = (f, g, tuple(range(12)))
        original = gp.GraspGPPolicy(1, models=models)
        changed = gp.GraspGPPolicy(1, models=models, transition_margin_scale=0.5, f_beta_scale=4.0)
        g.path_information_gain = lambda x: (
            np.isclose(x[:, 0, 5], 1.0) * (0.75 * original.width) ** 2
        )
        obs = dict(tick=0, pos=0.0, end=100, length=300)
        self.assertEqual(original.choose(obs, 0.3, 0.0, True), 1.25)
        self.assertEqual(changed.choose(obs, 0.3, 0.0, True), 1.02)
        a, b = original.first_fast_acquisition, changed.first_fast_acquisition
        for key in ("rates", "depths", "f_gain", "g_gain", "g_weight"):
            self.assertEqual(a[key], b[key])
        self.assertAlmostEqual(b["f_weight"], 2 * a["f_weight"])
        self.assertAlmostEqual(changed.transition_margin_scale * changed.f_width, original.f_width)
        for invalid in (-1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                gp.GraspGPPolicy(1, models=models, f_beta_scale=invalid)

    def test_joint_grid_matches_scalar_policies_across_multiple_nominal_commands(self):
        from . import drawer_mark_grasp_confidence as sweep

        # Different error widths cross a certification threshold on different ticks.
        f = SimpleNamespace(
            predict=lambda x: (x[:, 0], np.full(len(x), 0.022)),
            path_information_gain=lambda x: 1.0 + x[:, 0, 5],
        )
        g = SimpleNamespace(
            mean_lipschitz=1.0,
            predict=lambda x: (0.05 + 3.2 * x[:, 3], np.full(len(x), 0.18)),
            path_information_gain=lambda x: 2.0 - x[:, 0, 5],
        )
        models = f, g, tuple(range(12))
        indices = tuple(
            dict.fromkeys(
                (0, sweep.BASE, len(sweep.GRID) - 1, *range(len(sweep.GRID), len(sweep.SETTINGS)))
            )
        )
        with patch.object(gp, "grasp_models", return_value=models):
            probe = sweep.GridProbe(1, indices)
        policies = [
            gp.GraspGPPolicy(
                1, models=models, g_std_scale=a, f_beta_scale=b, transition_margin_scale=k
            )
            for a, k, b in (sweep.SETTINGS[i] for i in indices)
        ]
        commands = [None] * len(indices)
        for tick in range(30):
            obs = dict(tick=tick, pos=tick, end=1 if tick == 0 else 40, length=120)
            self.assertEqual(probe.choose(obs, 0.35, 0.02, True), 1.0)
            for i, policy in enumerate(policies):
                if commands[i] is None:
                    rate = policy.choose(obs, 0.35, 0.02, True)
                    if rate > 1.0:
                        commands[i] = (tick, round(100 * rate))
        self.assertEqual(probe.commands, commands)
        self.assertGreater(len(set(commands)), 1)

    def test_rollout_information_conditions_on_training_and_correlated_path_points(self):
        train = np.array([[0.0], [1.0]])
        paths = np.array([[[0.1], [0.1], [1.3]], [[3.0], [1.5], [0.1]]])
        noise = 0.3
        model = gp.ExactGP(train, [0.3, 0.1], noise)

        def kernel(a, b):
            return np.exp(-0.5 * (a - b.T) ** 2)

        gram = kernel(train, train) + noise**2 * np.eye(2)
        expected = []
        for path in paths:
            cross = kernel(train, path)
            conditional = kernel(path, path) - cross.T @ np.linalg.solve(gram, cross)
            expected.append(0.5 * np.linalg.slogdet(np.eye(3) + conditional / noise**2)[1])
        np.testing.assert_allclose(model.path_information_gain(paths), expected, atol=1e-12)
        np.testing.assert_allclose(model.path_information_gain(paths[:, ::-1]), expected)
        marginal = model.predict(paths[0])[1] ** 2
        self.assertLess(expected[0], 0.5 * np.sum(np.log1p(marginal / noise**2)))

    def test_safety_clock_follows_native_ticks_in_screening_and_information_gain(self):
        seen = {}

        def predict_g(x):
            seen.setdefault("g_steps", []).append(x.copy())
            return np.ones(len(x)), np.zeros(len(x))

        def gain(key, x):
            seen[key] = x.copy()
            return 1.0 + x[:, 0, 5]

        f = SimpleNamespace(
            predict=lambda x: (x[:, 0], np.zeros(len(x))),
            path_information_gain=lambda x: gain("f_path", x),
        )
        g = SimpleNamespace(
            mean_lipschitz=1.0, predict=predict_g, path_information_gain=lambda x: gain("g_path", x)
        )
        model = gp.GraspGPPolicy(1, models=(f, g, (1,)), g_elapsed_ticks=True)
        # At tick 6 the upcoming command spans two physical ticks even at 1.25x.
        obs = dict(tick=6, first_close_tick=3, pos=7.5, end=100, length=200)
        self.assertEqual(gp.plan_control_ticks(6, gp.PERIOD, 2)[0], 2)
        self.assertEqual(model.choose(obs, 0.3, 0.0, True), 1.25)
        for index, expected in enumerate((3, 5)):
            np.testing.assert_equal(seen["g_steps"][index][:, -1], expected)
            np.testing.assert_equal(seen["g_path"][:, index], seen["g_steps"][index])
        self.assertEqual(seen["f_path"].shape[-1], 7)
        np.testing.assert_equal(seen["f_path"], seen["g_path"][..., :-1])
        with self.assertRaises(ValueError):
            gp.with_elapsed_ticks(seen["f_path"][0, 0], -1)

    def test_eq13_selection_and_full_horizon(self):
        rates = np.array(gp.trial.RATES)

        # Let f favour a different first speed from g. Scores can select 1x too.
        def safety(x):
            return np.ones(len(x)), np.zeros(len(x))

        g = SimpleNamespace(
            mean_lipschitz=1.0,
            predict=safety,
            noise_variance=0.25,
            path_information_gain=lambda paths: np.zeros(len(paths)),
        )
        f = SimpleNamespace(
            predict=lambda x: (x[:, 0], np.zeros(len(x))),
            path_information_gain=lambda paths: np.exp(-100 * (paths[:, 0, 5] - 0.2) ** 2),
        )
        p = gp.GraspGPPolicy(1, horizon=2, models=(f, g, tuple(range(12))))
        obs = dict(tick=0, pos=0.0, end=100, length=300)
        self.assertEqual(p.choose(obs, 0.2, 0.0, True), 1.05)
        event = p.first_fast_acquisition
        self.assertEqual(event["depths"], [2] * len(rates))
        np.testing.assert_allclose(
            event["scores"],
            (g.mean_lipschitz + p.lcb_lipschitz) * p.width * np.sqrt(event["f_gain"]),
        )
        self.assertEqual(p.choose(dict(obs, end=1), 0.2, 0.0, True), 1.0)
        f.path_information_gain = lambda paths: np.exp(-100 * paths[:, 0, 5] ** 2)
        self.assertEqual(p.choose(obs, 0.2, 0.0, True), 1.0)
        one = gp.GraspGPPolicy(1, horizon=1, models=(f, g, tuple(range(12))))
        # For m=1 the f weight vanishes exactly, and the highest safety MI wins.
        g.predict = lambda x: (np.ones(len(x)) * 100.0, np.exp(-100 * (x[:, 5] - 0.2) ** 2))
        self.assertEqual(one.choose(obs, 0.2, 0.0, True), 1.05)
        self.assertEqual(one.first_fast_acquisition["f_weight"], 0.0)

    def test_exact_posterior_matches_gaussian_conditioning(self):
        x = np.array([[0.0], [0.0], [1.0]])
        query = np.array([[0.0], [0.4], [8.0]])
        y = np.array([0.5, -0.5, 0.5])

        def kernel(a, b):
            return np.exp(-0.5 * (a - b.T) ** 2)

        for noise in (0.03, 0.5):
            model = gp.ExactGP(x, y, noise)
            mean, sd = model.predict(query)
            k = kernel(x, query)
            gram = kernel(x, x) + noise**2 * np.eye(len(x))
            np.testing.assert_allclose(mean, k.T @ np.linalg.solve(gram, y), atol=1e-12)
            expected_var = 1.0 - np.sum(k * np.linalg.solve(gram, k), axis=0)
            np.testing.assert_allclose(sd**2, expected_var, atol=1e-12)
            self.assertGreater(sd[-1], sd[0])

    def test_uncertainty_of_either_gp_can_prevent_acceleration(self):
        def posterior(mean, std):
            return SimpleNamespace(
                mean_lipschitz=0.0, predict=lambda x: (np.full(len(x), mean), np.full(len(x), std))
            )

        obs = dict(tick=3, pos=12.0, end=80, length=200)
        for sd_f, sd_g, speed in [(0.0, 0.0, 1.25), (0.0, 0.6, 1.0), (0.8, 0.0, 1.0)]:
            with self.subTest(sd_f=sd_f, sd_g=sd_g):
                models = posterior(0.3, sd_f), posterior(0.5, sd_g), tuple(range(12))
                with patch.object(gp, "grasp_models", return_value=models):
                    policy = gp.GraspGPPolicy(1, selection="fastest")
                self.assertEqual(policy.choose(obs, 0.3, 0.0, True), speed)
                if sd_g == 0.0:
                    # Only the current command fits. A future-state error is irrelevant.
                    self.assertEqual(policy.choose(dict(obs, end=13), 0.3, 0.0, True), 1.25)

    def test_safety_sd_scale_changes_g_and_preserves_transition_uncertainty(self):
        obs = dict(tick=3, pos=12.0, end=80, length=200)
        for scale, f_sd, expected in [(1.0, 0.0, 1.0), (0.05, 0.0, 1.25), (0.0, 0.8, 1.0)]:
            f = SimpleNamespace(predict=lambda x: (np.full(len(x), 0.3), np.full(len(x), f_sd)))
            g = SimpleNamespace(
                mean_lipschitz=1.0, predict=lambda x: (np.full(len(x), 0.5), np.full(len(x), 0.6))
            )
            with patch.object(gp, "grasp_models", return_value=(f, g, tuple(range(12)))):
                policy = IsolatedPolicy(
                    {"seed": 1}, "grasp_first", horizon=2, g_std_scale=scale, selection="fastest"
                ).policies[EXTRACT]
            self.assertAlmostEqual(policy.width, 4.840325142860989)
            self.assertEqual(policy.lcb_lipschitz, 1.0 + scale * policy.width)
            self.assertEqual(policy.choose(obs, 0.3, 0.0, True), expected)
        for invalid in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gp.GraspGPPolicy(1, g_std_scale=invalid)

    def test_horizon_limits_lookahead_and_sets_confidence_domain(self):
        # Every speed passes the first two steps. The third reaches an unsafe region.
        transition = SimpleNamespace(predict=lambda x: (x[:, 0], np.zeros(len(x))))
        safety = SimpleNamespace(
            mean_lipschitz=1.0,
            predict=lambda x: (np.where(x[:, 3] >= 0.015, -0.5, 0.5), np.zeros(len(x))),
        )
        obs = dict(tick=0, pos=0.0, end=80, length=200)
        with patch.object(gp, "grasp_models", return_value=(transition, safety, tuple(range(12)))):
            for m in (2, 3, 4, 5):
                policy = IsolatedPolicy(
                    {"seed": 1}, "grasp_first", horizon=m, selection="fastest"
                ).policies[EXTRACT]
                self.assertEqual(policy.choose(obs, 0.3, 0.0, True), 1.25 if m == 2 else 1.0)
                domain = len(policy.rates) * m
                self.assertAlmostEqual(
                    policy.width, np.sqrt(2 * np.log(domain * np.pi**2 * 13**2 / (6 * 0.05)))
                )
                self.assertEqual((policy.checked_commands, policy.fast_passed_first_step), (1, 1))

    def test_best_lcb_compares_against_nominal_after_enforcing_future_feasibility(self):
        rates = np.asarray(gp.trial.RATES)
        nominal, slower, fastest = 0, 1, len(rates) - 1
        obs = dict(tick=0, pos=0.0, end=80, length=200)
        f = SimpleNamespace(predict=lambda x: (x[:, 5], np.zeros(len(x))))
        scores = np.full(len(rates), 0.2)
        scores[[nominal, slower, fastest]] = [0.4, 0.6, 0.8]

        # The fastest candidate leads to a state with a negative second-step score.
        def predict(x):
            if np.all(x[:, 3] == 0):
                return scores.copy(), np.zeros(len(x))
            return np.where(x[:, 0] > 0.95, -0.5, 0.5), np.zeros(len(x))

        g = SimpleNamespace(mean_lipschitz=0.0, predict=predict)
        policy = gp.GraspGPPolicy(
            1, horizon=2, g_std_scale=0.025, selection="best_lcb", models=(f, g, tuple(range(12)))
        )
        self.assertEqual(policy.choose(obs, 0.3, 0.0, True), rates[slower] / 100)
        scores[slower] = scores[nominal]
        self.assertEqual(policy.choose(obs, 0.3, 0.0, True), 1.0)
        scores[nominal] = -0.1
        self.assertEqual(policy.choose(obs, 0.3, 0.0, True), rates[slower] / 100)

    def test_rollout_controller_receives_torso_and_gripper_in_its_own_order(self):
        from .drawer_mark_grasp_timing_eval import RolloutActionPath

        commands = np.array(
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0, 0.2, 0.3, 0.4, 0.7, 1.0],
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 0.2, 0.3, 0.4, -0.7, 1.0],
            ]
        )
        parts = dict(right=(0, 6), torso=(6, 7), base=(7, 10), right_gripper=(10, 11))
        path = RolloutActionPath(commands, parts)
        self.assertEqual(path.endpoint(0.0), 1)
        np.testing.assert_array_equal(path.actions, commands)
        routed = path.action(0.0, 1.0)
        self.assertEqual(routed[6], 0.7)
        self.assertEqual(routed[10], -1.0)

    def test_grasp_entry_uses_independent_gps_and_scaled_training_inputs(self):
        models = gp.ExactGP([[0.0] * 7], [0.0], 0.03), gp.ExactGP([[0.0] * 7], [0.5], 0.5), (1,)
        with patch.object(gp, "grasp_models", return_value=models):
            arm = IsolatedPolicy({"seed": 1}, "grasp_first")
        self.assertIs(arm.policies[EXTRACT].f, models[0])
        self.assertIs(arm.policies[EXTRACT].g, models[1])
        monitor = SimpleNamespace(contact=SimpleNamespace(gripper_distance=0.05, grasped=False))
        arm.reset(None, monitor, 5, 12, 200)
        obs = dict(
            tick=12, pos=12.0, end=30, length=200, phase=EXTRACT, closing=True, xyz=np.zeros(3)
        )
        p = arm.policies[EXTRACT]
        with patch.object(p, "choose", return_value=1.25) as choose:
            self.assertEqual(arm.select(obs), 1.25)
            choose.assert_called_once_with(obs, 0.5, 0.0, False)
            monitor.contact.gripper_distance = 0.055
            arm.observe(obs, 1.25, None, 13.25, 13)
            self.assertAlmostEqual(p.velocity, 0.2)
            row = [EXTRACT, 13.25, 13, 30, 200, 0.055 / 5, 0.02, False, 125]
            online = gp.inputs(
                0.55,
                p.velocity,
                False,
                13.25,
                30,
                200,
                125,
                gp.plan_control_ticks(13, gp.PERIOD, 1)[0],
            )
            np.testing.assert_allclose(gp.training_input(row), online[0])
            self.assertEqual(arm.select(dict(obs, pos=13.25, tick=13)), 1.0)
            self.assertEqual(choose.call_count, 1)
