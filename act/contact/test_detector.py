import unittest
import numpy as np
from detector import reconstruct, detect


class DetectionTests(unittest.TestCase):
    def test_joint_limit_reaction_is_not_ee_force(self):
        jac = np.c_[np.eye(6), np.ones(6)]
        residual = np.zeros(7)
        residual[1] = 400.0
        excluded = np.arange(7) == 1
        got = reconstruct(
            np.eye(7),
            np.zeros(7),
            np.zeros(7),
            np.zeros(7),
            0.002 * residual,
            np.zeros(7),
            np.arange(7),
            jac,
            0.002,
            excluded_rows=excluded,
        )
        np.testing.assert_allclose(got["wrench"], 0, atol=1e-12)
        self.assertTrue(got["observable"])
        truth = np.array([8.0, -2.0, 5.0, 0.2, -0.3, 0.4])
        residual += jac.T @ truth
        got = reconstruct(
            np.eye(7),
            np.zeros(7),
            np.zeros(7),
            np.zeros(7),
            0.002 * residual,
            np.zeros(7),
            np.arange(7),
            jac,
            0.002,
            excluded_rows=excluded,
        )
        np.testing.assert_allclose(got["wrench"], truth, atol=0.005)

    def test_rank_loss_is_unknown(self):
        jac = np.c_[np.eye(6), np.ones(6)]
        got = reconstruct(
            np.eye(7),
            np.zeros(7),
            np.zeros(7),
            np.zeros(7),
            np.zeros(7),
            np.zeros(7),
            np.arange(7),
            jac,
            0.002,
            excluded_rows=np.arange(7) < 2,
        )
        self.assertFalse(got["observable"])
        p, s = detect(np.ones((4, 6)) * 100, 2, valid=np.array([True, True, False, True]))
        self.assertFalse(p.any())
        self.assertTrue(np.isnan(s[2]))

    def test_euler_damping_and_known_wrench(self):
        rng = np.random.default_rng(4)
        jac = rng.normal(size=(6, 7))
        mass = np.eye(7)
        damping = np.arange(1, 8) * 0.1
        known = np.ones(7)
        tau = np.arange(7) * 0.2
        truth = np.array([8.0, -2.0, 5.0, 0.2, -0.3, 0.4])
        dt = 0.002
        acc = np.linalg.solve(mass + dt * np.diag(damping), tau + jac.T @ truth - known)
        got = reconstruct(mass, known, damping, np.zeros(7), dt * acc, tau, np.arange(7), jac, dt)
        np.testing.assert_allclose(got["wrench"], truth, atol=0.001)

    def test_contact_free_acceleration_is_not_contact(self):
        jac = np.c_[np.eye(6), np.ones(6)]
        dt = 0.002
        torque = np.arange(7) * 3.0
        known = np.ones(7)
        acc = (torque - known) / (1 + dt * 0.1)
        got = reconstruct(
            np.eye(7), known, np.full(7, 0.1), np.zeros(7), dt * acc, torque, np.arange(7), jac, dt
        )
        self.assertLess(got["force_equivalent"], 1e-10)

    def test_detector_uses_only_prefix(self):
        w = np.zeros((100, 6))
        w[30:70, 0] = 10
        a, _ = detect(w, 2)
        b, _ = detect(w[:60], 2)
        np.testing.assert_array_equal(a[:60], b)
        self.assertFalse(a[:30].any())
        self.assertTrue(a[40:70].all())
        self.assertFalse(a[-1])

    def test_zero_force_and_cancelled_grasp_not_claimed_detectable(self):
        p, s = detect(np.zeros((100, 6)), 2)
        self.assertFalse(p.any())
        self.assertEqual(s.max(), 0.0)


if __name__ == "__main__":
    unittest.main()
