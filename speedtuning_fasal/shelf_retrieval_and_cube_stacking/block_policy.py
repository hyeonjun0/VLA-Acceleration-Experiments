"""Four-command rollout certificate with a bounded-cost approximation of the phase GPs."""

from itertools import product

import numpy as np

from block_task import motion_ticks
from shelf_speed_policy import (
    AMPLITUDE,
    DELTA_F,
    DELTA_G,
    L_F,
    L_X,
    L_Y,
    NOISE,
    SCALES,
    SLOPE_STEP_M,
    confidence_multiplier,
)
from shelf_scene import DT
from shelf_task import SPEEDS

HORIZON = 4
PLANS = np.array(list(product(SPEEDS, repeat=HORIZON)))
# Layout, commanded remaining travel (m), elapsed dwell (s), observed state (m), speed.
INPUT_SCALES = np.r_[SCALES[:4], 0.06, 0.35, SCALES[4:]]
INPUT_CENTER = np.array([0.55, 0.18, 0.19, 1.0, 0.08, 0.3, 0.0, 0.16])


def inputs(layout, remaining, dwell, state, speed):
    variables = np.broadcast_arrays(remaining, dwell * DT, state, speed)
    return np.column_stack((np.tile(layout, (variables[0].size, 1)), *variables))


class CommandGP:
    """Gaussian linear posterior on shared, fixed Fourier features of an RBF kernel."""

    def __init__(
        self,
        stage,
        input_center=INPUT_CENTER,
        input_scales=INPUT_SCALES,
        amplitudes=AMPLITUDE,
        noise=NOISE,
    ):
        rng = np.random.default_rng(14021 + stage)
        self.input_center = input_center
        self.noise = noise
        self.omega = rng.normal(size=(len(input_scales), 16)) / input_scales[:, None]
        self.cov = np.array([np.eye(32) * amplitude**2 for amplitude in amplitudes])
        self.weights = np.zeros((2, 32))

    def features(self, x):
        angle = (x - self.input_center) @ self.omega
        return np.column_stack((np.cos(angle), np.sin(angle))) / np.sqrt(self.omega.shape[1])

    def predict(self, x):
        phi = self.features(x)
        var = np.column_stack([np.sum((phi @ c) * phi, axis=1) for c in self.cov])
        return phi @ self.weights.T, np.sqrt(np.maximum(var, 0.0))

    def observe(self, x, y):
        phi = self.features(np.asarray(x))
        for i in range(2):
            self.observe_output(i, phi, np.asarray(y)[:, i])

    def observe_output(self, i, phi, targets, variance_factor=1.0):
        """Update one independent output from its Fourier features."""
        cross = self.cov[i] @ phi.T
        gram = phi @ cross + self.noise[i] ** 2 * variance_factor * np.eye(len(phi))
        gain = np.linalg.solve(gram, cross.T).T
        self.weights[i] += gain @ (targets - phi @ self.weights[i])
        self.cov[i] -= gain @ cross.T
        self.cov[i] = 0.5 * (self.cov[i] + self.cov[i].T)


def select_block(phase, layout, model, ticks, t, scales, method, rng, required_speed=None):
    """Use one canonical representation per executable sequence, including short tails."""
    n = len(PLANS)
    remain = np.full(n, phase.remaining())
    dwell = np.full(n, phase.dwell)
    state = np.full(n, phase.state())
    alive = np.ones(n, dtype=bool)
    feasible = np.ones(n, dtype=bool)
    error = np.zeros(n)
    information = np.zeros((n, 2))
    elapsed = np.zeros(n)
    lengths = np.zeros(n, dtype=int)
    weight_g = confidence_multiplier(t, DELTA_G, scales.beta_g_scale)
    weight_f = confidence_multiplier(t, DELTA_F, scales.beta_f_scale)
    for speeds in PLANS.T:
        moving = remain > 1e-12
        feasible &= (alive & moving) | (speeds == SPEEDS[0])
        ids = np.flatnonzero(feasible & alive)
        if not len(ids):
            break
        effective = np.where(moving[ids], speeds[ids], 0.0)
        x = inputs(layout, remain[ids], dwell[ids], state[ids], effective)
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        mean, std = model.predict(unique)
        lcb = mean[:, 1] - weight_g * std[:, 1]
        # Empirical local slope on the predicted state's uncertainty interval.
        radius = np.maximum(error[ids], SLOPE_STEP_M)
        shifts = np.zeros_like(x)
        shifts[:, -2] = radius
        around, back = np.unique(np.vstack([x - shifts, x + shifts]), axis=0, return_inverse=True)
        mu, sd = model.predict(around)
        left, right = np.split((mu[:, 1] - weight_g * sd[:, 1])[back], 2)
        slope = np.maximum(abs(lcb[inverse] - left), abs(right - lcb[inverse])) / radius
        feasible[ids] &= lcb[inverse] >= slope * error[ids]
        mean, std = mean[inverse], std[inverse]
        information[ids] += 0.5 * np.log1p((std / NOISE) ** 2)
        error[ids] = (L_X + L_Y * L_F) * error[ids] + L_Y * weight_f * std[:, 0]
        state[ids] = mean[:, 0]
        travel = motion_ticks(remain[ids], speeds[ids])
        duration = np.minimum(ticks, travel + phase.goal.dwell_ticks - dwell[ids])
        dwell[ids] += np.maximum(0, duration - travel)
        remain[ids] = np.where(travel <= ticks, 0.0, remain[ids] - ticks * DT * speeds[ids])
        alive[ids] = (remain[ids] > 0) | (dwell[ids] < phase.goal.dwell_ticks)
        elapsed[ids] += duration * DT
        lengths[ids] += 1
        # Inactive suffixes have no speed decision. Canonicalize even after early exit.
    for j in range(HORIZON):
        feasible &= (lengths > j) | (PLANS[:, j] == SPEEDS[0])
    if required_speed is not None:
        feasible &= PLANS[:, 0] == required_speed
    eligible = np.flatnonzero(feasible & (lengths > 0))
    if not len(eligible):
        return [], 0
    if method == "safe_random":
        chosen = rng.choice(eligible)
    elif method == "fa_sal":
        a = 0.45
        factor = 2 * a * sum(a**k for k in range(HORIZON - 1))
        score = 2 * np.sqrt(information[:, 1]) + factor * np.sqrt(information[:, 0])
        chosen = eligible[np.argmax(score[eligible])]
    else:
        cost = elapsed + remain / SPEEDS[-1] + (phase.goal.dwell_ticks - dwell) * DT
        chosen = eligible[np.argmin(cost[eligible])]
    return PLANS[chosen, : lengths[chosen]].tolist(), len(eligible)
