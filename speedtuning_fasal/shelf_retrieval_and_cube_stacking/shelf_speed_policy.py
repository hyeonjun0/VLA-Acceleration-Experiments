"""Shared phase GPs and pointwise speed selection for the one-step baseline."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from shelf_task import HOLD_SCALE_M, PHASES, SPEEDS

# Length scales in physical units [depth, back gap, side, mass multiplier, state, speed].
SCALES = np.array([0.055, 0.075, 0.040, 0.22, 0.060, 0.20])
AMPLITUDE = np.array([0.012, 0.022])  # transition and safety GP, both in metres
NOISE = np.array([0.003, 0.003])
# Appendix H indexes D by the full command sequence and rollout step (per layout).
DOMAIN_SIZE = len(SPEEDS) ** len(PHASES) * len(PHASES)
DELTA_F = DELTA_G = 0.05
ACTIVE_ROUNDS = 24
EVALUATION_ROUND = ACTIVE_ROUNDS + 1
L_X, L_Y, L_F = 1.0, 1.0, 1.0  # Appendix H shift and non-synthetic transition settings.
SLOPE_STEP_M = 0.005


@dataclass(frozen=True)
class SafetyScales:
    g_scale: float = 1.0
    hold_scale_m: float = HOLD_SCALE_M
    beta_g_scale: float = 1.0
    beta_f_scale: float = 1.0

    def __post_init__(self):
        for name in ("g_scale", "hold_scale_m"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("beta_g_scale", "beta_f_scale"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


DEFAULT_SCALES = SafetyScales()


def confidence_multiplier(t, delta, beta_scale=1.0):
    """Width sqrt(beta_scale * beta_t), with beta_t from Appendix H."""
    if t < 1 or not 0 < delta < 1:
        raise ValueError("Expected t >= 1 and a confidence budget in (0, 1).")
    if not isfinite(beta_scale) or beta_scale < 0:
        raise ValueError("beta_scale must be finite and nonnegative")
    return np.sqrt(beta_scale) * np.sqrt(2 * np.log(DOMAIN_SIZE * np.pi**2 * t**2 / (6 * delta)))


def safety_lcb(mean, std, multiplier):
    return mean[:, 1] - multiplier * std[:, 1]


class PhaseGP:
    def __init__(self, stage):
        self.stage = stage
        self.x = []
        self.y = []
        self.fit = None

    def observe(self, x, y):
        self.x.append(x)
        self.y.append(y)
        train = np.array(self.x)
        self.train = train / SCALES
        kernel = np.exp(-0.5 * cdist(self.train, self.train, "sqeuclidean"))
        observations = np.asarray(self.y)
        self.fit = []
        for i in range(2):
            factor = cho_factor(kernel + np.eye(len(train)) * (NOISE[i] / AMPLITUDE[i]) ** 2)
            self.fit.append((factor, cho_solve(factor, observations[:, i])))

    def predict(self, x):
        mean = np.zeros((len(x), 2))
        std = np.tile(AMPLITUDE, (len(x), 1))
        if self.fit:
            k = np.exp(-0.5 * cdist(x / SCALES, self.train, "sqeuclidean"))
            for i, (factor, weights) in enumerate(self.fit):
                mean[:, i] += k @ weights
                std[:, i] *= np.sqrt(
                    np.maximum(1e-10, 1 - np.sum(k.T * cho_solve(factor, k.T), axis=0))
                )
        return mean, std


def one_step_speed(
    models, context, stage, state, slow_grasp=False, *, t=EVALUATION_ROUND, scales=DEFAULT_SCALES
):
    """Fastest speed passing the current phase's safety lower bound."""
    speeds = SPEEDS[:1] if slow_grasp and stage == 1 else SPEEDS
    inputs = np.column_stack(
        (np.tile(context, (len(speeds), 1)), np.full(len(speeds), state), speeds)
    )
    mean, std = models[stage].predict(inputs)
    weight_g = confidence_multiplier(t, DELTA_G, scales.beta_g_scale)
    feasible = speeds[safety_lcb(mean, std, weight_g) >= 0]
    return feasible[-1] if len(feasible) else None
