"""Finite-horizon GP computations shared by the two SpeedTuning simulators."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import norm

SPEEDS = (1.5, 2.0, 3.0, 4.5)
SCALE = np.array([0.03, 2.0, 0.08, 0.20, 1.0])
NOISE = 0.20
ALPHA = 0.10


def kernel(x, z):
    return np.exp(-0.5 * cdist(np.atleast_2d(x), np.atleast_2d(z), metric="sqeuclidean"))


class Guard:
    def __init__(self, spec):
        self.spec = spec
        self.x, y = (np.array(a) for a in zip(*spec["observations"]))
        self.mean = y.mean(axis=0)
        self.scale = np.maximum(y.std(axis=0), [0.08, 0.10, 0.04, 0.04, 0.08, 0.20])
        k = kernel(self.x, self.x)
        self.factor = cho_factor(k + NOISE**2 * np.eye(len(k)), lower=True)
        self.weights = cho_solve(self.factor, (y - self.mean) / self.scale)
        self.mult = np.array(spec["multipliers"])

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def predict(self, features, gradients=False):
        features = np.atleast_2d(features)
        k = kernel(self.x, features)
        v = solve_triangular(self.factor[0], k, lower=True, check_finite=False)
        latent = np.maximum(0.0, 1.0 - (v * v).sum(axis=0))
        mu = self.mean + (k.T @ self.weights) * self.scale
        sd = np.sqrt(latent + NOISE**2)[:, None] * self.scale
        if not gradients:
            return mu, sd
        # Jacobian of the RBF posterior mean and lower confidence bound at each query.
        dk = k.T[:, :, None] * (self.x[None, :, :5] - features[:, None, :5])
        mean_grad = np.einsum("nji,jk->nki", dk, self.weights) * self.scale[None, :, None]
        inv_k = cho_solve(self.factor, k, check_finite=False)
        sd_grad = -np.einsum("jn,nji->ni", inv_k, dk) / np.sqrt(latent + NOISE**2)[:, None]
        lower_grad = mean_grad[:, -1, :] - self.mult[-1] * self.scale[-1] * sd_grad
        return mu, sd, mean_grad[:, :5, :], lower_grad

    def score(self, state, rates, depth, information=False, backup=None):
        s = np.tile(np.asarray(state) / SCALE, (len(rates), 1))
        error = np.zeros_like(s)
        worst = np.full(len(s), np.inf)
        paths = []
        for j in range(depth):
            speed = (
                np.asarray(rates)
                if j == 0
                else np.full(len(s), min(SPEEDS) if backup is None else backup)
            )
            x = np.column_stack([s, speed / self.spec.get("action_scale", 2.0)])
            paths.append(x)
            mean, sd, fprime, gprime = self.predict(x, True)
            margin = mean[:, -1] - self.mult[-1] * sd[:, -1] - (abs(gprime) * error).sum(axis=1)
            worst = np.minimum(worst, margin)
            error = (
                np.einsum("nij,nj->ni", abs(fprime + np.eye(5)), error) + self.mult[:5] * sd[:, :5]
            )
            s += mean[:, :5]
            s[:, :3] = np.maximum(0.0, s[:, :3])
            s[:, 4] = np.clip(s[:, 4], 0.0, 1.0)
        gain = np.zeros(len(s))
        if information:
            # Same standardized kernel, input locations and noise for every output GP.
            # Each rollout's log determinant ranks both f and g information gains.
            for i, seq in enumerate(np.transpose(paths, (1, 0, 2))):
                v = solve_triangular(
                    self.factor[0], kernel(self.x, seq), lower=True, check_finite=False
                )
                cov = kernel(seq, seq) - v.T @ v
                gain[i] = 0.5 * np.linalg.slogdet(np.eye(depth) + cov / NOISE**2)[1]
        return worst, gain

    def select(self, state, q, arm, rng):
        proposed = int(np.argmax(q))
        rates = np.array(SPEEDS[: proposed + 1])
        margin, info = self.score(state, rates, 1 if arm == "one" else 3, arm == "active")
        allowed = np.flatnonzero(margin >= 0)
        if not len(allowed):
            i = 0
        elif arm == "active":
            i = allowed[np.argmax(info[allowed])]
        elif arm == "random":
            i = rng.choice(allowed)
        else:
            i = allowed[np.argmax(q[allowed])]
        return float(rates[i]), dict(
            allowed=len(allowed),
            margin=float(margin[proposed]),
            fallback=not len(allowed),
            queried=bool(len(allowed)),
        )

    def calibrate(self, observations):
        if not observations:
            raise ValueError("No independent calibration transitions")
        x, y = (np.asarray(a) for a in zip(*observations))
        mean, sd = self.predict(x)
        residual = (y - mean) / sd
        errors = abs(residual)
        errors[:, -1] = -residual[:, -1]
        self.mult = np.maximum(
            norm.ppf(1 - ALPHA), np.quantile(errors, 1 - ALPHA, axis=0, method="higher")
        )
        self.spec.update(multipliers=self.mult.tolist(), calibration_count=len(x))
