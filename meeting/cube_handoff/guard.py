"""Calibrated one-step and multi-step bounds for the transfer guard."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist

NOISE = 0.28
SCALE = np.array([0.16, 0.50, 0.9, 0.50, 0.49])


def state(features):
    return np.asarray(features)[[0, 1, 2, 3, 4]] / SCALE


class LocalGP:
    def __init__(self, spec):
        self.spec = spec
        self.x = np.array([d[0] for d in spec["data"]])
        y = np.array([d[1] for d in spec["data"]])
        self.center = y.mean(0)
        self.scale = np.maximum(y.std(0), [0.05, 0.12, 0.1, 0.08, 0.08, 0.25])
        k = np.exp(-0.5 * cdist(self.x, self.x, "sqeuclidean"))
        self.factor = cho_factor(k + NOISE**2 * np.eye(len(y)), lower=True)
        self.alpha = cho_solve(self.factor, (y - self.center) / self.scale)
        self.mult = np.array(spec["multipliers"])

    def predict(self, x):
        k = np.exp(-0.5 * cdist(self.x, x, "sqeuclidean"))
        v = solve_triangular(self.factor[0], k, lower=True, check_finite=False)
        var = np.maximum(0.0, 1.0 - np.sum(v * v, axis=0))
        mean = self.center + k.T @ self.alpha * self.scale
        sd = np.sqrt(var + NOISE**2)[:, None] * self.scale
        return mean, sd, k, v

    def calibrate(self, obs):
        x, y = (np.array(v) for v in zip(*obs))
        scores = []
        for i in range(0, len(y), 256):
            m, s, _, _ = self.predict(x[i : i + 256])
            res = (y[i : i + 256] - m) / s
            res[:, -1] *= -1
            res[:, :-1] = abs(res[:, :-1])
            scores.extend(res)
        self.mult = np.maximum(0.5, np.quantile(scores, 0.90, axis=0, method="higher"))
        self.spec.update(multipliers=self.mult.tolist(), calibration=len(y))

    def scores(self, features, rates, depth=2, information=False):
        s = np.tile(state(features), (len(rates), 1))
        bound = np.full(len(s), np.inf)
        paths = []
        vs = []
        unc = np.zeros_like(s)
        for i in range(depth):
            # Hypothetical contingency: retain rate for one decision, then back up at 1x.
            a = np.asarray(rates) if i == 0 else np.ones(len(s))
            x = np.column_stack([s, (a - 2.0) / 0.9])
            m, sd, k, v = self.predict(x)
            deriv = k.T[:, :, None] * (self.x[None, :, :5] - x[:, None, :5])
            jac = np.einsum("njk,jh->nhk", deriv, self.alpha) * self.scale[None, :, None]
            if i:
                invk = cho_solve(self.factor, k, check_finite=False)
                ds = -np.einsum("jn,njk->nk", invk, deriv) / np.maximum(
                    sd[:, -1:] / self.scale[-1], 1e-12
                )
                gradient = jac[:, -1, :] - self.mult[-1] * self.scale[-1] * ds
                penalty = np.einsum("nk,nk->n", abs(gradient), unc)
            else:
                penalty = 0.0
            bound = np.minimum(bound, m[:, -1] - self.mult[-1] * sd[:, -1] - penalty)
            if information:
                paths.append(x)
                vs.append(v)
            if i + 1 < depth:
                unc = (
                    np.einsum("nij,nj->ni", abs(jac[:, :5, :] + np.eye(5)), unc)
                    + self.mult[:5] * sd[:, :5]
                )
                s = s + m[:, :5]
        info = np.zeros(len(s))
        if information:
            for j in range(len(s)):
                xx = np.stack([p[j] for p in paths])
                vv = np.stack([p[:, j] for p in vs], axis=1)
                cov = np.exp(-0.5 * cdist(xx, xx, "sqeuclidean")) - vv.T @ vv
                info[j] = 0.5 * np.linalg.slogdet(np.eye(depth) + cov / NOISE**2)[1]
        return bound, info
