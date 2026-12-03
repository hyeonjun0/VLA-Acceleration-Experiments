"""Task-specific empirical-Bayes covariance for the stacking phase GPs."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


class CalibratedPhaseGP:
    """Zero-mean RBFs. Fit spatial scales on anchors, then freeze throughout acquisition."""

    def __init__(self, stage, params, x, y):
        self.stage = stage
        self.params = params
        self.x = list(x)
        self.y = list(y)
        self._fit()

    @classmethod
    def fit_anchors(cls, stage, x, y, task):
        if task not in ("stack", "shelf"):
            raise ValueError(task)
        train = np.array(x)
        targets = np.array(y)
        # Position widths from the training layout generator, in metres.
        base = (
            np.array([0.14, 0.045, 0.14, 0.045, 0.060, 0.20])
            if task == "stack"
            else np.array([0.055, 0.075, 0.040, 0.22, 0.060, 0.20])
        )
        params = []
        for column, (noise, initial_amp) in enumerate(((0.0005, 0.012), (0.0015, 0.022))):
            values = targets[:, column]

            def parameters(v):
                length = base.copy()
                length[:4] *= np.exp(v[:4])
                return length, np.exp(v[4])

            def objective(v):
                length, amp = parameters(v)
                kernel = amp**2 * np.exp(
                    -0.5 * cdist(train / length, train / length, "sqeuclidean")
                )
                factor = cho_factor(kernel + noise**2 * np.eye(len(x)), lower=True)
                # A weak prior regularizes the four spatial scales for small anchor sets.
                return (
                    0.5 * values @ cho_solve(factor, values)
                    + np.log(factor[0].diagonal()).sum()
                    + 0.5 * np.sum(v[:4] ** 2)
                )

            opt = minimize(
                objective,
                [0.0] * 4 + [np.log(initial_amp)],
                method="L-BFGS-B",
                bounds=[(np.log(0.45), np.log(4.0))] * 4 + [(np.log(0.002), np.log(0.080))],
            )
            if not np.isfinite(opt.fun):
                raise ValueError("non-finite GP fit")
            length, amp = parameters(opt.x)
            params.append(dict(length=length.tolist(), amp=float(amp), noise=noise))
        return cls(stage, params, x, y)

    def _fit(self):
        self.fitted = []
        for i, p in enumerate(self.params):
            coords = np.array(self.x) / p["length"]
            kernel = np.exp(-0.5 * cdist(coords, coords, "sqeuclidean"))
            factor = cho_factor(
                kernel + (p["noise"] / p["amp"]) ** 2 * np.eye(len(coords)), lower=True
            )
            self.fitted.append((coords, factor, cho_solve(factor, np.asarray(self.y)[:, i])))

    def observe(self, x, y):
        self.x.append(x)
        self.y.append(y)
        self._fit()

    def predict(self, x):
        mean = np.empty((len(x), 2))
        std = np.empty_like(mean)
        for i, (p, (coords, factor, weights)) in enumerate(zip(self.params, self.fitted)):
            k = np.exp(-0.5 * cdist(np.asarray(x) / p["length"], coords, "sqeuclidean"))
            mean[:, i] = k @ weights
            std[:, i] = p["amp"] * np.sqrt(
                np.maximum(1e-10, 1 - np.sum(k.T * cho_solve(factor, k.T), axis=0))
            )
        return mean, std

    def interval_slopes(self, context, stage_speeds, states, errors, beta_f, beta_g):
        """Numerically estimated slopes for next absolute state bands and margin LCB."""
        speeds, indices = np.unique(stage_speeds, return_inverse=True)
        left = np.floor(np.min(states - errors) / 0.002)
        right = np.ceil(np.max(states + errors) / 0.002)
        grid = np.arange(left - 1, right + 2) * 0.002
        x = np.column_stack(
            (
                np.tile(context, (len(grid) * len(speeds), 1)),
                np.tile(grid, len(speeds)),
                np.repeat(speeds, len(grid)),
            )
        )
        mean, std = self.predict(x)
        bands = np.stack(
            (
                mean[:, 0] - beta_f * std[:, 0],
                mean[:, 0] + beta_f * std[:, 0],
                mean[:, 1] - beta_g * std[:, 1],
            ),
            axis=-1,
        ).reshape(len(speeds), len(grid), 3)
        slopes = np.max(np.abs(np.diff(bands, axis=1)), axis=1) / 0.002
        used = slopes[indices]
        return used[:, :2].max(axis=1), used[:, 2]
