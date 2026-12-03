"""Terminal outcome GP and deterministic diversity sampling used in active collection."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist


class Outcome:
    def __init__(self, data):
        self.x = np.array([v[0] for v in data]) / 0.038
        y = np.array([v[1] for v in data])
        self.avg = y.mean(0)
        self.scale = np.maximum(y.std(0), [0.12, 3, 0.08])
        k = np.exp(-0.5 * cdist(self.x, self.x, "sqeuclidean"))
        self.noise = 0.45
        self.factor = cho_factor(k + self.noise**2 * np.eye(len(y)), lower=True)
        self.w = cho_solve(self.factor, (y - self.avg) / self.scale)

    def predict(self, xy):
        k = np.exp(-0.5 * cdist(self.x, np.atleast_2d(xy) / 0.038, "sqeuclidean"))
        v = solve_triangular(self.factor[0], k, lower=True, check_finite=False)
        latent = np.maximum(0.0, 1.0 - (v * v).sum(0))
        return (
            self.avg + k.T @ self.w,
            np.sqrt(latent + self.noise**2)[:, None] * self.scale,
            latent,
        )


def spread(data, k):
    # Deterministic farthest-point design for initial fit or posterior-ranked batch;
    # deduplicate nearby queries before adding additional observations.
    if len(data) <= k:
        return data
    x = np.array([r[0] for r in data])
    selected = []
    dist = np.full(len(data), np.inf)
    j = len(data) // 2
    for i in range(k):
        selected.append(j)
        dist = np.minimum(dist, ((x - x[j]) ** 2).sum(1))
        dist[selected] = -1
        j = int(np.argmax(dist))
    return [data[i] for i in selected]
