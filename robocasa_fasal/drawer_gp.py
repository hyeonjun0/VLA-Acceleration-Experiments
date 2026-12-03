"""Local reference tracking GP for the drawer approach pilot; all distances in metres."""

import numpy as np
from itertools import product

from .drawer_pilot import CONTROL_MS, SPEEDS
from .casa_episode import DATA, confidence_multiplier
from .drawer_pilot import TASK

PLANS = np.asarray(list(product(SPEEDS, repeat=4)))
AMPLE = np.array([0.012, 0.022])
NOISE = 0.003
OMEGA = np.random.default_rng(14021).normal(size=(14, 16))


def demo_kinematics(env, demo, length, folder=None):
    """Yield scratch forward kinematics on the original demonstration's frame clock."""
    import mujoco

    model = env.sim.model._model
    data = mujoco.MjData(model)
    folder = DATA / TASK if folder is None else folder
    with np.load(folder / "extras" / f"episode_{demo:06d}" / "states.npz") as f:
        states = f["states"]
    if len(states) not in (length, length + 1):
        raise ValueError("Demonstration states and action clock disagree")
    for q in states:
        data.qpos[:] = q[1 : 1 + model.nq]
        mujoco.mj_kinematics(model, data)
        yield data


def demo_geometry(env, monitor, demo, length, folder=None):
    """Relative object positions used by the existing approach tracker."""
    return np.array(
        [
            data.xpos[monitor.body] - data.site_xpos[monitor.site]
            for data in demo_kinematics(env, demo, length, folder)
        ]
    )


def phi(x):
    angle = x @ OMEGA
    return np.concatenate((np.cos(angle), np.sin(angle)), axis=-1) / 4


def joint_info(phis, cov):
    # Unused tail positions have zero features, hence contribute zero information.
    K = (phis @ cov) @ phis.swapaxes(-2, -1)
    return 0.5 * np.linalg.slogdet(np.eye(phis.shape[-2]) + K / NOISE**2)[1]


class Tracker:
    horizon = 4
    reference_folder = None

    def __init__(self, method="nominal", mode="collect", history=None, limits=None, rng=None, t=1):
        self.method, self.mode, self.limits, self.rng, self.t = method, mode, limits, rng, t
        self.covs = []
        self.weights = []
        if history is not None:
            x, y = history
            P = phi(x)
            for j, target in enumerate((y[:, :3], y[:, 3:4])):
                cv = np.linalg.inv(np.eye(32) / AMPLE[j] ** 2 + P.T @ P / NOISE**2)
                self.covs.append((cv + cv.T) / 2)
                self.weights.append(cv @ (P.T @ target) / NOISE**2)

    def reset(self, env, monitor, demo, close, length):
        self.ref = demo_geometry(env, monitor, demo, length, self.reference_folder)
        self.close, self.length = close, length
        self.reset_log()

    def reset_log(self):
        self.queue = []
        self.bound = -1
        self.previous = 1.0
        self.samples = []
        self.starts = []
        self.selected = 0
        self.fallback = 0
        self.revoked = 0
        self.sqerr = []
        self.bad = []

    def target(self, pos):
        pos = np.clip(pos, 0, len(self.ref) - 1)
        index = np.asarray(pos, dtype=int)
        return (
            self.ref[index]
            + (self.ref[np.minimum(index + 1, len(self.ref) - 1)] - self.ref[index])
            * np.asarray(pos - index)[..., None]
        )

    def x(self, pos, error, vel, ticks, speed, previous):
        ref = self.target(pos)
        scalar = np.broadcast_arrays(
            np.minimum(1.0, (self.close - pos) / 20),
            pos / self.length,
            np.asarray(ticks) - 1,
            (np.asarray(speed) - 1) / 0.25,
            (np.asarray(previous) - 1) / 0.25,
        )
        return np.concatenate(
            (error / 0.03, ref / 0.3, vel / 0.4, np.stack(scalar, axis=-1)), axis=-1
        )

    def feature(self, obs, speed, pos_end):
        hold = min(obs["ticks"][0], int(np.ceil((pos_end - obs["pos"]) / speed - 1e-10)))
        return self.x(
            obs["pos"],
            obs["xyz"] - self.target(obs["pos"]),
            obs["velocity"],
            hold,
            speed,
            self.previous,
        )

    def tolerance(self, pos):
        return np.where(self.close - pos <= 10, self.limits[1], self.limits[0])

    def select(self, obs):
        if self.method == "nominal":
            return 1.0
        end = min(self.close, obs["end"])
        if self.queue and self.bound == end:
            speed = self.queue.pop(0)
            x = self.feature(obs, speed, end)
            P = phi(x)
            mean = float((P @ self.weights[1])[0])
            sd = np.sqrt(max(0.0, P @ self.covs[1] @ P))
            next_pos = min(end, obs["pos"] + speed * obs["ticks"][0])
            lower = float(
                self.tolerance(next_pos)
                - np.linalg.norm(obs["xyz"] - self.target(obs["pos"]))
                + mean
                - self.width * sd
            )
            if lower >= 0:
                return speed
            self.revoked += 1
        self.queue = []
        self.bound = end
        self.starts.append(len(self.samples))
        t = self.t + (len(self.starts) - 1 if self.mode == "train" else 0)
        self.width = confidence_multiplier(t, 0.05)
        plan = self.plan(obs, end)
        if plan:
            self.selected += 1
            self.queue = list(plan[1:])
            return plan[0]
        self.fallback += 1
        return 1.0

    def plan(self, obs, end):
        n = len(PLANS)
        pos = np.full(n, obs["pos"], dtype=float)
        error = np.tile(obs["xyz"] - self.target(obs["pos"]), (n, 1))
        vel = np.tile(obs["velocity"], (n, 1))
        prev = np.full(n, self.previous)
        eligible = np.ones(n, dtype=bool)
        radius = np.zeros(n)
        elapsed = np.zeros(n)
        feats = np.zeros((n, 4, 32)) if self.mode == "train" and self.method != "random4" else None
        for i, ticks in enumerate(obs["ticks"]):
            speeds = PLANS[:, i]
            # Enforce nominal padding beyond known boundaries for every comparator.
            eligible &= (pos < end) | (speeds == 1.0)
            ids = np.flatnonzero(eligible & (pos < end))
            if not len(ids):
                eligible &= np.all(PLANS[:, i:] == 1.0, axis=1)
                break
            start = pos[ids]
            old = error[ids]
            sp = speeds[ids]
            duration = np.minimum(ticks, np.ceil((end - start) / sp - 1e-10)).astype(int)
            after = np.minimum(end, np.round((start + sp * duration) * 100) / 100)
            P = phi(self.x(start, old, vel[ids], duration, sp, prev[ids]))
            sd_g = np.sqrt(np.maximum(0, (P @ self.covs[1] * P).sum(axis=1)))
            lower = (
                self.tolerance(after)
                - np.linalg.norm(old, axis=1)
                + (P @ self.weights[1])[:, 0]
                - self.width * sd_g
            )
            if i == 0 or self.method != "joint1":
                eligible[ids] &= lower >= radius[ids]
            if feats is not None:
                feats[ids, i] = P
            change = P @ self.weights[0]
            sd_f = np.sqrt(np.maximum(0, (P @ self.covs[0] * P).sum(axis=1)))
            # Empirical unit-gain tracking-error propagation, Euclidean error in three axes.
            radius[ids] += self.width * np.sqrt(3) * sd_f
            vel[ids] = (self.target(after) - self.target(start) + change) / (
                duration[:, None] * CONTROL_MS / 1000
            )
            error[ids] = old + change
            pos[ids] = after
            elapsed[ids] += duration
            prev[ids] = sp
        ids = np.flatnonzero(eligible)
        if not len(ids):
            return []
        if self.mode == "eval":
            cost = elapsed[ids] + (end - pos[ids]) / max(SPEEDS)
            best = ids[np.argmin(cost)]
        elif self.method == "random4":
            best = self.rng.choice(ids)
        else:
            f, g = [joint_info(feats[ids], cv) for cv in self.covs]
            a = 0.45
            best = ids[
                np.argmax(
                    2 * np.sqrt(np.maximum(g, 0))
                    + 2 * a * sum(a**k for k in range(3)) * np.sqrt(np.maximum(f, 0))
                )
            ]
        return PLANS[best].tolist()

    def observe(self, obs, speed, after_xyz, after_pos, after_tick):
        e0 = obs["xyz"] - self.target(obs["pos"])
        e1 = after_xyz - self.target(after_pos)
        x = self.feature(obs, speed, min(obs["end"], obs["close"]))
        y = np.r_[e1 - e0, np.linalg.norm(e0) - np.linalg.norm(e1)]
        near = self.close - after_pos <= 10
        self.samples.append([*x, *y, float(near), np.linalg.norm(e1)])
        if self.method != "nominal":
            self.sqerr.append(float(np.sum((phi(x) @ self.weights[0] - y[:3]) ** 2)))
            self.bad.append(bool(np.linalg.norm(e1) > self.tolerance(after_pos)))
        self.previous = speed

    def metrics(self):
        full = [self.bad[i : i + 4] for i in self.starts if i + 4 <= len(self.bad)]
        return dict(
            plans=len(self.starts),
            selected=self.selected,
            fallback=self.fallback,
            revoked=self.revoked,
            query_windows=len(full),
            violations=sum(any(w) for w in full),
            delayed=sum(not w[0] and any(w[1:]) for w in full),
            steps=len(self.sqerr),
            sse=sum(self.sqerr),
        )


class HorizonTracker(Tracker):
    """Enumerate safe speed sequences by expanding only surviving prefixes."""

    def __init__(self, horizon, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizon = horizon

    def plan(self, obs, end):
        speeds = np.asarray(SPEEDS)
        pos = np.array([obs["pos"]], dtype=float)
        error = np.asarray([obs["xyz"] - self.target(obs["pos"])])
        velocity = np.asarray([obs["velocity"]])
        previous = np.array([self.previous])
        radius = np.zeros(1)
        elapsed = np.zeros(1)
        # Base-4 codes preserve the tie order of itertools.product(SPEEDS).
        codes = np.zeros(1, dtype=int)
        training = self.mode == "train"
        if training:
            features = np.zeros((1, 0, 32))
        assert len(obs["ticks"]) == self.horizon
        for depth, ticks in enumerate(obs["ticks"]):
            parent, choice = np.nonzero((pos[:, None] < end) | (speeds == 1.0))
            start = pos[parent]
            active = start < end
            speed = speeds[choice]
            duration = np.minimum(ticks, np.ceil((end - start) / speed - 1e-10)).astype(int)
            after = np.minimum(end, np.round((start + duration * speed) * 100) / 100)
            P = np.zeros((len(parent), 32))
            P[active] = phi(
                self.x(
                    start[active],
                    error[parent[active]],
                    velocity[parent[active]],
                    duration[active],
                    speed[active],
                    previous[parent[active]],
                )
            )
            sd_g = np.sqrt(np.maximum(0.0, ((P @ self.covs[1]) * P).sum(axis=1)))
            lower = (
                self.tolerance(after)
                - np.linalg.norm(error[parent], axis=1)
                + (P @ self.weights[1])[:, 0]
                - self.width * sd_g
            )
            keep = ~active | (lower >= radius[parent])
            if not keep.any():
                return []
            parent, choice, P = parent[keep], choice[keep], P[keep]
            start, pos, duration = start[keep], after[keep], duration[keep]
            codes = codes[parent] * len(speeds) + choice
            elapsed = elapsed[parent] + duration
            if training:
                features = np.concatenate((features[parent], P[:, None, :]), axis=1)
            if depth + 1 < self.horizon:
                change = P @ self.weights[0]
                sd_f = np.sqrt(np.maximum(0.0, ((P @ self.covs[0]) * P).sum(axis=1)))
                radius = radius[parent] + self.width * np.sqrt(3) * sd_f
                velocity = (self.target(pos) - self.target(start) + change) / (
                    np.maximum(duration, 1)[:, None] * CONTROL_MS / 1000
                )
                error = error[parent] + change
                previous = speeds[choice]
        if training:
            # Batch leaf scoring to bound memory for the 4**8 candidate sequences.
            scores = np.empty(len(codes))
            a = 0.45
            weight = a * sum(a**k for k in range(self.horizon - 1))
            for first in range(0, len(codes), 512):
                batch = slice(first, first + 512)
                f, g = (joint_info(features[batch], cov) for cov in self.covs)
                scores[batch] = 2 * np.sqrt(np.maximum(g, 0)) + 2 * weight * np.sqrt(
                    np.maximum(f, 0)
                )
            best = np.argmax(scores)
        else:
            best = np.argmin(elapsed + (end - pos) / max(SPEEDS))
        code = int(codes[best])
        return [
            SPEEDS[(code // len(speeds) ** i) % len(speeds)] for i in reversed(range(self.horizon))
        ]

    def metrics(self):
        metrics = super().metrics()  # Common four-command window for comparison with m=4.
        for name, starts, width in [
            ("native", self.starts, self.horizon),
            ("all4", range(len(self.bad)), 4),
        ]:
            windows = [self.bad[i : i + width] for i in starts if i + width <= len(self.bad)]
            metrics[name + "_windows"] = len(windows)
            metrics[name + "_violations"] = sum(any(w) for w in windows)
            metrics[name + "_delayed"] = sum(not w[0] and any(w[1:]) for w in windows)
        return metrics
