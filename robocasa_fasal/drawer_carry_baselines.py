"""SAIL-ASM demonstration replay and RoboPace counter-proximity carry rules."""

import mujoco
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from .drawer_carry_experiment import CarryRecorder
from .drawer_carry_policy import CarryPolicy
from .drawer_gp import demo_kinematics


# SAIL's released waypoint and precision-label defaults; see DRAWER_CARRY_BASELINES.md.
POSE_ERROR = 0.005  # AWE sums translation error in metres and rotation error in radians.
CLUSTER_RADIUS_M = 0.025
MIN_NEIGHBORS = 3
COUNTER_DISTANCE_M = 0.02


@njit(cache=True)
def segment_fits(positions, quats, start, end, tolerance):
    """Bound point-to-segment translation error plus time-interpolated angular error."""
    chord = positions[end] - positions[start]
    squared_length = chord @ chord
    first, last = quats[start], quats[end]
    dot = first @ last
    if dot < 0:
        last, dot = -last, -dot
    angle = np.arccos(min(1.0, dot))
    for frame in range(start + 1, end):
        offset = positions[frame] - positions[start]
        projection = (
            min(1.0, max(0.0, (offset @ chord) / squared_length)) if squared_length else 0.0
        )
        translation = np.linalg.norm(offset - projection * chord)
        if translation > tolerance:
            return False
        fraction = (frame - start) / (end - start)
        if angle < 1e-7:
            expected = first * (1 - fraction) + last * fraction
        else:
            expected = (
                np.sin((1 - fraction) * angle) * first + np.sin(fraction * angle) * last
            ) / np.sin(angle)
        similarity = min(1.0, abs(expected @ quats[frame]) / np.linalg.norm(expected))
        if translation + 2 * np.arccos(similarity) > tolerance:
            return False
    return True


@njit(cache=True)
def pose_waypoints(positions, quats, anchors, tolerance):
    """Shortest valid polyline through mandatory frames, with earliest predecessor on ties."""
    n = len(positions)
    counts = np.full(n, n + 1)
    counts[0] = 1
    previous = np.zeros(n, dtype=np.int64)
    for span in range(1, len(anchors)):
        for end in range(anchors[span - 1] + 1, anchors[span] + 1):
            for start in range(anchors[span - 1], end):
                if counts[start] + 1 < counts[end] and segment_fits(
                    positions, quats, start, end, tolerance
                ):
                    counts[end] = counts[start] + 1
                    previous[end] = start
    waypoints = np.empty(counts[-1], dtype=np.int64)
    frame = n - 1
    for i in range(len(waypoints) - 1, -1, -1):
        waypoints[i] = frame
        frame = previous[frame]
    return waypoints


def precision_labels(positions, waypoints, radius_m=CLUSTER_RADIUS_M):
    # For binary DBSCAN membership we only need core points and their neighbours.
    # A cluster identifier is unnecessary, even when two adjacent points are in different clusters.
    neighbors = cdist(positions[waypoints], positions[waypoints]) <= radius_m
    core = neighbors.sum(axis=1) >= MIN_NEIGHBORS
    clustered = neighbors[:, core].any(axis=1)
    labels = np.zeros(len(positions), dtype=bool)
    labels[waypoints] = clustered
    for i in np.flatnonzero(clustered[:-1] & clustered[1:]):
        labels[waypoints[i] : waypoints[i + 1] + 1] = True
    return labels


def reference_precision(env, site, demo, length, ends, radius_m=CLUSTER_RADIUS_M, folder=None):
    positions, quats = np.empty((length, 3)), np.empty((length, 4))
    for frame, data in zip(range(length), demo_kinematics(env, demo, length, folder)):
        positions[frame] = data.site_xpos[site]
        mujoco.mju_mat2Quat(quats[frame], data.site_xmat[site])
    # Keep the last action frame before each gripper or controller-mode switch.
    anchors = np.unique(np.r_[0, ends - 1])
    waypoints = pose_waypoints(positions, quats, anchors, POSE_ERROR)
    return precision_labels(positions, waypoints, radius_m)


class SailReplay(CarryRecorder):
    radius_m = CLUSTER_RADIUS_M
    reference_folder = None
    fast_speed = 1.25

    def reset(self, env, monitor, demo, close, length):
        super().reset(env, monitor, demo, close, length)
        self.demo, self.length = demo, length
        self.labels = None
        self.decisions = []

    def select(self, obs):
        self.sample(obs)
        if self.labels is None:
            self.labels = reference_precision(
                self.env,
                self.monitor.site,
                self.demo,
                self.length,
                obs["path_ends"],
                self.radius_m,
                self.reference_folder,
            )
        critical = bool(self.labels[int(obs["pos"])])
        speed = 1.0 if critical else self.fast_speed
        self.decisions.append(
            dict(tick=obs["tick"], frame=obs["pos"], critical=critical, speed=speed)
        )
        return speed


class CounterProximity(CarryRecorder):
    threshold_m = COUNTER_DISTANCE_M
    fast_speed = 1.25

    def reset(self, env, monitor, demo, close, length):
        super().reset(env, monitor, demo, close, length)
        model = env.sim.model
        self.model, self.data = model._model, env.sim.data._data
        self.hand = [
            model.geom_name2id(name) for name in env.robots[0].gripper["right"].contact_geoms
        ]
        prefix = env.counter.naming_prefix + "top_"
        self.countertop = [
            model.geom_name2id(name)
            for name in env.counter.contact_geoms
            if name.startswith(prefix)
        ]
        if not self.hand or not self.countertop or min(self.hand + self.countertop) < 0:
            raise ValueError(f"Missing gripper or countertop collision geometry in demo {demo}")
        self.decisions = []

    def select(self, obs):
        self.sample(obs)
        # Positive clearance between collision surfaces, zero in contact or penetration.
        distance = min(
            mujoco.mj_geomDistance(self.model, self.data, hand, top, 10.0, None)
            for hand in self.hand
            for top in self.countertop
        )
        clearance = max(0.0, distance)
        speed = 1.0 if clearance <= self.threshold_m else self.fast_speed
        self.decisions.append(
            dict(tick=obs["tick"], frame=obs["pos"], clearance_m=clearance, speed=speed)
        )
        return speed


class BinaryCarryPolicy(CarryPolicy):
    """Reuse the fitted FA-SAL heads and planner, masking intermediate carry speeds."""

    def accepted(self, state):
        allowed = super().accepted(state)
        allowed[1:-1] = False
        return allowed
