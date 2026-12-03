"""Paper components with explicit RoboTwin adaptations; see protocol.json.

Only arm coordinates are retimed/scaled. Grippers follow source progress.
TOPPRA limits are simulator configuration, never certified hardware limits.
"""

from dataclasses import dataclass, field
import itertools
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

ARMS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPS = np.array([6, 13])


class PlanInfeasible(ValueError):
    """A well-formed prediction has no verified admissible adapted plan."""


@dataclass
class Plan:
    times: np.ndarray
    q: np.ndarray
    source: np.ndarray
    metadata: dict = field(default_factory=dict)
    # For TOPPRA these retain the exact cubic path and constant-acceleration
    # time parametrization; command evaluation does not linearize that path.
    path_knots: np.ndarray | None = None
    path_coeff: np.ndarray | None = None
    path_grid: np.ndarray | None = None
    path_speed: np.ndarray | None = None
    gripper_knots: np.ndarray | None = None
    gripper_values: np.ndarray | None = None
    source_knots: np.ndarray | None = None

    def __post_init__(self):
        self.times = np.asarray(self.times, float)
        self.q = np.asarray(self.q, float)
        self.source = np.asarray(self.source, float)
        if len(self.times) < 2 or self.q.shape != (len(self.times), 14):
            raise ValueError("Invalid plan shape")
        if not np.all(np.diff(self.times) > 0) or not np.all(np.isfinite(self.q)):
            raise ValueError("Invalid plan")

    @property
    def duration(self):
        return float(self.times[-1])

    def sample(self, t):
        if t < 0 or t > self.duration + 1e-9:
            return None
        t = min(t, self.duration)
        i = min(int(np.searchsorted(self.times, t, side="right") - 1), len(self.times) - 2)
        dt = self.times[i + 1] - self.times[i]
        w = (t - self.times[i]) / dt
        if self.path_coeff is None:
            return (1 - w) * self.q[i] + w * self.q[i + 1], float(
                (1 - w) * self.source[i] + w * self.source[i + 1]
            )
        d = t - self.times[i]
        v0, v1 = self.path_speed[i : i + 2]
        s = self.path_grid[i] + v0 * d + 0.5 * (v1 - v0) / dt * d * d
        s = float(np.clip(s, self.path_grid[i], self.path_grid[i + 1]))
        k = min(
            int(np.searchsorted(self.path_knots, s, side="right") - 1), len(self.path_knots) - 2
        )
        x = s - self.path_knots[k]
        c = self.path_coeff[:, k]
        arm = ((c[0] * x + c[1]) * x + c[2]) * x + c[3]
        q = np.empty(14)
        q[ARMS] = arm
        q[GRIPS] = [np.interp(s, self.gripper_knots, self.gripper_values[:, j]) for j in range(2)]
        u = np.interp(s, self.gripper_knots, self.source_knots)
        return q, float(u)

    def save(self, path):
        import json

        fields = {k: v for k, v in self.__dict__.items() if v is not None and k != "metadata"}
        np.savez_compressed(path, **fields, metadata=json.dumps(self.metadata, allow_nan=False))

    @classmethod
    def load(cls, path):
        import json

        with np.load(path, allow_pickle=False) as f:
            args = {k: f[k] for k in f.files if k != "metadata"}
            return cls(**args, metadata=json.loads(str(f["metadata"])))


def validate_position_bounds(plan, limits, tolerance=1e-8):
    """Check every cubic extremum, including between the TOPPRA mesh points.

    Position bounds constrain geometry, independently of its time scaling.
    Never clip a polynomial or change the actuator's existing rejection rule.
    """
    limits = np.asarray(limits, float)
    if (
        limits.shape != (12, 2)
        or not np.all(np.isfinite(limits))
        or np.any(limits[:, 0] > limits[:, 1])
    ):
        raise ValueError("Invalid arm position limits")
    low = np.min(plan.q[:, ARMS], axis=0)
    high = np.max(plan.q[:, ARMS], axis=0)
    if plan.path_coeff is not None:
        for k, h in enumerate(np.diff(plan.path_knots)):
            for j in range(12):
                c = plan.path_coeff[:, k, j]
                if not np.all(np.isfinite(c)):
                    raise PlanInfeasible("Nonfinite cubic path")
                roots = np.roots([3 * c[0], 2 * c[1], c[2]])
                candidates = [0.0, float(h)] + [
                    float(z.real) for z in roots if abs(z.imag) < 1e-9 and 0 < z.real < h
                ]
                values = np.polyval(c, candidates)
                low[j] = min(low[j], float(np.min(values)))
                high[j] = max(high[j], float(np.max(values)))
    bad = np.flatnonzero((low < limits[:, 0] - tolerance) | (high > limits[:, 1] + tolerance))
    if len(bad):
        raise PlanInfeasible(
            "Continuous position bounds violation: "
            + str(
                [
                    dict(
                        arm_index=int(j),
                        action_index=int(ARMS[j]),
                        minimum=float(low[j]),
                        maximum=float(high[j]),
                        limits=limits[j].tolist(),
                    )
                    for j in bad
                ]
            )
        )
    return dict(
        method="analytic_cubic_extrema_and_linear_endpoints",
        minimum=low.tolist(),
        maximum=high.tolist(),
        limits=limits.tolist(),
        tolerance=tolerance,
        passed=True,
    )


def uniform(q, s=1, hz=30):
    q = np.asarray(q, float)
    return Plan(
        np.arange(len(q)) / hz / s,
        q,
        np.arange(len(q)),
        {"method": "B0" if s == 1 else "B1", "requested_speed": s},
    )


def awe_waypoints(poses, grip, threshold=0.005):
    """AWE's published DP recurrence, predicted poses substituted for demos.

    Matches lucys0/awe dp_waypoint_selection's recurrence and mandatory points.
    Geometry uses max(position-segment distance + SLERP angular error).
    Degenerate segments use distance to their endpoint instead of 0/0.
    Native continuous grippers are binarized at 0.5 for event detection only.
    """
    n = len(poses)
    p = poses[:, :3]
    rot = Rotation.from_quat(poses[:, 3:])
    events = np.flatnonzero(np.diff(np.asarray(grip) >= 0.5) != 0).tolist()
    mandatory = sorted(set(events + [n - 1]))
    memo = {i: (0, []) for i in range(n)}
    memo[1] = (1, [1])
    # Precompute every segment's error once (the official code recomputes it).
    errors = np.zeros((n, n))
    for a in range(n - 1):
        for b in range(a + 1, n):
            v = p[b] - p[a]
            d = np.dot(v, v)
            pts = p[a:b]
            u = np.clip((pts - p[a]) @ v / d, 0, 1) if d > 1e-24 else np.zeros(b - a)
            perr = np.linalg.norm(pts - (p[a] + u[:, None] * v), axis=1)
            rpred = Slerp([0, 1], Rotation.from_quat(poses[[a, b], 3:]))(np.arange(b - a) / (b - a))
            rerr = (rpred * rot[a:b].inv()).magnitude()
            errors[a, b] = np.max(perr + rerr)
    if threshold < max(errors[i, i + 1] for i in range(n - 1)):
        return list(range(1, n))
    for i in range(1, n):
        count = float("inf")
        best = []
        for k in range(1, i):
            points = [k] + [j for j in mandatory if k < j < i] + [i]
            err = max(errors[a, b] for a, b in zip(points[:-1], points[1:]))
            if err < threshold and 1 + memo[k - 1][0] < count:
                count = 1 + memo[k - 1][0]
                best = memo[k - 1][1] + [i]
        memo[i] = (count, best)
    return sorted(set(memo[n - 1][1] + mandatory))


def sail(q, poses, s, hz=30):
    from sklearn.cluster import DBSCAN

    q = np.asarray(q, float)
    n = len(q)
    critical = np.zeros(n, bool)
    waypoints = []
    for side in range(2):
        wp = awe_waypoints(poses[:, side], q[:, GRIPS[side]])
        labels = DBSCAN(eps=0.025, min_samples=3).fit_predict(poses[wp, side, :3])
        for k, i in enumerate(wp):
            if labels[k] >= 0:
                critical[i] = True
            # Official SAIL fills when both are clustered, even across labels.
            if k + 1 < len(wp) and labels[k] >= 0 and labels[k + 1] >= 0:
                critical[i : wp[k + 1] + 1] = True
        events = np.flatnonzero(np.diff(q[:, GRIPS[side]] >= 0.5) != 0)
        critical[events] = True
        critical[np.minimum(events + 1, n - 1)] = True
        waypoints.append(wp)
    intervals = np.where(critical[:-1] | critical[1:], 1.0, 1.0 / s) / hz
    return Plan(
        np.r_[0, np.cumsum(intervals)],
        q,
        np.arange(n),
        dict(
            method="B2_SAIL_ASM_inspired_online",
            requested_speed=s,
            critical=critical.tolist(),
            waypoints=waypoints,
            awe_error=0.005,
            dbscan_eps_m=0.025,
            dbscan_min_samples=3,
            gripper_event_threshold=0.5,
            c_slow=1.0,
            c_fast=1.0 / s,
            predicted_pose_not_demonstration=True,
        ),
    )


def freespeed_delta(delta, grip, rho):
    """Eqs 2-6 on Cartesian deltas. Explicit resampling convention below."""
    delta = np.asarray(delta, float)
    h = len(delta)
    norm = np.linalg.norm(delta[:, :3], axis=1)
    denom = norm[:-1] * norm[1:]
    valid = denom > 1e-20
    # Paper leaves zero increments undefined: zero/zero pairs ignored; a
    # moving/stationary transition is conservatively assigned CI=1.
    ci = np.zeros(h - 1)
    ci[valid] = 1 - np.clip(
        np.sum(delta[:-1, :3] * delta[1:, :3], axis=1)[valid] / denom[valid], -1, 1
    )
    ci[(norm[:-1] > 1e-10) != (norm[1:] > 1e-10)] = 1
    inconsistency = float(ci.max(initial=0))
    if rho == 1:
        factor = 1.0
    elif rho > 1:
        factor = 1 + (0.9 * rho - 1) * np.exp(-50 * inconsistency)
    else:
        raise ValueError("Only requested acceleration settings are registered")
    m = max(2, int(np.floor(h / rho + 0.5)))
    index = np.minimum(np.arange(m) * rho, h - 1)
    out = np.column_stack([np.interp(index, np.arange(h), delta[:, j]) for j in range(6)]) * factor
    g = np.interp(index, np.arange(h), grip)
    return (
        out,
        g,
        index,
        dict(
            ci=inconsistency,
            factor=float(factor),
            zero_pair_convention="ignore_zero_zero_transition_ci_1",
            resampling="zero_based_stride_linear_endpoint_clamp_half_up_length",
            lambda_ci=50.0,
        ),
    )


def freespeed(q, anchor, kin, s, hz=30):
    """Cartesian delta core plus sequential FK/IK adaptation to absolute q.

    This is explicitly B3_Cartesian_FK_IK_adapted, not an unmodified delta
    controller reproduction. IK failure rejects the adaptation, never clips.
    """
    poses = kin.poses(np.vstack([anchor, q]))
    converted = []
    meta = []
    for side in range(2):
        p = poses[:, side, :3]
        r = Rotation.from_quat(poses[:, side, 3:])
        # Translation and rotation in articulation base axes, left composed.
        delta = np.c_[np.diff(p, axis=0), (r[1:] * r[:-1].inv()).as_rotvec()]
        delta, g, index, info = freespeed_delta(delta, np.asarray(q)[:, GRIPS[side]], s)
        out = []
        pos = p[0].copy()
        rot = r[0]
        for d in delta:
            pos = pos + d[:3]
            rot = Rotation.from_rotvec(d[3:]) * rot
            out.append(np.r_[pos, rot.as_quat()])
        converted.append((np.asarray(out), g))
        meta.append(info)
    target = np.stack([a[0] for a in converted], axis=1)
    grips = np.stack([a[1] for a in converted], axis=1)
    values, ikerr = kin.inverse(target, grips, anchor)
    return Plan(
        np.arange(len(values)) / hz,
        values,
        index,
        dict(
            method="B3_FreeSpeed_Cartesian_FK_IK_adapted",
            requested_speed=s,
            arms=meta,
            ik_max_residual=ikerr,
            rho_1_25_extrapolated=s == 1.25,
            rotation_composition="base_frame_left",
            path_preserving=False,
        ),
    )


def contact_gate(critical, source, radius=4):
    critical = np.asarray(critical, bool)
    source = np.asarray(source, float)
    if not np.any(critical):
        return np.zeros(len(source))
    distance = np.min(np.abs(source[:, None] - source[critical][None, :]), axis=1)
    return np.where(
        distance < radius, 0.5 * (1 + np.cos(np.pi * np.minimum(distance, radius) / radius)), 0
    )


def topp(
    q,
    anchor,
    velocity,
    s,
    vmax,
    amax,
    kin=None,
    method="B5",
    hz=30,
    _grid_per_waypoint=8,
    _bridge_s=None,
    _bridge_attempt=0,
    position_limits=None,
):
    if method == "B5" and position_limits is None:
        raise ValueError("B5 requires measured simulator joint position limits")
    import toppra as ta
    from toppra import constraint, algorithm

    q = np.asarray(q, float)
    anchor = np.asarray(anchor, float)
    positions = np.vstack([anchor, q])
    knots = np.arange(len(positions)) / hz
    if method == "B5":
        bridge_s = 1 / hz if _bridge_s is None else float(_bridge_s)
        knots = np.r_[0, bridge_s + np.arange(len(q)) / hz]
    bc = ((1, np.asarray(velocity, float)), (2, np.zeros(12)))
    spline = ta.SplineInterpolator(knots, positions[:, ARMS], bc_type=bc)
    cs = CubicSpline(knots, positions[:, ARMS], bc_type=bc)
    # One construction avoids near-duplicate floating-point knots (their tiny
    # ds can cause huge reconstructed accelerations despite a solver success).
    grid = np.concatenate(
        [
            np.linspace(a, b, _grid_per_waypoint, endpoint=False)
            for a, b in zip(knots[:-1], knots[1:])
        ]
        + [knots[-1:]]
    )
    vmax = np.asarray(vmax, float)
    amax = np.asarray(amax, float)
    metadata = dict(
        method=method,
        requested_speed=s,
        limit_scope="simulator_configuration_not_hardware",
        requested_speed_mapping="upper_bound_on_nominal_path_speed",
        torque_constraints=False,
        grid_per_waypoint=_grid_per_waypoint,
    )
    gates = np.zeros(len(knots))
    ell = np.zeros(len(knots))
    if method == "B4a":
        if kin is None:
            raise ValueError("Geometry required")
        critical, bodies, distances = kin.contact_geometry(positions)
        gates = contact_gate(critical, np.arange(len(positions)))
        chords = np.max(np.linalg.norm(np.diff(bodies, axis=0), axis=-1), axis=1) * hz
        ell[:-1] = np.maximum(ell[:-1], chords)
        ell[1:] = np.maximum(ell[1:], chords)
        metadata.update(
            critical=critical.tolist(),
            gate=gates.tolist(),
            contact_distances=distances,
            contact_speed_m_s=0.02,
            geometry_only=True,
            stc=False,
            sigma=0.9,
            transition="shared_K4_hold_no_RoboPace_blend",
            adaptation="absolute_joint_path_no_IK_dwell_compression_or_own_source_step_replan",
        )
        vmax = vmax * 0.9
        amax = amax * 0.9**2

    def ceiling(x):
        v = vmax.copy()
        if method == "B4a":
            g = np.interp(x, knots, gates)
            l = np.interp(x, knots, ell)
            if l > 1e-12:
                v = (1 - g) * v + g * np.minimum(v, 0.02 * np.abs(cs(x, 1)) / l)
        return np.c_[-np.maximum(v, 1e-12), np.maximum(v, 1e-12)]

    constraints = [
        constraint.JointVelocityConstraintVarying(ceiling),
        constraint.JointAccelerationConstraint(
            np.c_[-amax, amax], discretization_scheme=constraint.DiscretizationType.Interpolation
        ),
    ]

    class RateCap(constraint.LinearConstraint):
        def __init__(self):
            super().__init__()
            self.dof = 12

        def compute_constraint_params(self, path, gridpoints):
            return None, None, None, None, None, None, np.tile([0, s * s], (len(gridpoints), 1))

    constraints.append(RateCap())

    class TerminalRange(algorithm.TOPPRA):
        def compute_controllable_sets(self, sdmin, sdmax):
            return super().compute_controllable_sets(0, 1)

    if method == "B5":
        solver = TerminalRange(constraints, spline, gridpoints=grid, solver_wrapper="seidel")
        entry = 0.0 if np.max(np.abs(velocity)) <= 1e-8 else 1.0
        _, speed, _, sets = solver.compute_parameterization(entry, 1, return_data=True)
        metadata.update(
            implementation_version="B5_v3_position_bounds_20261017",
            entry_path_speed=entry,
            terminal_range=[0, 1],
            boundary="rest_zero_rate_or_measured_velocity_with_adaptive_connector",
            bridge_parameter_s=bridge_s,
            bridge_attempt=_bridge_attempt,
            controllable_start_squared=sets[0].tolist(),
            entry_velocity_error=float(np.max(np.abs(cs(0, 1) * entry - velocity))),
        )
        if (speed is None or not np.all(np.isfinite(speed))) and entry > 0 and _bridge_attempt < 7:
            return topp(
                q,
                anchor,
                velocity,
                s,
                vmax,
                amax,
                kin,
                method,
                hz,
                _grid_per_waypoint,
                bridge_s * 2,
                _bridge_attempt + 1,
                position_limits,
            )
    else:
        solver = algorithm.TOPPRA(constraints, spline, gridpoints=grid, solver_wrapper="seidel")

        def max_rate(x):
            deriv = np.abs(cs(x, 1))
            idx = deriv > 1e-12
            return min(s, float(np.min(ceiling(x)[idx, 1] / deriv[idx])) if np.any(idx) else s)

        tangent = cs(0, 1)
        den = np.dot(tangent, tangent)
        start = np.clip(
            np.dot(tangent, velocity) / den if den > 1e-20 else 0, 0, 0.99 * max_rate(0)
        )
        speed = None
        attempts = []
        for f in [1.0, 0.75, 0.5, 0.25, 0.0]:
            end = 0.99 * max_rate(knots[-1]) * f
            _, candidate, _ = solver.compute_parameterization(float(start), float(end))
            attempts.append(end)
            if candidate is not None and np.all(np.isfinite(candidate)):
                speed = candidate
                break
        metadata.update(entry_path_speed=float(start), terminal_attempts=attempts)
    if speed is None or not np.all(np.isfinite(speed)):
        if method == "B5":
            raise PlanInfeasible("B5_v3 infeasible boundary: " + str(metadata))
        raise PlanInfeasible("TOPPRA infeasible")
    den = speed[:-1] + speed[1:]
    if np.any(den <= 1e-14):
        raise PlanInfeasible("TOPPRA zero progress")
    times = np.r_[0, np.cumsum(2 * np.diff(grid) / den)]
    values = np.zeros((len(grid), 14))
    values[:, ARMS] = cs(grid)
    values[:, GRIPS] = np.column_stack([np.interp(grid, knots, positions[:, i]) for i in GRIPS])
    source = np.interp(grid, knots, np.maximum(0, np.arange(len(positions)) - 1))
    metadata["terminal_path_speed"] = float(speed[-1])
    plan = Plan(
        times,
        values,
        source,
        metadata,
        knots,
        cs.c,
        grid,
        speed,
        knots,
        positions[:, GRIPS],
        np.maximum(0, np.arange(len(positions)) - 1),
    )
    if method == "B5":
        metadata["position_audit"] = validate_position_bounds(plan, position_limits)
    # Independently inspect between solver grid points, not only constraints at
    # knots. Do not execute an invalid retiming under a "feasible" label.
    max_v = max_a = 0.0
    for i in range(len(grid) - 1):
        x = np.linspace(grid[i], grid[i + 1], 5)
        a = (speed[i + 1] ** 2 - speed[i] ** 2) / (2 * (grid[i + 1] - grid[i]))
        v = np.sqrt(np.maximum(0, speed[i] ** 2 + 2 * a * (x - grid[i])))
        qv = np.abs(cs(x, 1) * v[:, None])
        qa = np.abs(cs(x, 2) * v[:, None] ** 2 + cs(x, 1) * a)
        vlimits = np.asarray([ceiling(z)[:, 1] for z in x])
        max_v = max(max_v, float(np.max(qv / np.maximum(vlimits, 1e-10))))
        max_a = max(max_a, float(np.max(qa / amax)))
    metadata.update(dense_velocity_ratio=max_v, dense_acceleration_ratio=max_a)
    if max_v > 1.01 or max_a > 1.01:
        if _grid_per_waypoint < 64:
            # Numerical mesh refinement only. Reset unscaled configured limits
            # so the RoboPace sigma factor is applied exactly once per solve.
            return topp(
                q,
                anchor,
                velocity,
                s,
                vmax / 0.9 if method == "B4a" else vmax,
                amax / (0.9**2) if method == "B4a" else amax,
                kin,
                method,
                hz,
                _grid_per_waypoint * 2,
                bridge_s if method == "B5" else None,
                _bridge_attempt,
                position_limits,
            )
        raise PlanInfeasible(f"TOPPRA dense constraint violation v={max_v:g} a={max_a:g}")
    return plan


def convex_distance(a, b, tol=1e-9):
    """GJK distance for two convex collision meshes (no vertex-distance proxy)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    def support(d):
        return a[np.argmax(a @ d)] - b[np.argmax(b @ (-d))]

    d = a.mean(0) - b.mean(0)
    if np.linalg.norm(d) < tol:
        d = np.array([1.0, 0, 0])
    simplex = [support(-d)]
    v = simplex[0]
    for _ in range(100):
        if np.dot(v, v) < tol * tol:
            return 0.0
        w = support(-v)
        if np.dot(v, v) - np.dot(v, w) < tol * max(1, np.dot(v, v)):
            return float(np.linalg.norm(v))
        points = np.asarray(simplex + [w])
        best = None
        for n in range(1, min(4, len(points)) + 1):
            for ids in itertools.combinations(range(len(points)), n):
                p = points[list(ids)]
                gram = p @ p.T
                mat = np.block([[gram, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
                weights = np.linalg.lstsq(mat, np.r_[np.zeros(n), 1.0], rcond=None)[0][:n]
                if np.any(weights < -1e-9):
                    continue
                z = weights @ p
                score = np.dot(z, z)
                if best is None or score < best[0]:
                    best = (score, z, [p[k] for k in range(n) if weights[k] > 1e-10])
        if best is None:
            raise ValueError("GJK simplex failure")
        v = best[1]
        simplex = best[2]
    raise ValueError("GJK did not converge")
