"""Four macro-actions with substep checks and a contact-based completion test."""

import numpy as np
from shelf_scene import DT, FRONT, LIFT, OFFSET, SHELF_Z, START, HAND_Y

PHASES = ("approach", "grasp", "lift", "extract")
SPEEDS = np.array([0.08, 0.16, 0.28, 0.40])
HOLD_SECONDS = 0.50
HOLD_STEPS = round(HOLD_SECONDS / DT)
HOLD_TARGET = np.array([START - 0.055, HAND_Y + 0.085, SHELF_Z + 0.12])
HOLD_TOLERANCE = np.array([0.085, 0.065, 0.045])
HOLD_SCALE_M = 0.020
LIFT_SUCCESS_Z = SHELF_Z + 0.055 + 0.035


def hold_sample_margin(center, extent, contacts, twist, hold_scale_m=HOLD_SCALE_M):
    """Signed fraction of the limiting hold tolerance for one physics sample."""
    if not contacts:
        return -1.0
    pose = np.min((HOLD_TOLERANCE - np.abs(center - HOLD_TARGET)) / HOLD_TOLERANCE)
    strict = min(
        (FRONT - extent) / hold_scale_m,
        (0.015 - np.linalg.norm(twist[:3])) / 0.015,
        (0.25 - np.linalg.norm(twist[3:])) / 0.25,
    )
    # The opening and speed limits are strict, the target box is inclusive.
    if strict == 0.0:
        strict = -np.finfo(float).eps
    return max(-1.0, min(1.0, pose, strict))


def hold_window_margin(samples, hold_scale_m=HOLD_SCALE_M):
    """Best worst-sample margin over all complete, contiguous hold windows."""
    if len(samples) < HOLD_STEPS:
        return -hold_scale_m
    windows = np.lib.stride_tricks.sliding_window_view(samples, HOLD_STEPS)
    return hold_scale_m * float(windows.min(axis=1).max())


def post_success_margin(scene, hold_scale_m=HOLD_SCALE_M):
    """Measure one extra stable window for training after official completion."""
    goal = scene.reference(scene.target_x, scene.target_z)
    addr = int(scene.m.joint("object_free_joint").dofadr[0])
    margin = np.inf
    for _ in range(HOLD_STEPS):
        scene.step(goal, 1.0)
        extent, contacts = scene.metrics()
        center = scene.d.xpos[scene.can]
        twist = scene.d.qvel[addr : addr + 6]
        margin = min(
            margin,
            center[2] - (SHELF_Z + 0.072),
            hold_scale_m * hold_sample_margin(center, extent, contacts, twist, hold_scale_m),
        )
    return float(margin)


def phase_result(
    stage, min_height_margin, final_z, contacts, hold_margin, hold_scale_m=HOLD_SCALE_M
):
    """The sign of the GP observation and the recorded phase outcome agree."""
    if min_height_margin < 0:
        return "drop", min_height_margin
    if stage in (1, 2) and not contacts:
        return ("missed_grasp" if stage == 1 else "lift_failed"), -hold_scale_m
    if stage == 2:
        margin = min(min_height_margin, final_z - LIFT_SUCCESS_Z)
        return ("ok" if margin >= 0 else "lift_failed"), margin
    if stage == 3:
        return ("ok" if hold_margin >= 0 else "hold_failed"), min(min_height_margin, hold_margin)
    return "ok", min_height_margin


def execute(s, stage, speed, trace=None, on_frame=None, *, hold_scale_m=HOLD_SCALE_M):
    start_time = s.elapsed
    drop_height = SHELF_Z + (0.072 if stage == 3 else 0.0)
    min_height_margin = np.inf
    hold = 0
    longest_hold = 0
    hold_samples = []
    peak_tracking = 0.0
    if stage == 0:
        moves = [(s.depth - 0.070, 0.0, 0.0, 0.0)]
    elif stage == 1:
        # Fingers always close on the same schedule after the final approach.
        moves = [(s.depth, 0.0, 0.0, 0.20), (s.depth, 0.0, 1.0, 0.65)]
    elif stage == 2:
        moves = [(s.depth, LIFT, 1.0, 0.15)]
    else:
        moves = [(START, LIFT, 1.0, 2.0)]
    for end_x, end_z, close, dwell in moves:
        x0, z0 = s.target_x, s.target_z
        n = int(np.ceil(np.hypot(end_x - x0, end_z - z0) / (speed * DT)))
        # Cache the joint references for this straight segment.
        knots = np.arange(0, n + 10, 10)
        if n:
            refs = [
                s.reference(x0 + (end_x - x0) * min(k / n, 1), z0 + (end_z - z0) * min(k / n, 1))
                for k in knots
            ]
        final = s.reference(end_x, end_z)
        for k in range(1, n + round(dwell / DT) + 1):
            fraction = min(1, k / max(1, n))
            s.target_x = x0 + (end_x - x0) * fraction
            s.target_z = z0 + (end_z - z0) * fraction
            if k < n:
                index, rem = divmod(k, 10)
                q = refs[index] + (refs[index + 1] - refs[index]) * rem / 10
            else:
                q = final
            s.step(q, close)
            if on_frame is not None and s.elapsed % 20 == 0:
                on_frame(stage)
            extent, contacts = s.metrics()
            center = s.d.xpos[s.can]
            point = s.d.xpos[s.palm] + s.d.xmat[s.palm].reshape(3, 3) @ np.array(
                [OFFSET[1], OFFSET[2], OFFSET[0]]
            )
            peak_tracking = max(peak_tracking, abs(s.target_x - point[0]))
            if trace is not None and s.elapsed % 10 == 0:
                trace.append((s.elapsed * DT, stage, speed, *center, point[0], contacts, extent))
            min_height_margin = min(min_height_margin, center[2] - drop_height)
            if min_height_margin < 0:
                break
            if stage == 3:
                twist = s.d.qvel[s.m.joint("object_free_joint").dofadr[0] :][:6]
                sample = hold_sample_margin(center, extent, contacts, twist, hold_scale_m)
                hold_samples.append(sample)
                hold = hold + 1 if sample >= 0 else 0
                longest_hold = max(longest_hold, hold)
                if hold >= HOLD_STEPS:
                    break
        if min_height_margin < 0:
            break
    hold_margin = hold_window_margin(hold_samples, hold_scale_m) if stage == 3 else None
    outcome, safety_margin = phase_result(
        stage, min_height_margin, s.d.xpos[s.can, 2], contacts, hold_margin, hold_scale_m
    )
    return dict(
        status=outcome,
        seconds=(s.elapsed - start_time) * DT,
        min_height_margin_m=min_height_margin,
        hold_margin_m=hold_margin,
        max_stable_hold_s=longest_hold * DT if stage == 3 else None,
        safety_margin=safety_margin,
        tracking=peak_tracking,
        can_x=s.d.xpos[s.can, 0],
        can_z=s.d.xpos[s.can, 2],
        contacts=contacts,
    )
