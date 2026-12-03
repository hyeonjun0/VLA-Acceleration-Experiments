"""Explicit baseline-compatible soft-stop envelope and true held-target semantics."""

import copy
import numpy as np


def hold_reference(held, initial=None):
    source = held if held is not None else initial
    if source is None:
        raise ValueError("No existing target to hold")
    result = copy.deepcopy(source)
    for part, fields in result.items():
        if "gripper" in part:
            continue
        for key, value in fields.items():
            if key in ("goal_vel", "goal_qvel"):
                fields[key] = np.zeros_like(value)
    return result


def baseline_soft_envelope(cal, native_q):
    result = copy.deepcopy(cal)
    ranges = np.asarray(cal["joint_ranges"])
    q = np.asarray(native_q)
    if q.ndim != 2 or q.shape[1] != len(ranges) or not np.isfinite(q).all():
        raise ValueError("Invalid baseline q")
    model_ranges = np.asarray(cal.get("model_joint_ranges", ranges))
    result["model_joint_ranges"] = model_ranges.tolist()
    result["joint_ranges"] = np.column_stack(
        [np.minimum(ranges[:, 0], q.min(axis=0)), np.maximum(ranges[:, 1], q.max(axis=0))]
    ).tolist()
    result["position_limit_interpretation"] = (
        "MuJoCo soft model stops: calibrated native seed-0 excursion envelope plus unchanged 1e-4 rad tolerance; not certified hardware limits."
    )
    result["native_excursion_beyond_model_rad"] = np.maximum(
        0,
        np.maximum(
            model_ranges[:, 0] - np.asarray(result["joint_ranges"])[:, 0],
            np.asarray(result["joint_ranges"])[:, 1] - model_ranges[:, 1],
        ),
    ).tolist()
    return result
