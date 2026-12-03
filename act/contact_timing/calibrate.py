"""Freeze pilot caps using seed 0 only; numerical caps are not hardware certificates."""

from pathlib import Path
import numpy as np, json, hashlib, argparse

p = argparse.ArgumentParser()
p.add_argument("--output", default="calibration.json")
p.add_argument("--timeout-from-calibration", action="store_true")
args = p.parse_args()
ROOT = Path(__file__).resolve().parent
result = {}
for task in ["OpenDrawer", "PickPlaceCounterToCabinet"]:
    p = ROOT / "native_e0" / task / "seed_0"
    z = np.load(p / "signals.npz")
    s = json.loads((p / "summary.json").read_text())
    if s["max_state_error"] > 1e-7 or s["max_branch_prediction_error"] > 1e-7:
        raise ValueError("Unverified replay")
    valid = z["finger_usable"]
    err = abs(z["finger_est"] - z["true_all_finger"])
    if err[valid].max() > 1.00001:
        raise ValueError("Finger friction bound violated in calibration")
    timeout = (
        max(250, int(np.ceil(1.25 * np.max(z["establish_age"]))))
        if args.timeout_from_calibration
        else 250
    )
    result[task] = dict(
        fmin=2.0,
        fmax=30.0,
        establish_margin=1.0,
        establish_ticks=10,
        establish_timeout_ticks=timeout,
        establishment_timeout_rule="max(250 ticks, ceil(1.25 * seed0 maximum observed establishment age))"
        if args.timeout_from_calibration
        else "initial pilot fixed 250 ticks",
        finger_contact_on=3.0,
        contact_on=2.0,
        wrench_offset=[0.0] * 6,
        v_touch=0.15,
        v_free=max(0.5, 1.25 * float(z["speed"].max())),
        braking_accel=1.0,
        approach_margin=0.01,
        latency_s=0.004,
        joint_ranges=s["joint_ranges"],
        position_tolerance=1e-4,
        velocity_caps=np.maximum(0.5, 1.5 * np.max(abs(z["arm_v"]), axis=0)).tolist(),
        acceleration_caps=np.maximum(10.0, 1.5 * np.max(abs(z["arm_a"]), axis=0)).tolist(),
        torque_caps=np.max(
            abs(np.asarray(s["actuator_ctrlrange"])[s["arm_actuator_ids"]]), axis=1
        ).tolist(),
        caps_status="Position/torque from installed model. Velocity/acceleration are seed-0-derived experimental operating caps, NOT verified hardware safety limits.",
        force_interval_status="Two separate finger-axis loads with +/-1N model friction uncertainty. Valid only away from finger endstops and when geometry associates the finger exclusively with the target. Exact-model simulation assumption.",
        calibration_seed=0,
        calibration_finger_error_max=float(err[valid].max()),
        calibration_sha256=hashlib.sha256((p / "signals.npz").read_bytes()).hexdigest(),
    )
(ROOT / args.output).write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
