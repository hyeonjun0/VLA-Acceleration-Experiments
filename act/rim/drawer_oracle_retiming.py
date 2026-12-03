# =============================================================================
# Module: robust_scheduling.drawer_oracle_retiming
# Purpose: Compare full-drawer integer retiming with global and oracle-conditioned wrench scenarios
# =============================================================================
import argparse
import copy
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
import mujoco
import numpy as np
from audit import CACHE, PROJECT, indices, reset, source, write_json

sys.path.insert(0, str(PROJECT / "contact_tasks"))
from collect import gate

BASE = CACHE / "robust_scheduling"
MODES = ("global", "contact_binary", "body_split", "load_split")


def mode_codes(codes, wrench, threshold, window=5):
    """
    Classify no contact, sustained contact and recent transition or load jump.

    Parameters:
        codes: Contact signature identifiers, zero for no external contact.
        wrench: Hand-frame six-axis contact wrench samples.
        threshold: Force-equivalent step-change threshold, using a 0.1m moment scale.
        window: Recent-event memory in physics steps.
    Returns:
        Body-only and load-aware integer mode arrays.
    """
    # Signature persistence is not treated as proof of slowly varying force.
    changes = np.r_[False, codes[1:] != codes[:-1]]
    increments = np.diff(wrench, axis=0, prepend=wrench[:1])
    jump = np.linalg.norm(increments * np.array([1, 1, 1, 10, 10, 10]), axis=1) > threshold
    results = []
    for events in (changes, changes | jump):
        age = np.arange(len(codes)) - np.maximum.accumulate(
            np.where(events, np.arange(len(codes)), -1000000)
        )
        results.append(np.where(codes == 0, 0, np.where(age < window, 2, 1)))
    return tuple(results)


def calibrate():
    """
    Freeze force sets and force-change threshold using the first drawer seed.

    Parameters:
        None.
    Returns:
        JSON-compatible calibration with original operating limits.
    """
    z = dict(np.load(BASE / "eef_wrench_sets1/drawer_seed30009.npz"))
    sensed = np.load(BASE / "sensor_force_arm7_latency1/drawer_seed30009_clean.npz")["held"]
    increments = np.diff(z["wrench"], axis=0, prepend=z["wrench"][:1])
    magnitude = np.linalg.norm(increments * np.array([1, 1, 1, 10, 10, 10]), axis=1)
    threshold = max(0.1, float(np.quantile(magnitude[z["body_external"] != 0], 0.95)))
    body, load = mode_codes(z["body_external"], z["wrench"], threshold)
    previous = json.loads((BASE / "eef_wrench_sets1/calibration.json").read_text())["drawer"]
    global_bounds = previous["boxes"]["sensor_box_margin"]
    bounds = dict(global_box=[global_bounds["lower"], global_bounds["upper"]])
    target = np.full_like(z["wrench"], np.nan)
    # Completed intervals reconstruct calibration targets; evaluation force values never fit bounds.
    for n in range(5, len(sensed) - 1):
        target[n] = np.linalg.lstsq(z["J"][n].T, sensed[n + 1], rcond=1e-10)[0]
    for name, codes in (("body_split", body), ("load_split", load)):
        keep = (codes == 1) & np.isfinite(target[:, 0])
        values = z["estimated_wrench"][keep]
        error = 1.2 * np.max(np.abs(target[keep] - values), axis=0)
        lo = 1.2 * np.minimum(0, values.min(axis=0)) - error
        hi = 1.2 * np.maximum(0, values.max(axis=0)) + error
        bounds[name] = [lo.tolist(), hi.tolist()]
    # Transition mode deliberately retains the global fallback to avoid the previously missed onset peaks.
    limits = json.loads((BASE / "controller_contact_pilot1/limits.json").read_text())["drawer"]
    records = json.loads((BASE / "scenario_envelope_pilot2/rows.json").read_text())
    finger = next(r["finger_bound"] for r in records if r["task"] == "drawer")
    return dict(
        seed=30009,
        threshold_N_equivalent_per_2ms=threshold,
        window_ticks=5,
        bounds=bounds,
        limits=limits,
        finger_bound=finger,
        stable_counts=dict(body=int(np.sum(body == 1)), load=int(np.sum(load == 1))),
        broad_mode="transition/load-jump uses global fallback; no-contact wrench exactly zero",
        force_bounds="empirical assumptions, not enforceable guarantees",
    )


def selected_bounds(calibration, method, body, load):
    """
    Select a force set without using evaluation force magnitude as its center.

    Parameters:
        calibration: First-seed frozen numerical bounds.
        method: Global or contact-conditioned method.
        body: Body-only oracle mode.
        load: Load-aware oracle mode.
    Returns:
        Wrench box lower/upper array.
    """
    if method == "global":
        return np.asarray(calibration["bounds"]["global_box"])
    if load == 0:
        return np.zeros((2, 6))
    code = body if method == "body_split" else load
    if method in ("body_split", "load_split") and code == 1:
        return np.asarray(calibration["bounds"][method])
    return np.asarray(calibration["bounds"]["global_box"])


def duration_ticks(native, scale, required=False):
    """
    Convert a mode scale to an executable positive integer hold.

    Parameters:
        native: Original command duration in physics steps.
        scale: Frozen candidate multiplier.
        required: Whether gripper event or final command must retain its original hold.
    Returns:
        Positive integer command duration.
    """
    value = max(1, int(np.rint(native * scale)))
    return max(native, value) if required else value


def layout(model):
    """
    Resolve native robot indices and ownership once.

    Parameters:
        model: Drawer model.
    Returns:
        Experiment-local index and contact ownership dictionary.
    """
    arm, dofs = indices(model)
    root = int(model.jnt_bodyid[model.joint("joint1").id])
    robot = set()
    for body in range(model.nbody):
        parent = body
        while parent:
            if parent == root:
                robot.add(body)
                break
            parent = int(model.body_parentid[parent])
    return dict(
        arm=arm,
        dofs=dofs,
        hand=model.body("hand").id,
        robot=robot,
        eef={model.body(n).id for n in ("hand", "left_finger", "right_finger")},
        fingers=[model.joint(n).dofadr[0] for n in ("finger_joint1", "finger_joint2")],
        qrange=np.array([model.joint("joint%d" % i).range for i in range(1, 8)]),
    )


def oracle(model, data, info):
    """
    Read the authoritative candidate-specific external contact signature and net wrench.

    Parameters:
        model: Native contact-enabled model.
        data: Forwarded native state.
        info: Cached layout.
    Returns:
        Body-pair signature, six-axis wrench and unexpected robot contact count.
    """
    rotation = data.xmat[info["hand"]].reshape(3, 3)
    origin = data.xpos[info["hand"]]
    signature = set()
    net = np.zeros(6)
    value = np.zeros(6)
    unexpected = 0
    for i, contact in enumerate(data.contact):
        if contact.efc_address < 0:
            continue
        b1, b2 = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
        if (b1 in info["robot"]) == (b2 in info["robot"]):
            continue
        rb = b1 if b1 in info["robot"] else b2
        if rb not in info["eef"]:
            unexpected += 1
        signature.add(tuple(sorted((b1, b2))))
        mujoco.mj_contactForce(model, data, i, value)
        sign = -1.0 if rb == b1 else 1.0
        frame = contact.frame.reshape(3, 3).T
        force = sign * (frame @ value[:3])
        moment = sign * (frame @ value[3:]) + np.cross(contact.pos - origin, force)
        net += np.r_[rotation.T @ force, rotation.T @ moment]
    return tuple(sorted(signature)), net, unexpected


def state_metrics(model, data, info, limits):
    """
    Check actual actuator and experimental joint operating limits.

    Parameters:
        model: Model used for the current propagation.
        data: Forwarded simulation state.
        info: Cached joint layout.
        limits: Unchanged calibration-only velocity and acceleration thresholds.
    Returns:
        Violation flags and maximum normalized velocity/acceleration.
    """
    q = data.qpos[info["arm"]]
    vr = float(np.max(np.abs(data.qvel[info["dofs"]]) / limits["velocity"]))
    ar = float(np.max(np.abs(data.qacc[info["dofs"]]) / limits["acceleration"]))
    position = bool(
        np.any(q < info["qrange"][:, 0] - 1e-8) | np.any(q > info["qrange"][:, 1] + 1e-8)
    )
    effort = data.actuator_force[:7]
    motor = bool(
        np.any(effort < model.actuator_forcerange[:7, 0] - 1e-8)
        | np.any(effort > model.actuator_forcerange[:7, 1] + 1e-8)
    )
    return (
        dict(position=position, velocity=vr > 1 + 1e-8, acceleration=ar > 1 + 1e-8, motor=motor),
        vr,
        ar,
    )


def physical(seed, scales, calibration, retain=False):
    """
    Execute all frozen targets under candidate-specific oracle dwell scheduling.

    Parameters:
        seed: Fixed evaluation reset seed.
        scales: Three multipliers for no-contact, sustained and transient load modes.
        calibration: Frozen detector, bounds and operating limits.
        retain: Whether to retain full q/v arrays for the final evidence.
    Returns:
        Measured result and full applied command/mode sequence for independent scenario screening.
    """
    started = time.perf_counter()
    _, _, meta, commands, archived, scene = source("drawer", seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = reset("drawer", model, seed)
    info = layout(model)
    dt = float(model.opt.timestep)
    native = np.diff(np.r_[np.rint(commands[:, 0] / dt).astype(int), 9000])
    threshold = calibration["threshold_N_equivalent_per_2ms"]
    previous_signature = ()
    previous_wrench = np.zeros(6)
    last_body = last_load = -1000000
    n = 0
    contact_seen = False
    durations = []
    controls = []
    bodies = []
    loads = []
    wrenches = []
    qlist = []
    vlist = []
    opening = []
    counts = dict(position=0, velocity=0, acceleration=0, motor=0)
    max_v = max_a = source_error = 0.0
    unexpected = 0
    first_success = None
    previous_control = data.ctrl.copy()
    # Oracle labels are recomputed on each retimed trajectory, never copied from baseline timestamps.
    for k, control in enumerate(commands[:, -8:]):
        data.ctrl[:] = control
        required = k == len(commands) - 1 or control[7] != previous_control[7]
        duration = None
        local = 0
        if all(s == 1.0 for s in scales):
            source_error = max(source_error, float(np.max(np.abs(data.qpos - archived["qpos"][k]))))
        while duration is None or local < duration:
            mujoco.mj_forward(model, data)
            signature, wrench, other = oracle(model, data, info)
            if signature != previous_signature:
                last_body = n
                last_load = n
            if np.linalg.norm((wrench - previous_wrench) * [1, 1, 1, 10, 10, 10]) > threshold:
                last_load = n
            body = 0 if not signature else (2 if n - last_body < 5 else 1)
            load = 0 if not signature else (2 if n - last_load < 5 else 1)
            if duration is None:
                duration = duration_ticks(int(native[k]), scales[load], required)
                durations.append(duration)
            # Commands remain fixed for the selected hold; force changes do not alter values.
            flags, vr, ar = state_metrics(model, data, info, calibration["limits"])
            for key, value in flags.items():
                counts[key] += int(value)
            max_v = max(max_v, vr)
            max_a = max(max_a, ar)
            unexpected += other
            controls.append(control.copy())
            bodies.append(body)
            loads.append(load)
            wrenches.append(wrench)
            opening.append(float(data.qpos[model.joint("drawer_slide").qposadr[0]]))
            if retain:
                qlist.append(data.qpos.copy())
                vlist.append(data.qvel.copy())
            previous_signature = signature
            previous_wrench = wrench
            contact_seen |= bool(signature)
            mujoco.mj_step(model, data)
            n += 1
            local += 1
            if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
                raise RuntimeError("Native simulation warning or invalid state")
        previous_control = control.copy()
    # Apply the unchanged final-instant drawer gate; all targets were executed, no early stopping.
    mujoco.mj_forward(model, data)
    flags, vr, ar = state_metrics(model, data, info, calibration["limits"])
    for key, value in flags.items():
        counts[key] += int(value)
    max_v = max(max_v, vr)
    max_a = max(max_a, ar)
    good, touching = gate("drawer", model, data, np.array([0.45, 0.03]))
    trace = dict(
        control=np.asarray(controls),
        body=np.asarray(bodies),
        load=np.asarray(loads),
        wrench=np.asarray(wrenches),
        durations=np.asarray(durations),
        opening=np.asarray(opening),
    )
    if retain:
        trace.update(q=np.asarray(qlist), v=np.asarray(vlist))
    result = dict(
        seed=seed,
        scales=list(scales),
        seconds=n * dt,
        commands=len(commands),
        physical_success=bool(good and contact_seen),
        opening_m=float(data.qpos[model.joint("drawer_slide").qposadr[0]]),
        constraint_violation_ticks=counts,
        physical_limits_pass=not any(counts.values()),
        max_velocity_ratio=max_v,
        max_acceleration_ratio=max_a,
        unexpected_non_eef_contacts=unexpected,
        native_replay_q_error=source_error if all(s == 1.0 for s in scales) else None,
        oracle_case_counts=np.bincount(trace["load"], minlength=3).tolist(),
        wall_seconds=time.perf_counter() - started,
    )
    return result, trace


def scenario_screen(seed, method, trace, calibration):
    """
    Test fixed-duration candidates against nonlinear robot disturbance scenarios.

    Parameters:
        seed: Evaluation reset.
        method: Uncertainty model.
        trace: Applied schedule with candidate-specific oracle contact labels.
        calibration: Frozen force and gripper uncertainty bounds.
    Returns:
        Pass/failure, first counterexample and actual force-set coverage.
    """
    boxes = np.array(
        [
            selected_bounds(calibration, method, int(b), int(l))
            for b, l in zip(trace["body"], trace["load"])
        ]
    )
    inside = np.all(
        (trace["wrench"] >= boxes[:, 0] - 1e-7) & (trace["wrench"] <= boxes[:, 1] + 1e-7), axis=1
    )
    if not inside.all():
        bad = int(np.flatnonzero(~inside)[0])
        return dict(
            pass_screen=False,
            reason="actual_wrench_outside_assumed_set",
            tick=bad,
            coverage=float(inside.mean()),
            scenarios_tested=0,
        )
    *_, scene = source("drawer", seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    initial = reset("drawer", model, seed)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    info = layout(model)
    directions = np.vstack([np.zeros((1, 6)), np.eye(6), -np.eye(6)])
    fingers = np.vstack(
        [np.zeros((1, 2)), np.array(list(itertools.product((-1.0, 1.0), repeat=2)))]
    )
    tested = 0
    jp = np.zeros((3, model.nv))
    jr = jp.copy()
    # Independent counterfactual trajectories use native integration and never double-count contact.
    for xi in directions:
        for finger_direction in fingers:
            # Preserve the native settled integration state without a second contact-free settling phase.
            data = copy.copy(initial)
            tested += 1
            for n, control in enumerate(trace["control"]):
                data.ctrl[:] = control
                data.qfrc_applied[:] = 0
                mujoco.mj_forward(model, data)
                mujoco.mj_jacBody(model, data, jp, jr, info["hand"])
                rotation = data.xmat[info["hand"]].reshape(3, 3)
                jac = np.vstack(
                    [rotation.T @ jp[:, info["dofs"]], rotation.T @ jr[:, info["dofs"]]]
                )
                force = boxes[n].mean(axis=0) + (boxes[n, 1] - boxes[n, 0]) / 2 * xi
                data.qfrc_applied[info["dofs"]] = jac.T @ force
                if trace["load"][n] != 0:
                    data.qfrc_applied[info["fingers"]] = (
                        finger_direction * calibration["finger_bound"]
                    )
                mujoco.mj_forward(model, data)
                flags, vr, ar = state_metrics(model, data, info, calibration["limits"])
                if any(flags.values()):
                    return dict(
                        pass_screen=False,
                        reason="scenario_operating_limit",
                        tick=n,
                        violating=[k for k, v in flags.items() if v],
                        velocity_ratio=vr,
                        acceleration_ratio=ar,
                        xi=xi.tolist(),
                        finger_direction=finger_direction.tolist(),
                        coverage=1.0,
                        scenarios_tested=tested,
                    )
                mujoco.mj_step(model, data)
                if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
                    raise RuntimeError("Counterfactual simulation warning")
            mujoco.mj_forward(model, data)
            flags, vr, ar = state_metrics(model, data, info, calibration["limits"])
            if any(flags.values()):
                return dict(
                    pass_screen=False,
                    reason="scenario_terminal_limit",
                    tick=len(trace["control"]),
                    violating=[k for k, v in flags.items() if v],
                    coverage=1.0,
                    scenarios_tested=tested,
                )
    return dict(
        pass_screen=True,
        coverage=1.0,
        scenarios_tested=tested,
        claim="finite 65 scenario robot-limit check only; no certified reachability or robust object-task guarantee",
    )


def main():
    """
    Run a paired full-episode oracle benchmark without modifying historical scenes or policies.

    Parameters:
        --name: Fresh semantic cache name.
        --smoke: Native-duration candidates only.
    Returns:
        None; stores protocol, every candidate and selected-plan validation.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = BASE / args.name
    out.mkdir(exist_ok=False)
    calibration = calibrate()
    write_json(out / "calibration.json", calibration)
    grid = (
        [(1.0, 1.0, 1.0)]
        if args.smoke
        else list(itertools.product((0.5, 0.75, 1.0, 1.5), repeat=3))
    )
    grid.sort(key=lambda v: (v != (1.0, 1.0, 1.0), sum(v), v))
    protocol = dict(
        seeds=[30019, 30029],
        calibration_seed=30009,
        targets="all270 frozen applied native commands",
        optimizer="exhaustive restricted three-mode integer-dwell family; no global m-vector optimum claim",
        scale_grid=[0.5, 0.75, 1.0, 1.5],
        candidates_per_seed=len(grid),
        skip=False,
        required_holds="gripper events and final target preserve at least native33/34ticks",
        oracle="candidate-specific contact/force-jump labels precomputed by native simulator; reused across disturbance branches",
        transient="recent10ms body-pair change or force-equivalent step jump above first-seed95th percentile",
        mode_ranges="N zero, S calibrated conditional sensor box+error, R global fallback",
        baseline="global sensor box+error from previous wrench study",
        methods=list(MODES),
        success="unchanged final-instant drawer gate, all commands executed; no early-success stop",
        operating_limits="original first-seed1.2x experimental thresholds unchanged; not hardware limits",
        uncertainty="13 wrench directions times5 gripper directions; native contact disabled for disturbance branches",
        limitations=[
            "oracle mode path fixed to candidate nominal execution",
            "finite scenarios, not certified reachability",
            "actual drawer task gate only on physical replay, not robust object-state dynamics",
            "reused historical evaluation identities",
            "retimed force-bound coverage checked separately",
        ],
        resources="one low-priority CPU process, no GPU or new policy inference",
    )
    write_json(out / "protocol.json", protocol)
    rows = []
    for seed in (30019, 30029):
        for index, scales in enumerate(grid):
            result, trace = physical(seed, scales, calibration)
            screens = {}
            for method in MODES:
                if (
                    result["physical_limits_pass"]
                    and result["physical_success"]
                    and not result["unexpected_non_eef_contacts"]
                ):
                    screens[method] = scenario_screen(seed, method, trace, calibration)
                else:
                    screens[method] = dict(
                        pass_screen=False, reason="physical_prerequisite_failed", scenarios_tested=0
                    )
            result["screens"] = screens
            rows.append(result)
            if scales == (1.0, 1.0, 1.0):
                if result["native_replay_q_error"] > 1e-8:
                    raise RuntimeError("Native replay convention mismatch")
                np.savez_compressed(out / ("drawer_seed%d_native.npz" % seed), **trace)
            write_json(out / "candidates.json", rows)
            write_json(
                out / "status.json",
                dict(status="running", completed=len(rows), total=2 * len(grid)),
            )
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        index=index,
                        scales=scales,
                        seconds=result["seconds"],
                        success=result["physical_success"],
                        limits=result["physical_limits_pass"],
                        pass_methods=[m for m, v in screens.items() if v["pass_screen"]],
                    )
                ),
                flush=True,
            )
    # Re-run selected plans physically and preserve exact durations, rather than reporting search-side scores only.
    selections = []
    for seed in (30019, 30029):
        native = next(r for r in rows if r["seed"] == seed and r["scales"] == [1.0, 1.0, 1.0])
        for method in MODES:
            eligible = [
                r for r in rows if r["seed"] == seed and r["screens"][method]["pass_screen"]
            ]
            entry = dict(
                seed=seed,
                method=method,
                feasible_candidates=len(eligible),
                native_seconds=native["seconds"],
            )
            if eligible:
                best = min(eligible, key=lambda r: r["seconds"])
                check, trace = physical(seed, best["scales"], calibration, retain=True)
                if (
                    check["seconds"] != best["seconds"]
                    or not check["physical_limits_pass"]
                    or not check["physical_success"]
                ):
                    raise RuntimeError("Selected plan independent replay failed")
                entry.update(
                    best=best,
                    validation=check,
                    speedup_vs_native=1 - best["seconds"] / native["seconds"],
                )
                np.savez_compressed(
                    out / ("drawer_seed%d_%s_selected.npz" % (seed, method)), **trace
                )
            selections.append(entry)
    write_json(out / "selections.json", selections)
    write_json(out / "status.json", dict(status="completed", completed=len(rows), total=len(rows)))
    print(json.dumps(selections, indent=2))


if __name__ == "__main__":
    main()
