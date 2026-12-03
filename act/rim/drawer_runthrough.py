# =============================================================================
# Module: robust_scheduling.drawer_runthrough
# Purpose: Complete native drawer schedules while recording experimental violations
# =============================================================================
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from drawer_broad_retiming import profiles, save
from drawer_load_aware_retiming import BASE, initial_problem, classify, bounds_for
from drawer_oracle_retiming import duration_ticks, oracle, state_metrics
from collect import gate


def measure(model, state, info, cal):
    """
    Observe limits without changing controls, state or execution eligibility.

    Parameters:
        model: Native contact-enabled model.
        state: Forwarded native state.
        info: Cached joint layout.
        cal: Frozen experimental limits.
    Returns:
        Position overshoot, velocity/acceleration ratios, effort overshoot and saturation flag.
    """
    _, vr, ar = state_metrics(model, state, info, cal["limits"])
    q = state.qpos[info["arm"]]
    position = float(
        np.maximum(np.maximum(info["qrange"][:, 0] - q, q - info["qrange"][:, 1]), 0).max()
    )
    force = state.actuator_force[:7]
    bounds = model.actuator_forcerange[:7]
    effort = float(np.maximum(np.maximum(bounds[:, 0] - force, force - bounds[:, 1]), 0).max())
    saturated = bool(
        np.any(
            np.isclose(force, bounds[:, 0], atol=1e-7, rtol=0)
            | np.isclose(force, bounds[:, 1], atol=1e-7, rtol=0)
        )
    )
    return np.array([position, vr, ar, effort, float(saturated)])


def durations(mask, dt):
    """
    Count unique flagged physics intervals and their longest consecutive duration.

    Parameters:
        mask: One Boolean observation per physics interval, combining its pre/post endpoints.
        dt: Physics interval in seconds.
    Returns:
        Number of intervals, total seconds and longest consecutive seconds.
    """
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return dict(
        ticks=int(np.sum(mask)),
        seconds=float(np.sum(mask) * dt),
        longest_seconds=float(runs.max() * dt) if len(runs) else 0.0,
    )


def execute(job):
    """
    Finish all targets despite force-set and joint-limit violations.

    Parameters:
        job: Seed, profile, frozen calibration and new result directory.
    Returns:
        Completed native task result, diagnostics and strict-baseline replay checks.
    """
    seed, profile, cal, destination = job
    started = time.perf_counter()
    out = Path(destination) / ("seed%d_profile%d" % (seed, profile))
    out.mkdir()
    scales = profiles()[profile]
    model, _, info, commands, native, root = initial_problem(seed, [])
    state = root["data"]
    dt = float(model.opt.timestep)
    signature_prev = ()
    wrench_prev = np.zeros(6)
    event = -1000000
    tick = 0
    controls = []
    wrenches = []
    modes = []
    openings = []
    holds = []
    metrics = []
    others = []
    # Copy the original target-entry scheduling policy; observations never veto a step.
    for idx, control in enumerate(commands):
        previous = state.ctrl.copy() if idx == 0 else commands[idx - 1]
        required = idx == len(commands) - 1 or control[7] != previous[7]
        state.ctrl[:] = control
        hold = None
        local = 0
        while hold is None or local < hold:
            mujoco.mj_forward(model, state)
            before = measure(model, state, info, cal)
            signature, wrench, unexpected = oracle(model, state, info)
            mode, event = classify(signature, wrench, tick, signature_prev, wrench_prev, event, cal)
            # Actual contact changes remain endogenous to this candidate's native trajectory.
            if hold is None:
                hold = duration_ticks(int(native[idx]), scales[mode], required)
                holds.append(hold)
            controls.append(control.copy())
            wrenches.append(wrench.copy())
            modes.append(mode)
            openings.append(float(state.qpos[model.joint("drawer_slide").qposadr[0]]))
            others.append(unexpected)
            signature_prev, wrench_prev = signature, wrench.copy()
            mujoco.mj_step(model, state)
            tick += 1
            local += 1
            mujoco.mj_forward(model, state)
            # Non-finite state or simulator warnings are numerical failures, not constraint flags.
            if (
                any(w.number for w in state.warning)
                or not np.isfinite(np.r_[state.qpos, state.qvel]).all()
            ):
                failure = dict(
                    seed=seed,
                    profile=profile,
                    completed=False,
                    tick=tick,
                    reason="native_numerical_warning",
                    warnings=[int(w.number) for w in state.warning],
                )
                save(out / "result.json", failure)
                return failure
            metrics.append(np.maximum(before, measure(model, state, info, cal)))
    values = np.asarray(metrics)
    forces = np.asarray(wrenches)
    mode = np.asarray(modes)
    boxes = np.asarray([bounds_for(cal, "load_level", int(m)) for m in range(4)])[mode]
    gap = np.maximum(np.maximum(boxes[:, 0] - forces, forces - boxes[:, 1]), 0.0)
    # Count pre/post union once per interval; no double-counted duration or isolated final extra tick.
    masks = dict(
        position=values[:, 0] > 1e-8,
        velocity=values[:, 1] > 1 + 1e-8,
        acceleration=values[:, 2] > 1 + 1e-8,
        motor=values[:, 3] > 1e-8,
    )
    violations = {key: durations(mask, dt) for key, mask in masks.items()}
    any_mask = np.any(np.asarray(list(masks.values())), axis=0)
    good, touching = gate("drawer", model, state, np.array([0.45, 0.03]))
    trace = dict(
        control=np.asarray(controls),
        wrench=forces,
        mode=mode,
        opening=np.asarray(openings),
        durations=np.asarray(holds),
        metrics=values,
        unexpected_contacts=np.asarray(others),
    )
    np.savez_compressed(out / "physical.npz", **trace)
    # Independently compare every formerly completed strict trace, and every native baseline.
    original = BASE / "drawer_broad_retiming1" / ("seed%d" % seed)
    archived = original / ("profile%d" % profile) / "physical.npz"
    if profile == 0:
        archived = original / "native.npz"
    parity = None
    if archived.exists():
        old = dict(np.load(archived))
        parity = {}
        for key in ("control", "wrench", "mode", "opening", "durations"):
            parity[key] = (
                float(np.max(np.abs(trace[key] - old[key])))
                if trace[key].shape == old[key].shape
                else None
            )
        if any(value != 0 for value in parity.values()):
            raise RuntimeError("Native replay changed for %d/%d: %s" % (seed, profile, parity))
    result = dict(
        seed=seed,
        profile=profile,
        scales=list(scales),
        completed=True,
        commands_completed=len(commands),
        seconds=tick * dt,
        physical_success=bool(good),
        final_contact=bool(touching),
        final_opening_m=float(state.qpos[model.joint("drawer_slide").qposadr[0]]),
        physical_limits_pass=not bool(any_mask.any()),
        violations=violations,
        any_violation=durations(any_mask, dt),
        max_position_overshoot_rad=float(values[:, 0].max()),
        max_velocity_ratio=float(values[:, 1].max()),
        max_acceleration_ratio=float(values[:, 2].max()),
        max_motor_overshoot_Nm=float(values[:, 3].max()),
        saturation=durations(values[:, 4] > 0, dt),
        force_outside=durations(np.any(gap > 1e-7, axis=1), dt),
        max_force_box_gap=gap.max(axis=0).tolist(),
        unexpected_contact_ticks=int(np.count_nonzero(others)),
        archived_replay_errors=parity,
        wall_seconds=time.perf_counter() - started,
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Run the unchanged 24-scene by36-profile grid with explicit permissive acceptance.

    Parameters:
        Command line: New semantic output name, workers and optional smoke limit.
    Returns:
        None; writes frozen protocol, all native traces and live completion status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Use one to sixteen single-thread CPU workers")
    source = BASE / "drawer_broad_retiming1"
    protocol = json.loads((source / "protocol.json").read_text())
    cal = json.loads((source / "calibration.json").read_text())
    jobs = [
        (seed, p, cal, str(BASE / args.name))
        for seed in protocol["seeds"]
        for p in range(len(profiles()))
    ]
    if args.limit:
        jobs = jobs[: args.limit]
    out = BASE / args.name
    out.mkdir(exist_ok=False)
    owner = Path(__file__).parent
    names = [
        "drawer_runthrough.py",
        "drawer_broad_retiming.py",
        "drawer_load_aware_retiming.py",
        "drawer_oracle_retiming.py",
        "audit.py",
    ]
    hashes = {name: hashlib.sha256((owner / name).read_bytes()).hexdigest() for name in names}
    # Freeze the original family and assumptions before observing newly continued suffixes.
    save(
        out / "protocol.json",
        dict(
            original=protocol,
            calibration=cal,
            candidates=len(jobs),
            source_hashes=hashes,
            acceptance="Native final-instant task gate; joint/force-range violations recorded, never execution gates",
            unchanged="Native contact/controller/saturation, frozen270targets, 2ms physics, event/final minima",
            limitations=[
                "Historical scenes and oracle modes",
                "Retrospective per-scene selection",
                "No uncertainty certification or hardware safety claim",
                "No disturbance injection",
            ],
        ),
    )
    rows = []
    failures = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(execute, job): job[:2] for job in jobs}
        for future in as_completed(pending):
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append(dict(identity=pending[future], error=repr(error)))
            save(
                out / "status.json",
                dict(
                    status="running",
                    completed=len(rows),
                    total=len(jobs),
                    failures=failures,
                    wall_seconds=time.perf_counter() - started,
                ),
            )
    save(out / "results.json", sorted(rows, key=lambda row: (row["seed"], row["profile"])))
    save(
        out / "status.json",
        dict(
            status="completed",
            completed=len(rows),
            total=len(jobs),
            failures=failures,
            wall_seconds=time.perf_counter() - started,
        ),
    )


if __name__ == "__main__":
    main()
