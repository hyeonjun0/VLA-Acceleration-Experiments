# =============================================================================
# Module: robust_scheduling.multitask_retiming
# Purpose: Extend violation-tolerant integer command retiming to lift and push
# =============================================================================
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from audit import source, reset, held_above_start
from drawer_broad_retiming import profiles, save
from drawer_load_aware_retiming import BASE, SCALE, classify, bounds_for
from drawer_oracle_retiming import layout, oracle, duration_ticks, mode_codes
from drawer_runthrough import measure, durations
from collect import gate


def native_holds(commands, seconds, dt):
    """
    Recover the actual archived horizon, including lift's partial final command.

    Parameters:
        commands: Already decoded control archive with timestamps in its first column.
        seconds: Actual simulated duration, which may be shorter than the maximum budget.
        dt: Native physics timestep.
    Returns:
        Strictly positive native hold counts summing to the actual archived duration.
    """
    ticks = np.rint(commands[:, 0] / dt).astype(int)
    end = int(round(seconds / dt))
    holds = np.diff(np.r_[ticks, end])
    if ticks[0] != 0 or np.any(holds <= 0) or abs(end * dt - seconds) > 1e-8:
        raise ValueError("Invalid archived command horizon")
    return holds


def advance_stability(task, instant, count):
    """
    Evaluate original task persistence in native2ms physical ticks.

    Parameters:
        task: Lift requires500 consecutive ticks; push uses the current instant.
        instant: Current task's unchanged physical gate.
        count: Previous consecutive valid physics ticks.
    Returns:
        Updated count and the task-specific completion flag.
    """
    count = count + 1 if instant else 0
    return count, count >= 500 if task == "lift" else bool(instant)


def task_metrics(task, model, state, height):
    """
    Preserve each task's original instantaneous physical gate.

    Parameters:
        task: Lift or push.
        model: Native model.
        state: Forwarded physical state.
        height: Settled initial object height for lift.
    Returns:
        Gate bit, lift height, push goal distance, linear speed and orientation score.
    """
    body = state.body("blue_block")
    adr = model.joint("block_free").dofadr[0]
    instant = (
        held_above_start(model, state, height)
        if task == "lift"
        else gate("push", model, state, np.array([0.45, 0.03]))[0]
    )
    return np.array(
        [
            float(instant),
            body.xpos[2] - height,
            np.linalg.norm(body.xpos[:2] - [0.45, 0.03]),
            np.linalg.norm(state.qvel[adr : adr + 3]),
            body.xmat.reshape(3, 3)[2, 2],
        ]
    )


def calibrate(task):
    """
    Transfer the contact-mode rule using only the task's existing calibration scene.

    Parameters:
        task: Task whose previously separated calibration scene supplies measurements.
    Returns:
        Task-specific force caps, N/L/H/R thresholds and unchanged experimental joint limits.
    """
    seed = 3009 if task == "lift" else 30009
    path = BASE / "eef_wrench_sets1" / ("%s_seed%d.npz" % (task, seed))
    z = dict(np.load(path))
    contact = z["body_external"] != 0
    change = np.linalg.norm(np.diff(z["wrench"], axis=0, prepend=z["wrench"][:1]) * SCALE, axis=1)
    threshold = max(0.1, float(np.quantile(change[contact], 0.95)))
    _, codes = mode_codes(z["body_external"], z["wrench"], threshold)
    stable = codes == 1
    if not stable.any():
        raise RuntimeError("No stable calibration contact samples")
    high = 1.2 * float(
        np.quantile(np.linalg.norm(z["estimated_wrench"][stable] * SCALE, axis=1), 0.95)
    )
    previous = json.loads((BASE / "eef_wrench_sets1/calibration.json").read_text())[task]
    cap = previous["boxes"]["sensor_box_margin"]
    broad = np.array([cap["lower"], cap["upper"]])
    low = np.array([np.maximum(broad[0], -high / SCALE), np.minimum(broad[1], high / SCALE)])
    limits = json.loads((BASE / "controller_contact_pilot1/limits.json").read_text())[task]
    return dict(
        seed=seed,
        threshold_N_equivalent_per_2ms=threshold,
        window_ticks=5,
        load_threshold_N_equivalent=high,
        bounds=dict(global_box=broad.tolist(), low_load=low.tolist(), high_load=broad.tolist()),
        limits=limits,
        stable_calibration_ticks=int(stable.sum()),
        calibration_data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        assumptions="Empirical task-specific force caps and oracle contact modes; no scenario certification",
    )


def execute(job):
    """
    Run all frozen targets despite violations and separately probe a one-second final hold.

    Parameters:
        job: Task, seed, profile, frozen calibration and unique destination.
    Returns:
        Native task outcome, violation metrics, oracle load trace and terminal-hold diagnostics.
    """
    task, seed, profile, cal, destination = job
    started = time.perf_counter()
    scales = profiles()[profile]
    out = Path(destination) / ("%s_seed%d_profile%d" % (task, seed, profile))
    out.mkdir()
    _, source_file, meta, commands, archived, scene = source(task, seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    state = reset(task, model, seed)
    info = layout(model)
    dt = float(model.opt.timestep)
    height = float(state.body("blue_block").xpos[2])
    seconds = float(
        meta["simulated_seconds"] if "simulated_seconds" in meta else meta["seconds_budget"]
    )
    native = native_holds(commands, seconds, dt)
    prior_control = state.ctrl.copy()
    event = -1000000
    signature_prev = ()
    wrench_prev = np.zeros(6)
    tick = 0
    stable = 0
    max_stable = 0
    controls = []
    wrenches = []
    modes = []
    holds = []
    values = []
    observables = []
    unexpected_ticks = 0
    first_success = None
    source_error = 0.0
    source_final_error = None
    # Candidate-specific oracle modes select duration once at target entry; all targets remain unchanged.
    for index, control in enumerate(commands[:, -8:]):
        if profile == 0:
            expected = (
                commands[index, 2:9] if task == "lift" else archived["qpos"][index, info["arm"]]
            )
            source_error = max(
                source_error, float(np.abs(state.qpos[info["arm"]] - expected).max())
            )
        required = index == len(commands) - 1 or control[7] != prior_control[7]
        state.ctrl[:] = control
        hold = None
        local = 0
        while hold is None or local < hold:
            mujoco.mj_forward(model, state)
            before = measure(model, state, info, cal)
            signature, wrench, unexpected = oracle(model, state, info)
            mode, event = classify(signature, wrench, tick, signature_prev, wrench_prev, event, cal)
            if hold is None:
                hold = duration_ticks(int(native[index]), scales[mode], required)
                holds.append(hold)
            controls.append(control.copy())
            wrenches.append(wrench.copy())
            modes.append(mode)
            signature_prev, wrench_prev = signature, wrench.copy()
            unexpected_ticks += int(unexpected > 0)
            # Retain clipped native actuators and contacts; experimental thresholds are observations only.
            mujoco.mj_step(model, state)
            mujoco.mj_forward(model, state)
            tick += 1
            local += 1
            if (
                any(w.number for w in state.warning)
                or not np.isfinite(np.r_[state.qpos, state.qvel]).all()
            ):
                raise RuntimeError("Native numerical warning")
            values.append(np.maximum(before, measure(model, state, info, cal)))
            observation = task_metrics(task, model, state, height)
            observables.append(observation)
            stable, passed = advance_stability(task, observation[0], stable)
            max_stable = max(max_stable, stable)
            if passed and first_success is None:
                first_success = tick * dt
        prior_control = control.copy()
    # Lift retains its original500-consecutive-physics-tick criterion; push retains its final-instant gate.
    success = first_success is not None if task == "lift" else bool(observables[-1][0])
    primary_final = observables[-1].copy()
    primary_stable = stable
    primary_max_stable = max_stable
    if profile == 0:
        if task == "push":
            source_final_error = float(np.abs(state.qpos - archived["final_qpos"]).max())
        if (
            source_error > 1e-8
            or (source_final_error is not None and source_final_error > 1e-8)
            or success != meta["success"]
        ):
            raise RuntimeError("Native archive or task-gate mismatch")
    extension = []
    hold_checks = {}
    extended_first = first_success
    extension_metrics = []
    # Added holding time is counted explicitly and never retroactively changes the primary score.
    for extra in range(1, 501):
        before = measure(model, state, info, cal)
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        if (
            any(w.number for w in state.warning)
            or not np.isfinite(np.r_[state.qpos, state.qvel]).all()
        ):
            raise RuntimeError("Terminal hold numerical warning")
        observation = task_metrics(task, model, state, height)
        extension.append(observation)
        extension_metrics.append(np.maximum(before, measure(model, state, info, cal)))
        stable, passed = advance_stability(task, observation[0], stable)
        if passed and extended_first is None:
            extended_first = (tick + extra) * dt
        if extra in (250, 500):
            hold_checks[str(extra * dt)] = dict(
                success=extended_first is not None if task == "lift" else passed,
                final_instant_success=bool(observation[0]),
                final_stable_seconds=stable * dt,
                total_seconds=(tick + extra) * dt,
                task_metrics=observation.tolist(),
            )
    values = np.asarray(values)
    forces = np.asarray(wrenches)
    mode = np.asarray(modes)
    masks = dict(
        position=values[:, 0] > 1e-8,
        velocity=values[:, 1] > 1 + 1e-8,
        acceleration=values[:, 2] > 1 + 1e-8,
        motor=values[:, 3] > 1e-8,
    )
    boxes = np.asarray([bounds_for(cal, "load_level", int(m)) for m in range(4)])[mode]
    gap = np.maximum(np.maximum(boxes[:, 0] - forces, forces - boxes[:, 1]), 0.0)
    np.savez_compressed(
        out / "physical.npz",
        control=np.asarray(controls),
        wrench=forces,
        mode=mode,
        durations=np.asarray(holds),
        metrics=values,
        task_metrics=np.asarray(observables),
        extra_hold=np.asarray(extension),
        extra_hold_metrics=np.asarray(extension_metrics),
    )
    result = dict(
        task=task,
        seed=seed,
        profile=profile,
        scales=list(scales),
        completed=True,
        commands=len(commands),
        native_seconds=seconds,
        seconds=tick * dt,
        physical_success=bool(success),
        final_instant_success=bool(primary_final[0]),
        final_task_metrics=primary_final.tolist(),
        first_success_seconds=first_success,
        final_stable_seconds=primary_stable * dt,
        maximum_stable_seconds=primary_max_stable * dt,
        extra_hold=hold_checks,
        first_success_with_extra_hold_seconds=extended_first,
        violations={key: durations(mask, dt) for key, mask in masks.items()},
        physical_limits_pass=not any(mask.any() for mask in masks.values()),
        max_velocity_ratio=float(values[:, 1].max()),
        max_acceleration_ratio=float(values[:, 2].max()),
        max_position_overshoot_rad=float(values[:, 0].max()),
        max_motor_overshoot_Nm=float(values[:, 3].max()),
        saturation=durations(values[:, 4] > 0, dt),
        force_outside=durations(np.any(gap > 1e-7, axis=1), dt),
        max_force_gap=gap.max(axis=0).tolist(),
        unexpected_contact_ticks=unexpected_ticks,
        mode_ticks=np.bincount(mode, minlength=4).tolist(),
        archived_success=meta["success"],
        native_q_error=source_error if profile == 0 else None,
        native_final_error=source_final_error,
        source_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest(),
        wall_seconds=time.perf_counter() - started,
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Freeze a paired24-scene36-profile comparison for each additional task.

    Parameters:
        Command line: Fresh semantic name, up to16 CPU workers and optional smoke mode.
    Returns:
        None; writes task-specific calibration, frozen protocol, live status and results.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Workers must be between1 and16")
    out = BASE / args.name
    out.mkdir(exist_ok=False)
    cals = {task: calibrate(task) for task in ["lift", "push"]}
    jobs = []
    for task in ["lift", "push"]:
        start = 3009 if task == "lift" else 30009
        seeds = [start + 10 * i for i in range(1, 25)]
        for seed in seeds[:1] if args.smoke else seeds:
            for profile in [0, 1, 16] if args.smoke else range(36):
                jobs.append((task, seed, profile, cals[task], str(out)))
    owner = Path(__file__).parent
    hashes = {
        name: hashlib.sha256((owner / name).read_bytes()).hexdigest()
        for name in [
            "multitask_retiming.py",
            "audit.py",
            "drawer_oracle_retiming.py",
            "drawer_load_aware_retiming.py",
            "drawer_runthrough.py",
        ]
    }
    save(
        out / "protocol.json",
        dict(
            tasks=["lift", "push"],
            profiles=profiles(),
            calibration=cals,
            candidates=len(jobs),
            identities=[dict(task=j[0], seed=j[1], profile=j[2]) for j in jobs],
            sources=hashes,
            primary="Lift original1s continuous physical gate; push original final-instant gate; execute every frozen target",
            terminal_probe="Extra0.5s and1s holding final target, same criterion, added time charged separately",
            contact="Candidate-specific simulator-oracle N/L/H/R modes, user authorized",
            limitations=[
                "Archived explored scenes, not new policy rollouts",
                "Empirical violations allowed, not robust certification",
                "Per-scene fastest is retrospective selection",
                "Force caps diagnostic only; no conditional-neighbor refit",
                "Hardware controller timing and measurement/model error unvalidated",
            ],
        ),
    )
    rows = []
    failures = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(execute, job): job[:3] for job in jobs}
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
    save(out / "results.json", sorted(rows, key=lambda r: (r["task"], r["seed"], r["profile"])))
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
