# =============================================================================
# Module: robust_scheduling.drawer_paired_failures
# Purpose: Diagnose paired native versus accelerated drawer success reversals
# =============================================================================
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
from drawer_load_aware_retiming import BASE, initial_problem
from drawer_oracle_retiming import oracle
from drawer_broad_retiming import save
from collect import gate


def observe(model, state, info, fingers):
    """
    Measure each unchanged task-gate clause and bilateral handle geometry.

    Parameters:
        model: Native contact-enabled drawer model.
        state: Forwarded simulation state.
        info: Cached native robot layout.
        fingers: Collision-enabled geometry indices for each finger body.
    Returns:
        Opening, velocity, task and contact bits, signed gaps and contact normal loads.
    """
    good, touching = gate("drawer", model, state, np.array([0.45, 0.03]))
    joint = model.joint("drawer_slide")
    handle = model.geom("handle").id
    gaps = [
        min(mujoco.mj_geomDistance(model, state, handle, g, 0.1, None) for g in geoms)
        for geoms in fingers
    ]
    normal = np.zeros(2)
    force = np.zeros(6)
    # Sum only handle-to-finger contact normal magnitudes; no sign-based wrench inference.
    for index, contact in enumerate(state.contact):
        if handle not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == handle else contact.geom1
        for side, geoms in enumerate(fingers):
            if other in geoms:
                mujoco.mj_contactForce(model, state, index, force)
                normal[side] += abs(force[0])
    return np.r_[
        state.qpos[joint.qposadr[0]],
        state.qvel[joint.dofadr[0]],
        float(good),
        float("left_finger" in touching),
        float("right_finger" in touching),
        gaps,
        normal,
    ]


def describe(values):
    """
    Decode one observation without changing the original task thresholds.

    Parameters:
        values: Native observation vector.
    Returns:
        Explicit final gate clauses and contact measurements in SI units.
    """
    return dict(
        opening_m=float(values[0]),
        velocity_m_s=float(values[1]),
        task_success=bool(values[2]),
        opening_pass=bool(values[0] >= 0.15),
        velocity_pass=bool(abs(values[1]) < 0.02),
        left_contact=bool(values[3]),
        right_contact=bool(values[4]),
        left_gap_m=float(values[5]),
        right_gap_m=float(values[6]),
        left_normal_N=float(values[7]),
        right_normal_N=float(values[8]),
    )


def execute(job):
    """
    Reproduce a frozen schedule and then probe one extra second of terminal holding.

    Parameters:
        job: Scene seed, frozen profile index and unique output root.
    Returns:
        Exact replay checks, final clause breakdown and separately labelled hold diagnostic.
    """
    seed, profile, destination = job
    out = Path(destination) / ("seed%d_profile%d" % (seed, profile))
    out.mkdir()
    source = BASE / "drawer_runthrough_grid1" / out.name
    reference = dict(np.load(source / "physical.npz"))
    previous = json.loads((source / "result.json").read_text())
    model, _, info, _, _, root = initial_problem(seed, [])
    state = root["data"]
    handle = model.geom("handle").id
    fingers = []
    for name in ["left_finger", "right_finger"]:
        body = model.body(name).id
        geoms = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body
            and (
                (model.geom_contype[g] & model.geom_conaffinity[handle])
                or (model.geom_contype[handle] & model.geom_conaffinity[g])
            )
        ]
        if not geoms:
            raise RuntimeError("No eligible finger collision geometry")
        fingers.append(geoms)
    values = []
    force_error = opening_error = 0.0
    # Replay exactly the original frozen controls with unchanged native integration and contacts.
    for tick, control in enumerate(reference["control"]):
        state.ctrl[:] = control
        mujoco.mj_forward(model, state)
        value = observe(model, state, info, fingers)
        values.append(value)
        _, wrench, _ = oracle(model, state, info)
        force_error = max(force_error, float(np.abs(wrench - reference["wrench"][tick]).max()))
        opening_error = max(opening_error, abs(value[0] - reference["opening"][tick]))
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        if any(w.number for w in state.warning) or not np.isfinite(state.qpos).all():
            raise RuntimeError("Native numerical warning")
    final = observe(model, state, info, fingers)
    values.append(final)
    if force_error != 0 or opening_error != 0 or bool(final[2]) != previous["physical_success"]:
        raise RuntimeError("Replay mismatch")
    # Extra terminal time is a diagnostic intervention, excluded from the original success score.
    extension = [final.copy()]
    for _ in range(500):
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        extension.append(observe(model, state, info, fingers))
        if any(w.number for w in state.warning) or not np.isfinite(state.qpos).all():
            raise RuntimeError("Terminal probe numerical warning")
    values = np.asarray(values)
    extension = np.asarray(extension)
    dt = float(model.opt.timestep)
    n = len(reference["control"])
    passed = np.flatnonzero(values[:, 2])
    later = np.flatnonzero(extension[1:, 2]) + 1
    contact_both = values[:, 3].astype(bool) & values[:, 4].astype(bool)
    successes = values[:, 2].astype(bool)
    losses = np.flatnonzero(contact_both[:-1] & ~contact_both[1:]) + 1
    result = dict(
        seed=seed,
        profile=profile,
        seconds=n * dt,
        original=previous,
        final=describe(final),
        replay_force_max_error=force_error,
        replay_opening_max_error=opening_error,
        first_success_seconds=float(passed[0] * dt) if len(passed) else None,
        last_success_seconds=float(passed[-1] * dt) if len(passed) else None,
        last_bilateral_loss_seconds=float(losses[-1] * dt) if len(losses) else None,
        last_100ms_success_fraction=float(successes[-51:].mean()),
        last_1s_bilateral_fraction=float(contact_both[-501:].mean()),
        extra_hold_first_success_seconds=float(later[0] * dt) if len(later) else None,
        extra_hold_checks={
            str(t): describe(extension[int(round(t / dt))])
            for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        },
        extra_hold_success_fraction=float(extension[1:, 2].mean()),
    )
    np.savez_compressed(
        out / "diagnostics.npz",
        observations=values,
        extension=extension,
        durations=reference["durations"],
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Identify all outcome reversals and inspect both native and fast schedules.

    Parameters:
        None; reads the completed864-run evidence without retuning any condition.
    Returns:
        None; stores six native diagnostic replays and paired outcome accounting.
    """
    rows = json.loads((BASE / "drawer_runthrough_grid1/results.json").read_text())
    pairs = [
        (a, next(b for b in rows if b["seed"] == a["seed"] and b["profile"] == 1))
        for a in rows
        if a["profile"] == 0
    ]
    reversals = [(a, b) for a, b in pairs if a["physical_success"] != b["physical_success"]]
    out = BASE / "drawer_paired_failures1"
    out.mkdir(exist_ok=False)
    transition = {
        key: []
        for key in ["success_success", "success_failure", "failure_success", "failure_failure"]
    }
    for a, b in pairs:
        key = (
            ("success" if a["physical_success"] else "failure")
            + "_"
            + ("success" if b["physical_success"] else "failure")
        )
        transition[key].append(a["seed"])
    save(
        out / "protocol.json",
        dict(
            transitions=transition,
            extension_seconds=1.0,
            acceptance="Original final gate unchanged; extra terminal hold is diagnostic only",
            columns=[
                "opening_m",
                "velocity_m_s",
                "success",
                "left_contact",
                "right_contact",
                "left_gap_m",
                "right_gap_m",
                "left_normal_N",
                "right_normal_N",
            ],
        ),
    )
    jobs = [(a["seed"], profile, str(out)) for a, _ in reversals for profile in [0, 1]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(execute, jobs))
    save(out / "results.json", results)
    save(
        out / "status.json", dict(status="completed", replays=len(results), transitions=transition)
    )
    print(
        json.dumps(
            [
                dict(
                    seed=r["seed"],
                    profile=r["profile"],
                    final=r["final"],
                    last_success=r["last_success_seconds"],
                    hold_first_success=r["extra_hold_first_success_seconds"],
                    hold_1s=r["extra_hold_checks"]["1.0"],
                )
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
