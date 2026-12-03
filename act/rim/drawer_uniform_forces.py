# =============================================================================
# Module: robust_scheduling.drawer_uniform_forces
# Purpose: Audit all drawer contact wrenches and joint torques under equal terminal holds
# =============================================================================
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
from drawer_load_aware_retiming import BASE, initial_problem, classify, bounds_for
from drawer_oracle_retiming import oracle
from drawer_runthrough import durations
from drawer_broad_retiming import save
from collect import gate

OUT = BASE / "drawer_uniform_forces1"
PROFILES = (0, 1, 5)


def external_loads(model, data, info, tick):
    """
    Sum external robot contact torques without gravity, actuator or internal contact forces.

    Parameters:
        model: Native MuJoCo model.
        data: Forwarded current physical state.
        info: Robot, hand and joint ownership indices.
        tick: Physical sample index for raw per-contact records.
    Returns:
        Seven arm torques, two normal-load sums, sum of force magnitudes and raw records.
    """
    total = np.zeros(model.nv)
    normal = np.zeros(2)
    magnitude = 0.0
    records = []
    value = np.zeros(6)
    finger_ids = [model.body(name).id for name in ("left_finger", "right_finger")]
    # Include only contacts crossing the robot/environment boundary, preserving actual contact points.
    for index, contact in enumerate(data.contact):
        if contact.efc_address < 0:
            continue
        b1, b2 = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        if (b1 in info["robot"]) == (b2 in info["robot"]):
            continue
        body = b1 if b1 in info["robot"] else b2
        sign = -1.0 if body == b1 else 1.0
        mujoco.mj_contactForce(model, data, index, value)
        rotation = contact.frame.reshape(3, 3).T
        force, moment = sign * (rotation @ value[:3]), sign * (rotation @ value[3:])
        contribution = np.zeros(model.nv)
        mujoco.mj_applyFT(model, data, force, moment, contact.pos, body, contribution)
        total += contribution
        magnitude += float(np.linalg.norm(force))
        if body in finger_ids:
            normal[finger_ids.index(body)] += abs(value[0])
        records.append(np.r_[tick, body, b1, b2, contact.pos, force, moment, abs(value[0])])
    return total[info["dofs"]], normal, magnitude, records


def execute(job):
    """
    Replay one unchanged schedule plus500ms while recording every2ms contact sample.

    Parameters:
        job: Scene seed, profile and frozen first-seed calibration.
    Returns:
        Full force statistics, coverage and exact prior-replay checks.
    """
    seed, profile, cal = job
    name = "seed%d_profile%d" % (seed, profile)
    out = OUT / name
    out.mkdir()
    old = dict(np.load(BASE / "drawer_runthrough_grid1" / name / "physical.npz"))
    previous = json.loads(
        (BASE / "drawer_terminal_comparison1" / name / "terminal_result.json").read_text()
    )
    model, _, info, _, _, root = initial_problem(seed, [])
    data = root["data"]
    initial = np.r_[data.qpos, data.qvel, data.act, data.ctrl, data.qacc_warmstart]
    prefix = len(old["control"])
    end = prefix + 250
    columns = (
        "wrench_hand",
        "wrench_world",
        "tau_contact",
        "normal_fingers",
        "sum_contact_force_norm",
        "mode",
        "box",
        "tau_box",
        "q",
        "v",
        "motor_torque",
        "opening",
        "success",
    )
    trace = {key: [] for key in columns}
    contact_records = []
    signature_prev, wrench_prev, event = (), np.zeros(6), -1000000
    replay_error = jacobian_error = 0.0
    unexpected_count = 0
    # Sample after applying each actual reference, before stepping the corresponding2ms interval.
    for tick in range(end + 1):
        data.ctrl[:] = old["control"][min(tick, prefix - 1)]
        mujoco.mj_forward(model, data)
        signature, wrench, unexpected = oracle(model, data, info)
        mode, event = classify(signature, wrench, tick, signature_prev, wrench_prev, event, cal)
        tau, normal, gross, contacts = external_loads(model, data, info, tick)
        rotation = data.xmat[info["hand"]].reshape(3, 3)
        world = np.r_[rotation @ wrench[:3], rotation @ wrench[3:]]
        box = bounds_for(cal, "load_level", mode)
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jp, jr, data.xpos[info["hand"]], info["hand"])
        mapping = np.vstack([rotation.T @ jp, rotation.T @ jr])[:, info["dofs"]].T
        positive, negative = np.maximum(mapping, 0), np.minimum(mapping, 0)
        tau_box = np.array(
            [positive @ box[0] + negative @ box[1], positive @ box[1] + negative @ box[0]]
        )
        # Independent contact-point summation must agree with the net hand wrench for EEF-only contacts.
        if not unexpected:
            jacobian_error = max(jacobian_error, float(np.max(np.abs(mapping @ wrench - tau))))
        unexpected_count += unexpected
        good, _ = gate("drawer", model, data, np.array([0.45, 0.03]))
        opening = float(data.qpos[model.joint("drawer_slide").qposadr[0]])
        values = (
            wrench,
            world,
            tau,
            normal,
            gross,
            mode,
            box,
            tau_box,
            data.qpos[info["arm"]].copy(),
            data.qvel[info["dofs"]].copy(),
            data.actuator_force[:7].copy(),
            opening,
            good,
        )
        for key, value in zip(columns, values):
            trace[key].append(value)
        if profile == 1:
            contact_records.extend(contacts)
        if tick < prefix:
            replay_error = max(
                replay_error,
                float(np.max(np.abs(wrench - old["wrench"][tick]))),
                abs(opening - old["opening"][tick]),
            )
            if mode != old["mode"][tick]:
                raise RuntimeError("Contact classification replay mismatch")
        signature_prev, wrench_prev = signature, wrench.copy()
        if tick < end:
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if (
                any(w.number for w in data.warning)
                or not np.isfinite(np.r_[data.qpos, data.qvel]).all()
            ):
                raise RuntimeError("Native numerical warning")
    # Check final gate and full existing force trajectory before making scientific comparisons.
    if (
        replay_error != 0
        or bool(good) != previous["rules"]["fixed_500ms"]["success"]
        or jacobian_error > 1e-8
    ):
        raise RuntimeError("Native replay or torque reconstruction mismatch")
    arrays = {key: np.asarray(value) for key, value in trace.items()}
    arrays["time"] = np.arange(end + 1) * 0.002
    arrays["initial_state"] = initial
    if profile == 1:
        arrays["contacts"] = np.asarray(contact_records).reshape(-1, 14)
    np.savez_compressed(out / "forces.npz", **arrays)
    w, tau = arrays["wrench_hand"], arrays["tau_contact"]
    global_box = np.asarray(cal["bounds"]["global_box"])
    masks = dict(
        mode_box=np.any(
            (w < arrays["box"][:, 0] - 1e-7) | (w > arrays["box"][:, 1] + 1e-7), axis=1
        ),
        global_box=np.any((w < global_box[0] - 1e-7) | (w > global_box[1] + 1e-7), axis=1),
        mapped_tau_box=np.any(
            (tau < arrays["tau_box"][:, 0] - 1e-7) | (tau > arrays["tau_box"][:, 1] + 1e-7), axis=1
        ),
        old_tau_norm=np.linalg.norm(tau, axis=1) > cal["limits"]["wmax"] + 1e-7,
    )
    # Duration-weighted coverage uses intervals only; the terminal point has zero elapsed weight.
    coverage = {
        key: dict(
            durations(mask[:-1], 0.002),
            coverage=1 - float(np.mean(mask[:-1])),
            prefix_seconds=float(np.sum(mask[:prefix]) * 0.002),
            tail_seconds=float(np.sum(mask[prefix:-1]) * 0.002),
        )
        for key, mask in masks.items()
    }
    contact = np.linalg.norm(w[:, :3], axis=1) > 1e-7
    result = dict(
        seed=seed,
        profile=profile,
        success=bool(good),
        prefix_seconds=prefix * 0.002,
        total_seconds=end * 0.002,
        intervals=end,
        samples=end + 1,
        coverage=coverage,
        force_peak_N=float(np.linalg.norm(w[:, :3], axis=1).max()),
        force_p99_N=float(np.quantile(np.linalg.norm(w[:-1, :3], axis=1), 0.99)),
        moment_peak_Nm=float(np.linalg.norm(w[:, 3:], axis=1).max()),
        tau_norm_peak_Nm=float(np.linalg.norm(tau, axis=1).max()),
        tau_component_absmax_Nm=np.max(np.abs(tau), axis=0).tolist(),
        wrench_min=w.min(axis=0).tolist(),
        wrench_max=w.max(axis=0).tolist(),
        normal_finger_peak_N=arrays["normal_fingers"].max(axis=0).tolist(),
        gross_contact_peak_N=float(arrays["sum_contact_force_norm"].max()),
        force_norm_integral_Ns=float(np.linalg.norm(w[:-1, :3], axis=1).sum() * 0.002),
        vector_impulse_world_Ns=(arrays["wrench_world"][:-1, :3].sum(axis=0) * 0.002).tolist(),
        replay_max_error=replay_error,
        jacobian_max_error=jacobian_error,
        unexpected_contacts=unexpected_count,
        initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Record all24 scenes for three methods with frozen bounds and identical endings.

    Parameters:
        None; uses archived profiles and first-seed empirical calibration.
    Returns:
        None; writes full-rate force traces and provenance in a fresh semantic directory.
    """
    OUT.mkdir(exist_ok=False)
    cal = json.loads((BASE / "drawer_broad_retiming1/calibration.json").read_text())
    save(OUT / "calibration.json", cal)
    save(
        OUT / "protocol.json",
        dict(
            seeds=list(range(30019, 30250, 10)),
            profiles=list(PROFILES),
            dt=0.002,
            final_hold=0.5,
            force="True external robot-environment contact wrench, not estimated residual",
            hand_frame="Hand body origin, axes rotating with hand; moment about that origin",
            world_frame="World axes, moment still about hand origin",
            torque="Sum mj_applyFT at actual contact points on robot bodies, arm7 only",
            boxes="Frozen global and N/L/H/R boxes from drawer_broad_retiming1; not later local forecast bounds",
            raw_contact_columns=[
                "tick",
                "robot_body",
                "body1",
                "body2",
                "px",
                "py",
                "pz",
                "Fx",
                "Fy",
                "Fz",
                "Mx",
                "My",
                "Mz",
                "normal_abs",
            ],
            warnings="Net wrench can cancel opposing finger loads; force norms and moment norms have different units",
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(
            pool.map(execute, [(s, p, cal) for s in range(30019, 30250, 10) for p in PROFILES])
        )
    for seed in range(30019, 30250, 10):
        if len({r["initial_sha256"] for r in rows if r["seed"] == seed}) != 1:
            raise RuntimeError("Paired initial states differ")
    save(OUT / "results.json", rows)
    save(
        OUT / "status.json",
        dict(status="completed", runs=len(rows), wall_seconds=time.monotonic() - start),
    )
    print(
        json.dumps(
            dict(runs=len(rows), maximum_jacobian_error=max(r["jacobian_max_error"] for r in rows)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
