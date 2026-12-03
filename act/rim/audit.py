# =============================================================================
# Module: robust_scheduling.audit
# Purpose: E0/E1 physics replay and calibration, preserving archived native controls
# =============================================================================
import argparse
import hashlib
import json
import sys
import time
import os
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
PROJECT = ROOT / "projects/2026_gr00t_droid"
CACHE = ROOT / "cache/projects/2026_gr00t_droid"
sys.path.insert(0, str(PROJECT))
from lift_task import initial_block_pose, held_above_start


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def indices(model):
    return (
        np.array([model.joint("joint%d" % i).qposadr[0] for i in range(1, 8)]),
        np.array([model.joint("joint%d" % i).dofadr[0] for i in range(1, 8)]),
    )


def reset(task, model, seed):
    """Match archived evaluator reset; thereafter only physics changes state."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    arm, _ = indices(model)
    data.qpos[arm] = [0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0]
    for name in ("finger_joint1", "finger_joint2"):
        data.qpos[model.joint(name).qposadr[0]] = 0.04
    data.ctrl[:] = np.r_[data.qpos[arm], 255]
    if task == "drawer":
        opening = rng.uniform(0, 0.025)
        model.body("cabinet").pos[:] = [0.75, rng.uniform(-0.14, -0.06), 0]
        data.qpos[model.joint("drawer_slide").qposadr[0]] = opening
    else:
        if task == "lift":
            xy, yaw = initial_block_pose(seed)
        else:
            xy, yaw = rng.uniform([0.40, -0.19], [0.50, -0.12]), rng.uniform(-0.15, 0.15)
        adr = model.joint("block_free").qposadr[0]
        data.qpos[adr : adr + 7] = [*xy, 0.026, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=500)
    return data


def source(task, seed):
    group = "action_chunking" if task == "lift" else "contact_tasks/%s" % task
    name = (
        "maniflow_delta_q_execution_grid1_obs15_ctrl15_k4_seed_%d"
        if task == "lift"
        else "freq_final1_obs15_ctrl15_k4_seed_%d"
    ) % seed
    folder = CACHE / group / "evaluations" / name
    meta = json.loads((folder / "result.json").read_text())
    if meta["status"] != "completed":
        raise ValueError("Incomplete archived rollout")
    file = folder / ("trajectory.npy" if task == "lift" else "trajectory.npz")
    archived = np.load(file)
    commands = archived if task == "lift" else archived["commands"]
    scene = CACHE / "scene.xml" if task == "lift" else CACHE / group / "validation1/scene.xml"
    return folder, file, meta, commands, archived, scene


def contact_torques(model, data):
    """Sum contact wrenches with geom2-positive convention; return per-link contributions."""
    total = np.zeros(model.nv)
    by_link = {}
    wrench = np.zeros(6)
    for i, con in enumerate(data.contact):
        if con.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        frame = con.frame.reshape(3, 3)
        force, torque = frame.T @ wrench[:3], frame.T @ wrench[3:]
        for geom, sign in ((con.geom1, -1), (con.geom2, 1)):
            body = int(model.geom_bodyid[geom])
            contribution = np.zeros(model.nv)
            mujoco.mj_applyFT(model, data, sign * force, sign * torque, con.pos, body, contribution)
            total += contribution
            name = model.body(body).name or "body_%d" % body
            by_link[name] = by_link.get(name, np.zeros(model.nv)) + contribution
    return total, by_link


def opposition(w, p):
    norm = np.linalg.norm(w, axis=-1)
    pn = np.linalg.norm(p, axis=-1)
    valid = (norm > 1e-5) & (pn > 1e-5)
    chi = -np.sum(w * p, axis=-1) / np.maximum(norm * pn, 1e-30)
    return dict(
        valid_samples=int(valid.sum()),
        satisfaction_rate=float(np.mean(chi[valid] >= -1e-10)) if valid.any() else None,
        w_norm_max=float(norm.max()),
        w_norm_p99=float(np.quantile(norm, 0.99)),
    )


def audit(task, seed, destination):
    started = time.perf_counter()
    folder, file, meta, commands, archived, scene = source(task, seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = reset(task, model, seed)
    arm, dofs = indices(model)
    dt = float(model.opt.timestep)
    steps = round(float(meta.get("simulated_seconds", meta["seconds_budget"])) / dt)
    ticks = np.rint(commands[:, 0] / dt).astype(int)
    if ticks[0] != 0 or np.any(np.diff(ticks) <= 0):
        raise ValueError("Unexpected archived native timing")
    q, v, a, p, u, w, fullq, fullv, control = [], [], [], [], [], [], [], [], []
    links = {}
    max_pd_error = max_contact_error = max_replay_error = 0.0
    saturation_samples = 0
    ki = 0
    for n in range(steps):
        if ki < len(ticks) and n == ticks[ki]:
            expected = commands[ki, 2:9] if task == "lift" else archived["qpos"][ki, arm]
            max_replay_error = max(
                max_replay_error, float(np.max(np.abs(data.qpos[arm] - expected)))
            )
            data.ctrl[:] = commands[ki, -8:]
            ki += 1
        mujoco.mj_forward(model, data)
        effort = model.actuator_gainprm[:7, 0] * (data.ctrl[:7] - data.qpos[arm])
        raw = effort + model.actuator_biasprm[:7, 2] * data.qvel[dofs]
        clipped = np.clip(raw, model.actuator_forcerange[:7, 0], model.actuator_forcerange[:7, 1])
        max_pd_error = max(max_pd_error, float(np.max(np.abs(clipped - data.actuator_force[:7]))))
        saturation_samples += int(np.any(np.abs(raw - clipped) > 1e-7))
        wc, per_link = contact_torques(model, data)
        if n % 25 == 0:
            # Contact-only efc rows exclude equality, friction loss and joint limits.
            ef = data.efc_force.copy()
            ef[data.efc_type < int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)] = 0
            check = np.zeros(model.nv)
            mujoco.mj_mulJacTVec(model, data, check, ef)
            max_contact_error = max(max_contact_error, float(np.max(np.abs(check - wc))))
        for name, value in per_link.items():
            if np.linalg.norm(value[dofs]) > 1e-8:
                record = links.setdefault(name, {"w": [], "p": []})
                record["w"].append(value[dofs].copy())
                record["p"].append(effort.copy())
        q.append(data.qpos[arm].copy())
        v.append(data.qvel[dofs].copy())
        a.append(data.qacc[dofs].copy())
        p.append(effort)
        u.append(data.actuator_force[:7].copy())
        w.append(wc[dofs].copy())
        fullq.append(data.qpos.copy())
        fullv.append(data.qvel.copy())
        control.append(data.ctrl.copy())
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or any(x.number for x in data.warning):
            raise RuntimeError("Invalid physics or native warning")
    arrays = {
        k: np.asarray(value)
        for k, value in dict(
            q=q, v=v, a=a, p=p, u=u, w=w, fullq=fullq, fullv=fullv, control=control
        ).items()
    }
    # Forward after the last step to compare exactly with the historical evaluator.
    mujoco.mj_forward(model, data)
    final_error = (
        None if task == "lift" else float(np.max(np.abs(data.qpos - archived["final_qpos"])))
    )
    passed = max_pd_error < 1e-8 and max_contact_error < 1e-7 and max_replay_error < 1e-8
    report = dict(
        task=task,
        seed=seed,
        steps=steps,
        seconds=steps * dt,
        passed=passed,
        source=str(folder.relative_to(ROOT)),
        source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        checkpoint=meta["checkpoint"],
        archived_success=meta["success"],
        checkpoint_representation=meta["action_representation"],
        input_coordinates="already absolute applied actuator targets; no second delta decoding",
        physics_dt=dt,
        integrator=int(model.opt.integrator),
        kp=model.actuator_gainprm[:7, 0].tolist(),
        kd=(-model.actuator_biasprm[:7, 2]).tolist(),
        torque_range=model.actuator_forcerange[:7].tolist(),
        position_range=[model.joint("joint%d" % i).range.tolist() for i in range(1, 8)],
        controller="native affine position actuator, state-dependent force, implicitfast integration",
        servo_note="500 Hz physics; no separate sample-held torque servo in this implementation",
        pd_max_error=max_pd_error,
        contact_reconstruction_max_error=max_contact_error,
        archived_q_max_error=max_replay_error,
        final_qpos_max_error=final_error,
        saturation_fraction=saturation_samples / steps,
        opposition=opposition(arrays["w"], arrays["p"]),
        per_link={k: opposition(np.asarray(t["w"]), np.asarray(t["p"])) for k, t in links.items()},
        velocity_abs_max=np.abs(arrays["v"]).max(axis=0).tolist(),
        acceleration_abs_max=np.abs(arrays["a"]).max(axis=0).tolist(),
        wall_seconds=time.perf_counter() - started,
        fresh_policy_inference=False,
        certified_reachability=False,
        force_bounds_are_assumptions=True,
    )
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination / "physics.npz", **arrays)
    write_json(destination / "result.json", report)
    if not passed:
        raise RuntimeError("E0 failed: inspect " + str(destination / "result.json"))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        raise ValueError("Use a semantic output name")
    out = CACHE / "robust_scheduling" / args.name
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "protocol.json",
        dict(
            tasks=["lift", "push", "drawer"],
            offsets=[0, 10, 20],
            calibration_offset=0,
            evaluation_offsets=[10, 20],
            seed_selection="first three ordered identities; no success filtering",
            historical_test_reuse=True,
            fresh_untouched_test=False,
            cpu_workers=1,
            gpu_workers=0,
            e0="exact archived native-control physical replay",
            e1="contact-only generalized torque and per-link opposition",
            bounds="1.2 times per-joint calibration peak; force uses 1.2 times calibration norm maximum",
            calibration_is_not_hardware_limit=True,
            certified=False,
        ),
    )
    rows = []
    try:
        for task in ("lift", "push", "drawer"):
            for offset in (0, 10, 20):
                seed = (3009 if task == "lift" else 30009) + offset
                write_json(
                    out / "status.json",
                    dict(status="running", task=task, seed=seed, completed=len(rows), total=9),
                )
                row = audit(task, seed, out / ("%s_seed%d" % (task, seed)))
                rows.append(row)
                write_json(out / "summary.json", rows)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in ("task", "seed", "passed", "opposition", "wall_seconds")
                        }
                    ),
                    flush=True,
                )
        limits = {}
        for task in ("lift", "push", "drawer"):
            group = [x for x in rows if x["task"] == task]
            base = group[0]
            vmax = 1.2 * np.asarray(base["velocity_abs_max"])
            amax = 1.2 * np.asarray(base["acceleration_abs_max"])
            wmax = 1.2 * base["opposition"]["w_norm_max"]
            validations = []
            for row in group[1:]:
                z = np.load(out / ("%s_seed%d" % (task, row["seed"])) / "physics.npz")
                validations.append(
                    dict(
                        seed=row["seed"],
                        velocity_exceedance_fraction=float(
                            np.mean(np.any(np.abs(z["v"]) > vmax, axis=1))
                        ),
                        acceleration_exceedance_fraction=float(
                            np.mean(np.any(np.abs(z["a"]) > amax, axis=1))
                        ),
                        force_bound_exceedance_fraction=float(
                            np.mean(np.linalg.norm(z["w"], axis=1) > wmax)
                        ),
                    )
                )
            limits[task] = dict(
                calibration_seed=base["seed"],
                velocity=vmax.tolist(),
                acceleration=amax.tolist(),
                wmax=wmax,
                wmin=0,
                margin=1.2,
                validation=validations,
                meaning="experimental thresholds, not hardware limits or enforced contact bounds",
            )
        write_json(out / "limits.json", limits)
        write_json(out / "status.json", dict(status="completed", completed=9, total=9))
    except Exception as exc:
        write_json(out / "status.json", dict(status="error", completed=len(rows), error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
