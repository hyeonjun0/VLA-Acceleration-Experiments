"""Passive RoboCasa native-goal replay; detector cannot access truth fields."""

from pathlib import Path
import argparse, json, os, sys, time, hashlib, random
import numpy as np
import mujoco
from detector import RobotDynamics, reconstruct

BASE = (
    Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
    / "cache/projects/2026_gr00t_droid/robust_scheduling"
)
OWNER = Path(__file__).resolve().parents[1] / "rim"
sys.path.insert(0, str(OWNER))
from robocasa_timing import GoalReplay, canonical_scene_xml


def ground_truth(model, data, arm, site):
    """Evaluation only: EEF external net wrench and maximum local contact force."""
    origin = data.site_xpos[site]
    rot = data.site_xmat[site].reshape(3, 3)
    wrench = np.zeros(6)
    torque = np.zeros(model.nv)
    local_max = 0.0
    other_max = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0:
            continue
        bids = [int(model.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
        names = [model.body(b).name for b in bids]
        robot = [n.startswith(("robot0_", "mobilebase0_", "gripper0_")) for n in names]
        if robot[0] == robot[1]:
            continue
        rb = 0 if robot[0] else 1
        sign = -1 if rb == 0 else 1
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        frame = c.frame.reshape(3, 3).T
        f = sign * frame @ force[:3]
        mu = sign * frame @ force[3:]
        projected = np.zeros(model.nv)
        mujoco.mj_applyFT(model, data, f, mu, c.pos, bids[rb], projected)
        torque += projected
        if names[rb].startswith("gripper0_right_"):
            wrench += np.r_[rot.T @ f, rot.T @ (mu + np.cross(c.pos - origin, f))]
            local_max = max(local_max, float(np.linalg.norm(f)))
        elif np.linalg.norm(projected[arm]) > 1e-8:
            other_max = max(other_max, float(np.linalg.norm(f)))
    return wrench, torque[arm], local_max, other_max


def run(task, seed, root, max_steps=0):
    import gymnasium as gym
    import robocasa

    source = BASE / "robocasa_native_basic1" / task / f"seed_{seed}"
    meta = json.loads((source / "summary.json").read_text())
    actions = json.loads((source / "actions.json").read_text())
    goals = json.loads((source / "controller_goals.json").read_text())
    reference = np.load(source / "trace.npz")["states"]
    output = root / task / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    env = gym.make("robocasa/" + task, split="target", seed=seed, enable_render=True)
    hook = None
    native = None
    original = None
    try:
        env.reset(seed=seed)
        native = env.unwrapped.env
        model, data = native.sim.model._model, native.sim.data._data
        if canonical_scene_xml(native.sim.model.get_xml()) != canonical_scene_xml(
            (source / "scene.xml").read_text()
        ):
            raise ValueError("Scene XML differs; refusing unmatched replay")
        initial = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, initial, mujoco.mjtState.mjSTATE_INTEGRATION)
        if not np.array_equal(initial, np.load(source / "initial_state.npy")):
            raise ValueError("Initial state differs")
        arm = np.asarray(native.robots[0].part_controllers["right"].qvel_index)
        site = model.site("gripper0_right_grip_site").id
        estimator = RobotDynamics(model, arm, site)
        dt = float(model.opt.timestep)
        method = "step2" if native.lite_physics else "step"
        if method != "step2":
            raise ValueError("This pilot uses verified lite_physics native step1/step2")
        original = getattr(native.sim, method)
        rows = []

        def instrumented():
            q = data.qpos[estimator.qidx].copy()
            v = data.qvel[estimator.vidx].copy()
            started = time.perf_counter()
            mass, known, jac = estimator.terms(q, v)
            limit_rows = estimator.limit_rows(q)
            model_seconds = time.perf_counter() - started
            result = original()
            started = time.perf_counter()
            if np.max(np.abs(data.qfrc_applied[arm]), initial=0) > 1e-12:
                raise ValueError("Unmodeled applied arm force")
            measured_tau = data.qfrc_actuator[arm].copy()
            estimate = reconstruct(
                mass,
                known,
                estimator.damping,
                v,
                data.qvel[estimator.vidx].copy(),
                measured_tau,
                estimator.local,
                jac,
                dt,
                estimator.friction,
                limit_rows,
            )
            # Exclude native stepping from reported estimator compute time.
            estimator_ms = 1000 * (model_seconds + time.perf_counter() - started)
            truew, truet, maxf, other = ground_truth(model, data, arm, site)
            rows.append(
                dict(
                    time=float(data.time),
                    wrench=estimate["wrench"],
                    torque=estimate["torque"],
                    truth_wrench=truew,
                    truth_torque=truet,
                    truth_max_point_N=maxf,
                    truth_other_arm_N=other,
                    singular_min=estimate["singular_min"],
                    unexplained=estimate["unexplained"],
                    mass=mass,
                    known=known,
                    jac=jac,
                    v_before=v,
                    v_after=data.qvel[estimator.vidx].copy(),
                    q_robot=q,
                    limit_rows=limit_rows,
                    observable=estimate["observable"],
                    tau=measured_tau,
                    observed_constraint=data.qfrc_constraint[arm].copy(),
                    estimator_ms=estimator_ms,
                )
            )
            return result

        setattr(native.sim, method, instrumented)
        hook = GoalReplay(native)
        for name, observable in native._observables.items():
            if name.endswith("_image"):
                observable.set_enabled(False)
        wrapper = env.unwrapped
        wrapper.get_observation = lambda raw: {}
        maxerr = 0.0
        success = False
        start = time.perf_counter()
        selected = actions[:max_steps] if max_steps else actions
        for i, action in enumerate(selected):
            hook.current = goals[i]
            _, _, _, _, info = wrapper.step(
                {key: np.asarray(value) for key, value in action.items()}
            )
            state = np.r_[data.qpos.copy(), data.qvel.copy()]
            maxerr = max(maxerr, float(np.max(np.abs(state - reference[i]))))
            success |= bool(info["success"])
            if i % 64 == 0:
                print(task, seed, i, len(selected), flush=True)
        arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
        arrays["arm_local"] = estimator.local
        arrays["damping"] = estimator.damping
        arrays["friction"] = estimator.friction
        np.savez_compressed(output / "signals.npz", **arrays)
        summary = dict(
            task=task,
            seed=seed,
            intervals=len(rows),
            dt=dt,
            steps=len(selected),
            success=success,
            source_success=meta["success"],
            native_state_max_error=maxerr,
            full_episode=not max_steps,
            initial_state_equal=True,
            scene_equal=True,
            wall_seconds=time.perf_counter() - start,
            numerical_warnings=[
                dict(index=i, number=int(w.number), lastinfo=int(w.lastinfo))
                for i, w in enumerate(data.warning)
                if w.number
            ],
            estimator="Euler-corrected sensor residual; EEF damped least squares; contact truth excluded",
            source_files={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [source / "scene.xml", source / "actions.json", source / "trace.npz"]
            },
        )
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        if maxerr > 1e-7:
            raise ValueError("Passive replay parity failed: " + str(maxerr))
        print("COMPLETE", json.dumps(summary), flush=True)
    finally:
        if original is not None:
            setattr(native.sim, "step2", original)
        if hook is not None:
            hook.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()
    run(args.task, args.seed, args.out, args.max_steps)
