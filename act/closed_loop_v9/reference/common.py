from pathlib import Path
import hashlib, json, os, random, time, xml.etree.ElementTree as ET
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent
BASE = (
    Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
    / "cache/projects/2026_gr00t_droid/robust_scheduling"
)
CHECKPOINT = Path(os.environ.get("GROOT_CHECKPOINT", BASE / "robocasa365_checkpoints/gr00t_atomic_posttrained"))
REV = "event_clock_base_qvel_snapshot_v4"
GOAL_FIELDS = ["goal_pos", "goal_ori", "goal_qpos", "goal_qvel", "goal_vel", "goal_torque"]
STATE_FIELDS = GOAL_FIELDS + [
    "init_pos",
    "init_ori",
    "origin_pos",
    "origin_ori",
    "_goal_update_mode",
]


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, default=str))
    os.replace(temp, path)


def load_policy():
    import torch
    from gr00t.model.policy import Gr00tPolicy
    from gr00t.experiment.data_config import DATA_CONFIG_MAP

    torch.set_num_threads(4)
    cfg = DATA_CONFIG_MAP["panda_omron"]
    return Gr00tPolicy(
        model_path=str(CHECKPOINT),
        embodiment_tag="new_embodiment",
        modality_config=cfg.modality_config(),
        modality_transform=cfg.transform(),
        denoising_steps=4,
        device="cuda",
    )


def goals(n):
    return {
        name: {
            k: np.asarray(getattr(c, k)).copy()
            for k in GOAL_FIELDS
            if getattr(c, k, None) is not None
        }
        for name, c in n.robots[0].part_controllers.items()
    }


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [plain(x) for x in v]
    return v


def asset_path(value):
    if isinstance(value, str) and value.startswith("/"):
        for project in ("robocasa", "robosuite"):
            marker = f"/{project}/models/assets/"
            if marker in value:
                return project + "/models/assets/" + value.split(marker, 1)[1]
    return value


def scene_metadata(value):
    if isinstance(value, dict):
        return {key: scene_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scene_metadata(item) for item in value]
    return asset_path(value)


def canonical(xml):
    root = ET.fromstring(xml)
    for e in root.iter():
        if "file" in e.attrib:
            e.set("file", asset_path(e.get("file")))
    for e in root.iter("mesh"):
        if e.get("file", "").lower().endswith(".obj") and e.get("content_type") == "model/obj":
            del e.attrib["content_type"]
    return ET.tostring(root)


def matched_environment(task, seed, source, max_attempts=12):
    """Reject stochastic fixture placement variants; admit only the saved scene.

    The installed environment can place optional fixtures differently at the same
    seed. No geometry tolerance is relaxed and no rejected rollout is evaluated.
    """
    import gymnasium as gym, robocasa

    reference = canonical((source / "scene.xml").read_text())
    meta = json.dumps(
        scene_metadata(json.loads((source / "episode_metadata.json").read_text())), sort_keys=True, default=str
    )
    attempts = []
    for attempt in range(max_attempts):
        random.seed(seed)
        np.random.seed(seed)
        env = gym.make("robocasa/" + task, split="target", seed=seed, enable_render=True)
        env.reset(seed=seed)
        n = env.unwrapped.env
        actual = canonical(n.sim.model.get_xml())
        entry = dict(
            attempt=attempt + 1,
            scene_equal=actual == reference,
            metadata_equal=json.dumps(scene_metadata(n.get_ep_meta()), sort_keys=True, default=str) == meta,
            scene_sha256=hashlib.sha256(actual).hexdigest(),
        )
        attempts.append(entry)
        if entry["scene_equal"] and entry["metadata_equal"]:
            env.unwrapped._scene_match = dict(
                setup_revision="exact_scene_rejection_v1", attempts=attempts
            )
            return env
        env.close()
    atomic(ROOT / f"scene_match_failure_{task}_{seed}_{os.getpid()}.json", attempts)
    raise RuntimeError(
        f"Could not reproduce saved scene after {max_attempts} attempts: {task}/{seed}"
    )


def integration(n):
    m = n.sim.model._model
    d = n.sim.data._data
    v = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, v, mujoco.mjtState.mjSTATE_INTEGRATION)
    return v


def save_initial(n, out):
    np.save(out / "initial_state.npy", integration(n))
    (out / "scene.xml").write_text(n.sim.model.get_xml())
    atomic(out / "episode_metadata.json", n.get_ep_meta())
    snap = {
        name: {k: plain(getattr(c, k)) for k in STATE_FIELDS if hasattr(c, k)}
        for name, c in n.robots[0].part_controllers.items()
    }
    atomic(out / "controller_initial.json", snap)
    atomic(
        out / "gripper_initial.json",
        {
            k: plain(g.current_action)
            for k, g in n.robots[0].composite_controller.grippers.items()
            if hasattr(g, "current_action")
        },
    )


def restore_initial(n, source):
    expected = np.load(source / "initial_state.npy")
    before = integration(n)
    assert canonical(n.sim.model.get_xml()) == canonical((source / "scene.xml").read_text()), (
        "Scene mismatch"
    )
    assert json.dumps(scene_metadata(n.get_ep_meta()), sort_keys=True, default=str) == json.dumps(
        scene_metadata(json.loads((source / "episode_metadata.json").read_text())), sort_keys=True, default=str
    ), "Episode metadata mismatch"
    delta = float(np.max(np.abs(before - expected)))
    # Only restore the already validated same scene. Keep the pre-restore discrepancy as evidence.
    m = n.sim.model._model
    d = n.sim.data._data
    mujoco.mj_setState(m, d, expected, mujoco.mjtState.mjSTATE_INTEGRATION)
    n.sim.forward()
    for name, fields in json.loads((source / "controller_initial.json").read_text()).items():
        for k, v in fields.items():
            setattr(
                n.robots[0].part_controllers[name], k, np.asarray(v) if isinstance(v, list) else v
            )
    for name, value in json.loads((source / "gripper_initial.json").read_text()).items():
        n.robots[0].composite_controller.grippers[name].current_action = np.asarray(value)
    # forward recomputes derived state; reapply integration state including solver warmstart.
    mujoco.mj_setState(m, d, expected, mujoco.mjtState.mjSTATE_INTEGRATION)
    assert np.array_equal(integration(n), expected), "Snapshot restore not exact"
    return dict(
        reset_difference_before_restore=delta,
        initial_state_equal=True,
        initial_state_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
        scene_equal=True,
    )


def physics_step(n, vec, due):
    if n.lite_physics:
        n.sim.step1()
    else:
        n.sim.forward()
    n._pre_action(vec, policy_step=due)
    if n.lite_physics:
        n.sim.step2()
    else:
        n.sim.step()
    n._update_observables()


def infer(policy, obs, seed, call):
    import torch

    # Identical inference-call RNG across setting order and worker assignment.
    torch.manual_seed(seed * 100000 + call)
    torch.cuda.manual_seed_all(seed * 100000 + call)
    inputs = {
        k: (np.asarray([v]) if k.startswith("annotation") else np.asarray(v)[None])
        for k, v in obs.items()
    }
    start = time.perf_counter()
    chunk = policy.get_action(inputs)
    elapsed = time.perf_counter() - start
    assert all(np.isfinite(v).all() and len(v) == 16 for v in chunk.values())
    return chunk, elapsed


def limits(n, qpos, qvel, times):
    m = n.sim.model._model
    indices = [
        i
        for i in range(m.njnt)
        if m.jnt_limited[i]
        and m.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    ]
    # Simulator joint ranges are soft contact constraints, not hardware certification.
    max_over = 0.0
    violations = 0
    for j in indices:
        q = np.asarray(qpos)[:, m.jnt_qposadr[j]]
        lo, hi = m.jnt_range[j]
        excess = np.maximum(lo - q, q - hi)
        violations += int(np.sum(excess > 1e-6))
        max_over = max(max_over, float(np.max(excess)))
    v = np.asarray(qvel)
    tt = np.asarray(times)
    a = np.diff(v, axis=0) / np.diff(tt)[:, None] if len(v) > 1 else np.zeros_like(v)
    jerk = np.diff(a, axis=0) / np.diff(tt[1:])[:, None] if len(a) > 1 else np.zeros_like(a)
    return dict(
        position_violation_joint_samples=violations,
        max_position_excess=max_over,
        max_abs_qvel=float(np.abs(v).max()),
        max_abs_acceleration=float(np.abs(a).max()),
        max_abs_jerk=float(np.abs(jerk).max()),
        measured_sampling_hz=500,
        derivative_filter="none",
        velocity_acceleration_jerk_limit_violation="not_evaluated_no_verified_limits",
        position_limit_source="installed_MuJoCo_model_joint_ranges_soft_constraints",
    )
