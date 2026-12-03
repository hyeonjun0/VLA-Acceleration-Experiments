# =============================================================================
# Module: robust_scheduling.robocasa_baseline
# Purpose: Record native frozen GR00T rollouts before testing duration changes
# =============================================================================
import argparse
import hashlib
import json
import random
import time
import os
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import robocasa
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy
from robocasa.utils.dataset_registry_utils import get_task_horizon
from robocasa_contact import ContactTrace

ROOT = Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
BASE = ROOT / "cache/projects/2026_gr00t_droid/robust_scheduling"


def save_json(path, value):
    """
    Write a readable result after converting numerical metadata.

    Parameters:
        path: Destination file.
        value: JSON-compatible result.
    Returns:
        None.
    """
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def controller_goals(env):
    """
    Copy controller targets without altering the native controller.

    Parameters:
        env: Native RoboSuite environment.
    Returns:
        Dictionary of numerical targets keyed by body part.
    """
    goals = {}
    # Preserve all controlled parts, including velocity-controlled mobile base.
    for name, controller in env.robots[0].part_controllers.items():
        goals[name] = {}
        for key in ("goal_pos", "goal_ori", "goal_qpos", "goal_vel", "goal_torque"):
            value = getattr(controller, key, None)
            if value is not None:
                goals[name][key] = np.asarray(value).tolist()
    return goals


def run_episode(policy, task, seed, output, max_steps):
    """
    Record one unmodified closed-loop native episode with fixed random seeds.

    Parameters:
        policy: Frozen official GR00T policy.
        task: Atomic task name.
        seed: Scene and inference random seed.
        output: Fresh destination directory.
        max_steps: Optional shorter diagnostic horizon; zero uses official horizon.
    Returns:
        Summary of observed success, native timing and elapsed inference time.
    """
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = gym.make("robocasa/" + task, split="target", seed=seed, enable_render=True)
    writer, contact_trace = None, None
    try:
        # Save the actual initialized state, not just its nominal scene seed.
        obs, _ = env.reset(seed=seed)
        native = env.unwrapped.env
        model, data = native.sim.model._model, native.sim.data._data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        initial = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, initial, spec)
        np.save(output / "initial_state.npy", initial)
        (output / "scene.xml").write_text(native.sim.model.get_xml())
        save_json(output / "episode_metadata.json", native.get_ep_meta())
        save_json(output / "initial_controller_goals.json", controller_goals(native))
        # Keep a full per-command trace for later identical-command replay.
        horizon = max_steps or get_task_horizon(task)
        actions, states, goals, successes, inference_times = [], [], [], [], []
        contact_trace = ContactTrace(native)
        native_dt = native.control_timestep
        writer = imageio.get_writer(
            output / "native.mp4", fps=round(1 / native_dt), codec="libx264", quality=7
        )
        start_time = float(data.time)
        start_wall = time.perf_counter()
        action_chunk = None
        for step in range(horizon):
            if step % 16 == 0:
                # Official inputs have one observed timestep and one batch item.
                inputs = {
                    key: (
                        np.asarray([value])
                        if key.startswith("annotation")
                        else np.asarray(value)[None]
                    )
                    for key, value in obs.items()
                }
                started = time.perf_counter()
                action_chunk = policy.get_action(inputs)
                inference_times.append(time.perf_counter() - started)
            action = {key: np.asarray(value)[step % 16] for key, value in action_chunk.items()}
            actions.append({key: value.tolist() for key, value in action.items()})
            obs, _, _, _, info = env.step(action)
            states.append(np.r_[data.qpos.copy(), data.qvel.copy()])
            goals.append(controller_goals(native))
            successes.append(bool(info["success"]))
            # Use all three actual policy views, preserving their image orientation.
            frame = np.concatenate(
                [obs[key] for key in DATA_CONFIG_MAP["panda_omron"].video_keys], axis=1
            )
            writer.append_data(frame)
            if step % 16 == 0:
                print(task, seed, "step", step, "success", successes[-1], flush=True)
            if successes[-1]:
                break
        summary = dict(
            task=task,
            seed=seed,
            mode="native_closed_loop",
            success=any(successes),
            steps=len(states),
            simulated_seconds=float(data.time) - start_time,
            wall_seconds=time.perf_counter() - start_wall,
            control_timestep=native_dt,
            physics_timestep=float(model.opt.timestep),
            integrator=int(model.opt.integrator),
            lite_physics=bool(native.lite_physics),
            official_horizon=get_task_horizon(task),
            diagnostic_horizon=max_steps,
            initial_state_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
            inference_seconds=inference_times,
            goals_are_native_resolved_targets=True,
        )
        summary["peak_arm_contact_torque_Nm"] = max(row[1] for row in contact_trace.rows)
        summary["peak_individual_arm_contact_force_N"] = max(row[2] for row in contact_trace.rows)
        np.save(output / "contact_trace.npy", contact_trace.rows)
        save_json(output / "summary.json", summary)
        save_json(output / "actions.json", actions)
        save_json(output / "controller_goals.json", goals)
        np.savez_compressed(output / "trace.npz", states=np.asarray(states), success=successes)
        print("RESULT", json.dumps(summary), flush=True)
        return summary
    finally:
        # Finalize partial recordings even when upstream inference raises.
        if contact_trace is not None:
            contact_trace.close()
        if writer is not None:
            writer.close()
        env.close()


def main():
    """
    Load the verified checkpoint once and run requested ordered baseline scenes.

    Parameters:
        None; command-line arguments select tasks, seeds and fresh output name.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", nargs="+", default=["OpenDrawer"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()
    output = BASE / args.name
    output.mkdir(parents=True, exist_ok=False)
    # Checkpoint weights remain unchanged; evaluation uses the official transforms.
    config = DATA_CONFIG_MAP["panda_omron"]
    policy = Gr00tPolicy(
        model_path=str(BASE / "robocasa365_checkpoints/gr00t_atomic_posttrained"),
        embodiment_tag="new_embodiment",
        modality_config=config.modality_config(),
        modality_transform=config.transform(),
        denoising_steps=4,
    )
    results = []
    for task in args.tasks:
        for seed in args.seeds:
            results.append(
                run_episode(policy, task, seed, output / task / ("seed_%d" % seed), args.max_steps)
            )
            save_json(output / "results.json", results)


if __name__ == "__main__":
    main()
