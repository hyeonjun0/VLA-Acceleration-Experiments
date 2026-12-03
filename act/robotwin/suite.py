"""One resumable task/seed group for the time-preserving 50-task suite.

Run under the existing resource_guard.py. A group screens expert-valid seeds
then evaluates the SAME scene/instruction at every requested control rate.
Integration must be verified on CMES before launching the full manifest.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

from timebase import Clocks, trajectory_value


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def rejected_empty_expert_grasp(task, env, exc):
    """Recognize the native dustbin expert indexing an already failed plan.

    Only used during expert seed screening, never during policy evaluation.
    The native grasp_actor returns (None, []) after plan_success becomes false.
    Keep all other IndexErrors visible rather than silently changing coverage.
    """
    if (
        task != "put_bottles_dustbin"
        or env is None
        or getattr(env, "plan_success", None) is not False
        or not isinstance(exc, IndexError)
        or str(exc) != "list index out of range"
    ):
        return False
    tb = exc.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    frame = tb.tb_frame
    if (
        Path(frame.f_code.co_filename).name != "put_bottles_dustbin.py"
        or frame.f_code.co_name != "play_once"
    ):
        return False
    # Verify the exact failing bytecode source line and empty planner result.
    line = traceback.extract_tb(exc.__traceback__)[-1].line or ""
    for name in ("left_action", "right_action"):
        action = frame.f_locals.get(name)
        if (
            line.strip().startswith(name + "[1][0].target_pose[2]")
            and isinstance(action, tuple)
            and len(action) == 2
            and action[0] is None
            and action[1] == []
        ):
            return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed-index", type=int, required=True)
    args = p.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    digest = hashlib.sha256(plan_bytes).hexdigest()
    if args.task not in plan["tasks"] or not 0 <= args.seed_index < plan["seeds_per_task"]:
        p.error("Task or seed index outside plan")
    base = args.base.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = out / "plan_identity.json"
    if identity.exists():
        if json.loads(identity.read_text())["sha256"] != digest:
            raise RuntimeError("Output belongs to another plan")
    else:
        atomic_json(identity, {"sha256": digest, "plan": plan})
    sys.path.insert(0, str(base))
    from robotwin_smoke import setup_config, read_reply

    repo = base / "RoboTwin"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import numpy as np
    import torch
    import sapien
    from envs import _base_task
    from envs.utils.create_actor import UnStableError
    from description.utils.generate_episode_instructions import generate_episode_descriptions

    torch.set_num_threads(2)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one physical GPU UUID")
    expected_pci = (
        subprocess.check_output(
            ["nvidia-smi", "-i", visible, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .lower()
    )
    device = sapien.Device("cuda:0")
    if device.pci_string.lower().split(":")[-2:] != expected_pci.split(":")[-2:]:
        raise RuntimeError("Renderer and policy GPUs differ")
    original_engine = _base_task.sapien.Engine

    class Engine(original_engine):
        def create_scene(self, config=None):
            if config is not None:
                sapien.physx.set_scene_config(config)
            return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])

    _base_task.sapien.Engine = Engine
    cls = getattr(importlib.import_module(f"envs.{args.task}"), args.task)
    config = setup_config(repo, args.task)
    config["timestep"] = 1 / plan["physics_hz"]
    task_dir = out / args.task
    task_dir.mkdir(exist_ok=True)
    seed_path = task_dir / "seeds.json"
    cache = (
        json.loads(seed_path.read_text())
        if seed_path.exists()
        else {"accepted": [], "screened": []}
    )
    env = proc = log = None
    run_dir = None

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, stop)

    def setup(seed):
        random.seed(seed)
        e = cls()
        try:
            e.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
            # Native eval reuses the expert's Python task object after reset.
            # Fresh paired environments must initialize the same scene-dependent
            # success-check fields, without executing any expert actions.
            if args.task == "open_laptop":
                module = importlib.import_module("envs.open_laptop")
                face = module.get_face_prod(e.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
                e.arm_tag = module.ArmTag("left" if face > 0 else "right")
            elif args.task in ("place_object_scale", "put_object_cabinet"):
                module = importlib.import_module("envs." + args.task)
                e.arm_tag = module.ArmTag("right" if e.object.get_pose().p[0] > 0 else "left")
                if args.task == "put_object_cabinet":
                    e.origin_z = e.object.get_pose().p[2]
            e.eval_video_path = None
            if abs(float(e.scene.get_timestep()) - 1 / plan["physics_hz"]) > 1e-8:
                raise RuntimeError("Physics step changed")
        except BaseException:
            try:
                e.close_env(clear_cache=True)
            except Exception:
                pass
            raise
        return e

    def observation(e):
        raw = e.get_obs()
        return {
            "state": np.asarray(raw["joint_action"]["vector"], dtype=np.float32),
            **{
                cam: raw["observation"][cam]["rgb"]
                for cam in ("head_camera", "left_camera", "right_camera")
            },
        }

    def obs_hash(arrays):
        return hashlib.sha256(b"".join(v.tobytes() for v in arrays.values())).hexdigest()

    try:
        while len(cache["accepted"]) <= args.seed_index:
            if len(cache["screened"]) >= plan["max_seed_candidates_per_task"]:
                raise RuntimeError("Insufficient expert-valid scenes; report coverage gap")
            seed = plan["first_candidate_seed"] + len(cache["screened"])
            rejection_reason = None
            try:
                env = setup(seed)
                initial_hash = obs_hash(observation(env))
                info = env.play_once()
                valid = bool(env.plan_success and env.check_success())
            except UnStableError:
                # Native evaluator also rejects unstable scenes. Other exceptions
                # remain technical errors and are not treated as policy failures.
                valid = False
                rejection_reason = "UnStableError"
            except AssertionError as exc:
                # Known native planner outcome: all candidate grasps were None.
                # Keep unrelated assertions visible as technical errors.
                frames = traceback.extract_tb(exc.__traceback__)
                if str(exc) != "target_pose cannot be None for move action." or not any(
                    f.name == "grasp_actor" for f in frames
                ):
                    raise
                valid = False
                rejection_reason = "native_grasp_planner_no_pose"
            except IndexError as exc:
                if not rejected_empty_expert_grasp(args.task, env, exc):
                    raise
                valid = False
                rejection_reason = "native_expert_empty_grasp_after_plan_failure"
            row = {"seed": seed, "expert_valid": valid}
            if rejection_reason:
                row["rejection_reason"] = rejection_reason
            if valid:
                random.seed(seed)
                descriptions = generate_episode_descriptions(args.task, [info["info"]], 1)
                if not descriptions or not descriptions[0].get("seen"):
                    raise RuntimeError("Missing episode-specific instruction")
                row.update(instruction=descriptions[0]["seen"][0], initial_hash=initial_hash)
                cache["accepted"].append(row)
            cache["screened"].append(row)
            atomic_json(seed_path, cache)
            if env is not None:
                env.close_env(clear_cache=True)
            env = None
        scenario = cache["accepted"][args.seed_index]
        run_dir = task_dir / f"seed_{scenario['seed']}"
        run_dir.mkdir(exist_ok=True)
        ipc = run_dir / "ipc"
        ipc.mkdir(exist_ok=True)
        rates = plan["control_hz"][:]
        # Rotate order by task and seed without selecting on outcomes.
        offset = (plan["tasks"].index(args.task) + args.seed_index) % len(rates)
        rates = rates[offset:] + rates[:offset]
        reference_chunk = None
        for rate in rates:
            path = run_dir / f"rate_{rate}.json"
            if path.exists():
                previous = json.loads(path.read_text())
                if previous["plan_sha256"] != digest:
                    raise RuntimeError("Mismatched episode protocol")
                if (
                    reference_chunk is not None
                    and previous["first_chunk_sha256"] != reference_chunk
                ):
                    raise RuntimeError("Prior first-chunk mismatch")
                reference_chunk = previous["first_chunk_sha256"]
                continue
            if proc is None:
                log = open(run_dir / f"worker_{os.getpid()}.log", "w")
                proc = subprocess.Popen(
                    [
                        str(base / ".venv/bin/python"),
                        str(base / "policy_worker.py"),
                        "--checkpoint",
                        str(base / "models/smolvla_robotwin"),
                        "--io-dir",
                        str(ipc),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    bufsize=1,
                )
                ready = read_reply(proc)
                if not ready.get("ready"):
                    raise RuntimeError(str(ready))
            env = setup(scenario["seed"])
            env.set_instruction(scenario["instruction"])
            arrays = observation(env)
            if obs_hash(arrays) != scenario["initial_hash"]:
                raise RuntimeError("Initial observation differs from paired scenario")
            record = {
                "task": args.task,
                "seed": scenario["seed"],
                "control_hz": rate,
                "plan_sha256": digest,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "initial_hash": scenario["initial_hash"],
                "instruction": scenario["instruction"],
                "gpu_uuid": visible,
                "policy_calls": [],
                "updates": [],
                "success": False,
            }
            clock = Clocks(rate, plan["physics_hz"], plan["replan_seconds"])
            total_ticks = int(plan["episode_seconds"] * plan["physics_hz"])
            target = actions = None
            chunk_tick = 0
            start = time.monotonic()
            for tick in range(total_ticks):
                infer, update = clock.events(tick)
                if infer:
                    # Keep IPC bounded: two files per active episode, overwritten.
                    ip, op = ipc / "observation.npz", ipc / "actions.npy"
                    np.savez_compressed(ip, **observation(env))
                    proc.stdin.write(
                        json.dumps(
                            {
                                "input": str(ip),
                                "output": str(op),
                                "instruction": scenario["instruction"],
                                "reset": tick == 0,
                                "seed": scenario["seed"],
                            }
                        )
                        + "\n"
                    )
                    proc.stdin.flush()
                    reply = read_reply(proc)
                    if not reply.get("ok"):
                        raise RuntimeError(str(reply))
                    predicted = np.load(op, allow_pickle=False)
                    if tick == 0:
                        chunk_hash = hashlib.sha256(predicted.tobytes()).hexdigest()
                        if reference_chunk is not None and reference_chunk != chunk_hash:
                            raise RuntimeError("First prediction differs across paired rates")
                        reference_chunk = chunk_hash
                        record["first_chunk_sha256"] = chunk_hash
                    actions = predicted.tolist()
                    chunk_tick = tick
                    record["policy_calls"].append(
                        {"tick": tick, "seconds": reply["inference_seconds"]}
                    )
                if update:
                    target = trajectory_value(
                        actions, (tick - chunk_tick) / plan["physics_hz"], plan["source_action_hz"]
                    )
                    record["updates"].append({"tick": tick, "chunk_tick": chunk_tick})
                    env.take_action_cnt += 1
                env.robot.set_arm_joints(target[:6], [0.0] * 6, "left")
                env.robot.set_arm_joints(target[7:13], [0.0] * 6, "right")
                env.robot.set_gripper(target[6], "left")
                env.robot.set_gripper(target[13], "right")
                env.scene.step()
                if env.check_success():
                    record["success"] = True
                    break
            record.update(
                physics_ticks=tick + 1,
                simulated_seconds=(tick + 1) / plan["physics_hz"],
                truncated=not record["success"],
                wall_seconds=time.monotonic() - start,
            )
            atomic_json(path, record)
            print(
                json.dumps(
                    {
                        k: record[k]
                        for k in ["task", "seed", "control_hz", "success", "simulated_seconds"]
                    }
                ),
                flush=True,
            )
            env.close_env(clear_cache=True)
            env = None
    except BaseException as exc:
        error_dir = run_dir or task_dir
        atomic_json(
            error_dir / f"interruption_{os.getpid()}.json",
            {
                "error": f"{type(exc).__name__}: {exc}",
                "task": args.task,
                "seed_index": args.seed_index,
                "time": time.time(),
            },
        )
        raise
    finally:
        if env is not None:
            try:
                env.close_env(clear_cache=True)
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write('{"stop":true}\n')
                proc.stdin.flush()
                proc.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if log is not None:
            log.close()


if __name__ == "__main__":
    main()
