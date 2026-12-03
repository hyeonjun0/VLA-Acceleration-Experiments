"""Bounded paired RoboTwin smoke, NOT a 50-task reproduction.

Calibrate on distinct seeds; keep all seed outcomes, physical gates, and native
RoboTwin controllers. No robot hardware is controlled by this script.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time
import numpy as np
import yaml
from upcycling import Selector

ROOT = Path(__file__).resolve().parent


def read_reply(proc, timeout=240):
    if not select.select([proc.stdout], [], [], timeout)[0]:
        raise TimeoutError("Policy worker timed out")
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"Policy worker exited ({proc.poll()}); see policy-worker.log")
    return json.loads(line)


def setup_config(repo, task):
    config = repo / "task_config"
    args = yaml.safe_load((config / "demo_clean.yml").read_text())
    embs = yaml.safe_load((config / "_embodiment_config.yml").read_text())
    file = Path(embs["aloha-agilex"]["file_path"])
    if not file.is_absolute():
        file = repo / file
    robot = yaml.safe_load((file / "config.yml").read_text())
    cams = yaml.safe_load((config / "_camera_config.yml").read_text())
    cam = cams[args["camera"]["head_camera_type"]]
    args.update(
        task_name=task,
        task_config="demo_clean",
        render_freq=0,
        collect_data=False,
        eval_video_log=False,
        eval_mode=True,
        left_robot_file=str(file),
        right_robot_file=str(file),
        dual_arm_embodied=True,
        left_embodiment_config=robot,
        right_embodiment_config=robot,
        head_camera_h=cam["h"],
        head_camera_w=cam["w"],
    )
    return args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robotwin", type=Path, default=ROOT / "RoboTwin")
    p.add_argument("--policy-python", default=str(ROOT / ".venv/bin/python"))
    p.add_argument("--checkpoint", default=str(ROOT / "models/smolvla_robotwin"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", default="click_bell")
    p.add_argument("--instruction", default="Click the bell.")
    p.add_argument("--max-actions", type=int, default=60)
    p.add_argument("--ratio", type=float, default=1.5)
    p.add_argument("--scene-only", action="store_true")
    args = p.parse_args()
    if args.max_actions < 1:
        p.error("--max-actions must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ipc = out / "ipc"
    ipc.mkdir()
    repo = args.robotwin.resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    selector = Selector()
    records = []
    pool = []
    proc = None
    env = None
    manifest = {
        "status": "running",
        "kind": "bounded_smoke_not_benchmark",
        "task": args.task,
        "checkpoint": args.checkpoint,
        "ratio": args.ratio,
        "h": 10,
        "H": 50,
        "max_actions": args.max_actions,
        "calibration_seeds": [1000, 1001, 1002],
        "evaluation_seeds": [2000],
        "instruction": args.instruction,
        "control": "unmodified native RoboTwin qpos/TOPP; no fixed-Hz claim",
    }
    (out / "status.json").write_text(json.dumps(manifest, indent=2))
    try:
        cls = getattr(importlib.import_module(f"envs.{args.task}"), args.task)
        config = setup_config(repo, args.task)
        if not args.scene_only:
            log = open(out / "policy-worker.log", "w")
            proc = subprocess.Popen(
                [
                    args.policy_python,
                    str(ROOT / "policy_worker.py"),
                    "--checkpoint",
                    args.checkpoint,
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
            manifest["policy_metadata"] = ready
        runs = [
            ("calibration", 1000, 30),
            ("calibration", 1001, 30),
            ("calibration", 1002, 30),
            ("baseline", 2000, args.max_actions),
            ("upcycling", 2000, args.max_actions),
        ]
        if args.scene_only:
            runs = [("scene", 1000, 0)]
        tau = 0.0
        for mode, seed, limit in runs:
            env = cls()
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
            env.set_instruction(args.instruction)
            env.eval_video_path = None
            calls = []
            steps = 0
            success = False
            raw = env.get_obs()
            print(f"RUN {mode} seed={seed} limit={limit}", flush=True)
            if mode == "scene":
                import imageio.v3 as iio

                for cam in ("head_camera", "left_camera", "right_camera"):
                    iio.imwrite(out / f"{cam}.png", raw["observation"][cam]["rgb"])
                np.savez_compressed(
                    ipc / "scene.npz",
                    state=np.asarray(raw["joint_action"]["vector"], dtype=np.float32),
                    **{
                        cam: raw["observation"][cam]["rgb"]
                        for cam in ("head_camera", "left_camera", "right_camera")
                    },
                )
            if mode == "upcycling":
                tau = selector.calibrate(pool, args.ratio)
                (out / "calibration.json").write_text(
                    json.dumps(
                        {
                            "threshold": tau,
                            "ratio": args.ratio,
                            "pool_size": len(pool),
                            "seeds": [1000, 1001, 1002],
                            "uses_success_labels": False,
                            "mean_calibration_horizon": float(
                                np.mean([10 + np.searchsorted(s, tau, side="right") for s in pool])
                            ),
                        },
                        indent=2,
                    )
                )
            while steps < limit and not success:
                call_id = len(calls)
                ip = ipc / f"{mode}_{seed}_{call_id}.npz"
                op = ipc / f"{mode}_{seed}_{call_id}.npy"
                raw = env.get_obs()
                np.savez_compressed(
                    ip,
                    state=np.array(raw["joint_action"]["vector"], dtype=np.float32),
                    **{
                        cam: raw["observation"][cam]["rgb"]
                        for cam in ("head_camera", "left_camera", "right_camera")
                    },
                )
                req = {
                    "input": str(ip),
                    "output": str(op),
                    "instruction": args.instruction,
                    "reset": call_id == 0,
                    "seed": seed,
                }
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                reply = read_reply(proc)
                if not reply.get("ok"):
                    raise RuntimeError(str(reply))
                actions = np.load(op, allow_pickle=False)
                h, signal = selector.select(actions, tau if mode == "upcycling" else 0.0)
                if mode == "calibration":
                    pool.append(signal)
                executed = 0
                for action in actions[: min(h, limit - steps)]:
                    env.take_action(action, action_type="qpos")
                    steps += 1
                    executed += 1
                    success = bool(env.eval_success or env.check_success())
                    if success:
                        break
                calls.append(
                    {
                        "selected_horizon": h,
                        "executed": executed,
                        "signal": signal.tolist(),
                        "inference_seconds": reply["inference_seconds"],
                    }
                )
                print(
                    f"CALL {mode} {call_id}: selected={h} executed={executed} total={steps} success={success}",
                    flush=True,
                )
            record = {
                "mode": mode,
                "seed": seed,
                "success": success,
                "actions": steps,
                "calls": calls,
                "truncated": not success and limit > 0 and steps >= limit,
            }
            records.append(record)
            with open(out / "episodes.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            env.close_env(clear_cache=True)
            env = None
        manifest.update(
            status="completed",
            threshold=tau,
            episodes=len(records),
            results=[
                {k: v for k, v in r.items() if k != "calls"} | {"policy_calls": len(r["calls"])}
                for r in records
            ],
        )
    except Exception as e:
        manifest.update(status="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        (out / "status.json").write_text(json.dumps(manifest, indent=2))
        if env is not None:
            try:
                env.close_env(clear_cache=True)
            except Exception:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.stdin.write('{"stop":true}\n')
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=10)


if __name__ == "__main__":
    main()
