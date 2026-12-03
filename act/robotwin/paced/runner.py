"""Read-only RoboTwin integration; writes ONLY to a fresh requested run folder.

Use the existing CMES resource guard and simulation virtualenv. This is an
offline causal simulator, not a wall-clock real-time hardware controller.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from core import Config, Engine
from audit import audit


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RoboTwinAdapter:
    def __init__(
        self, env, base, output, instruction, seed, read_reply, wall_idle_s=0, timing_reference=None
    ):
        import numpy as np

        self.np = np
        self.env = env
        self.base = base
        self.output = output
        self.instruction = instruction
        self.seed = seed
        self.timing_reference = timing_reference
        self.read_reply = read_reply
        self.wall_idle_s = wall_idle_s
        self.wall_idle_elapsed_s = 0.0
        self.worker = None
        self.log = None
        self.limit_violations = 0
        self.gripper_clipping_requests = 0
        (output / "ipc").mkdir()
        (output / "chunks").mkdir()
        self.limits = [
            joint.get_limits()[0].tolist()
            for joint in env.robot.left_arm_joints + env.robot.right_arm_joints
        ]

    def start_worker(self):
        self.log = open(self.output / "worker.log", "x")
        self.worker = subprocess.Popen(
            [
                str(self.base / ".venv/bin/python"),
                str(self.base / "policy_worker.py"),
                "--checkpoint",
                str(self.base / "models/smolvla_robotwin"),
                "--io-dir",
                str(self.output),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        reply = self.read_reply(self.worker)
        if not reply.get("ready") or reply.get("chunk_size") != 50:
            raise RuntimeError("Invalid policy worker: " + str(reply))
        return reply

    def initial_target(self):
        return self.capture_state("native_target")

    def capture_camera(self):
        self.env._update_render()
        self.env.cameras.update_picture()
        images = self.env.cameras.get_rgb()
        return {
            key: self.np.array(images[key]["rgb"], copy=True)
            for key in ("head_camera", "left_camera", "right_camera")
        }

    def capture_state(self, source):
        if source == "encoder":
            return self.encoder()
        robot = self.env.robot
        return [
            float(v) for v in robot.get_left_arm_jointState() + robot.get_right_arm_jointState()
        ]

    def encoder(self):
        robot = self.env.robot
        result = []
        for side in ("left", "right"):
            entity = getattr(robot, side + "_entity")
            positions = entity.get_qpos()
            joints = entity.get_active_joints()
            for joint in getattr(robot, side + "_arm_joints"):
                result.append(float(positions[joints.index(joint)]))
            leader, multiplier, offset = getattr(robot, side + "_gripper")[0]
            lo, hi = getattr(robot, side + "_gripper_scale")
            if multiplier == 0 or hi == lo:
                raise ValueError("Cannot invert gripper encoder mapping")
            physical = (float(positions[joints.index(leader)]) - offset) / multiplier
            result.append(float((physical - lo) / (hi - lo)))
        return result

    def predict(self, observation, request_id):
        ip = self.output / "ipc/observation.npz"
        op = self.output / "chunks" / ("request_%05d.npy" % request_id)
        # Include serialization, preprocessing, IPC, model and reply in measured delay.
        start = time.perf_counter()
        self.np.savez_compressed(
            ip,
            state=self.np.asarray(observation["state"]["data"], dtype=self.np.float32),
            **observation["camera"]["data"],
        )
        message = {
            "input": str(ip),
            "output": str(op),
            "instruction": self.instruction,
            "reset": request_id == 0,
            "seed": self.seed,
        }
        self.worker.stdin.write(json.dumps(message) + "\n")
        self.worker.stdin.flush()
        reply = self.read_reply(self.worker)
        if not reply.get("ok"):
            raise RuntimeError(str(reply))
        actions = self.np.load(op, allow_pickle=False)
        wall = time.perf_counter() - start
        result = {
            "actions": actions.tolist(),
            "wall_s": wall,
            "compute_s": reply["inference_seconds"],
            "sha256": fingerprint(op),
        }
        if self.timing_reference is not None:
            tick, latency, chunk_hash = self.timing_reference["requests"][request_id]
            if result["sha256"] != chunk_hash:
                raise ValueError(f"Recomputed policy chunk {request_id} differs from the reference")
            result.update(recorded_request_tick=tick, recorded_latency_s=latency)
        return result

    def apply(self, target):
        arm_values = target[:6] + target[7:13]
        outside = [
            (i, q, lo, hi)
            for i, (q, (lo, hi)) in enumerate(zip(arm_values, self.limits))
            if q < lo - 1e-6 or q > hi + 1e-6
        ]
        if outside:
            self.limit_violations += 1
            raise ValueError("Out-of-limit reference; refused, not clipped: " + str(outside))
        self.gripper_clipping_requests += sum(not 0 <= target[i] <= 1 for i in (6, 13))
        self.env.robot.set_arm_joints(target[:6], [0.0] * 6, "left")
        self.env.robot.set_arm_joints(target[7:13], [0.0] * 6, "right")
        self.env.robot.set_gripper(target[6], "left")
        self.env.robot.set_gripper(target[13], "right")

    def step(self):
        self.env.scene.step()
        # Resource pacing only, outside all inference timing. No simulated time
        # passes here and no sensor/command clock or controller gain is changed.
        if self.wall_idle_s:
            start = time.perf_counter()
            time.sleep(self.wall_idle_s)
            self.wall_idle_elapsed_s += time.perf_counter() - start

    def check_success(self):
        return self.env.check_success()

    def close(self):
        if self.worker is not None and self.worker.poll() is None:
            try:
                self.worker.stdin.write('{"stop":true}\n')
                self.worker.stdin.flush()
                self.worker.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.worker.kill()
                    self.worker.wait()
        if self.log:
            self.log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--scenario-root", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", default="click_bell")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument(
        "--timing-reference",
        type=Path,
        help="Use archived inference delays, checking every freshly predicted chunk",
    )
    args = p.parse_args()
    if args.timing_reference is not None:
        args.timing_reference = args.timing_reference.resolve()
    reference = json.loads(args.timing_reference.read_text()) if args.timing_reference else None
    cfg = Config(**json.loads(args.config.read_text())).validate()
    if reference is not None and (
        reference["task"] != args.task
        or reference["seed"] != args.seed
        or reference["config"] != json.loads(json.dumps(asdict(cfg)))
    ):
        p.error("The timing reference belongs to a different scene or configuration")
    if cfg.action_representation != "absolute_q":
        p.error(
            "Existing SmolVLA checkpoint predicts absolute q; do not relabel it as a delta model"
        )
    base, output = args.base.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scenario_path = args.scenario_root.resolve() / args.task / "seeds.json"
    accepted = json.loads(scenario_path.read_text())["accepted"]
    scenario = next((r for r in accepted if r["seed"] == args.seed), None)
    if scenario is None:
        raise ValueError("Require a recorded expert-valid paired scene, not a newly selected seed")
    sys.path.insert(0, str(base))
    from robotwin_smoke import setup_config, read_reply

    repo = base / "RoboTwin"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import numpy as np
    import sapien
    from envs import _base_task

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Run under the existing single-GPU resource guard")
    pci = (
        subprocess.check_output(
            ["nvidia-smi", "-i", visible, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .lower()
    )
    device = sapien.Device("cuda:0")
    if device.pci_string.lower().split(":")[-2:] != pci.split(":")[-2:]:
        raise RuntimeError("Renderer and model GPU mismatch")
    original_engine = _base_task.sapien.Engine

    class DeviceEngine(original_engine):
        def create_scene(self, config=None):
            if config is not None:
                sapien.physx.set_scene_config(config)
            return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])

    _base_task.sapien.Engine = DeviceEngine
    env = adapter = None
    status = {
        "status": "initializing",
        "config": asdict(cfg),
        "task": args.task,
        "seed": args.seed,
        "protocol": "causal_multirate_fcmd_kcmd_wallpaced_v1",
        "wall_time_is_not_simulation_time": True,
    }
    try:
        random.seed(args.seed)
        module = importlib.import_module("envs." + args.task)
        env = getattr(module, args.task)()
        setup = setup_config(repo, args.task)
        setup["timestep"] = 1 / cfg.physics_hz
        env.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **setup)
        # Native success fields initialized from the initial scene, not policy outcomes.
        if args.task == "open_laptop":
            face = module.get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            env.arm_tag = module.ArmTag("left" if face > 0 else "right")
        elif args.task in ("place_object_scale", "put_object_cabinet"):
            env.arm_tag = module.ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
            if args.task == "put_object_cabinet":
                env.origin_z = env.object.get_pose().p[2]
        env.eval_video_path = None
        env.set_instruction(scenario["instruction"])
        if not math.isclose(env.scene.get_timestep(), 1 / cfg.physics_hz, abs_tol=1e-9):
            raise RuntimeError("Physics timestep mismatch")
        adapter = RoboTwinAdapter(
            env,
            base,
            output,
            scenario["instruction"],
            args.seed,
            read_reply,
            cfg.wall_idle_s,
            reference,
        )
        initial_camera = adapter.capture_camera()
        native_state = np.asarray(adapter.capture_state("native_target"), dtype=np.float32)
        initial_hash = hashlib.sha256(
            b"".join([native_state.tobytes(), *[v.tobytes() for v in initial_camera.values()]])
        ).hexdigest()
        if initial_hash != scenario["initial_hash"]:
            raise RuntimeError("Initial scene differs from archived paired scene")
        if reference is not None and reference["initial_hash"] != initial_hash:
            raise ValueError("Timing reference belongs to a different initial state")
        policy_metadata = adapter.start_worker()
        provenance_files = [
            Path(__file__),
            Path(__file__).with_name("core.py"),
            Path(__file__).with_name("audit.py"),
            base / "policy_worker.py",
            repo / "envs/robot/robot.py",
            repo / "envs/_base_task.py",
            repo / "task_config/demo_clean.yml",
            base / "models/smolvla_robotwin/config.json",
        ]
        provenance_files += list((base / "models/smolvla_robotwin").glob("*.safetensors"))
        status.update(
            status="running",
            instruction=scenario["instruction"],
            initial_hash=initial_hash,
            policy_metadata=policy_metadata,
            gpu_uuid=visible,
            source_hashes={str(f): fingerprint(f) for f in provenance_files},
            joint_limits=adapter.limits,
            caveats=[
                "Native-target policy input is NOT an encoder measurement.",
                "Native PhysX joint drive runs at physics rate; actuator rate is command-latching, not a separate servo solver.",
                "Three RGB cameras are a synchronized bundle; no calibrated exposure/noise/rolling-shutter model.",
                "Source 30 Hz is dataset metadata, not verified acquisition physical time.",
                "Offline discrete-event latency emulation, not real-time process scheduling.",
            ],
        )
        (output / "status.json").write_text(json.dumps(status, indent=2))
        with open(output / "events.jsonl", "x", buffering=1) as trace:
            engine = Engine(
                cfg, adapter, lambda row: trace.write(json.dumps(row, allow_nan=False) + "\n")
            )
            result = engine.run()
        status.update(result)
        if reference is not None:
            status["timing_reference_sha256"] = fingerprint(args.timing_reference)
            if (
                result["physics_ticks"] != reference["physics_ticks"]
                or result["success"] != reference["success"]
            ):
                raise ValueError("Episode outcome differs with archived inference delays")
        status["joint_limit_violations"] = adapter.limit_violations
        status["native_gripper_clipping_requests"] = adapter.gripper_clipping_requests
        status["wall_idle_elapsed_s"] = adapter.wall_idle_elapsed_s
        status["audit"] = audit(output / "events.jsonl", cfg, result["physics_ticks"])
        if reference is not None and status["audit"]["inference_requests"] != len(
            reference["requests"]
        ):
            raise ValueError("The episode used a different number of policy chunks")
        if not status["audit"]["passed"]:
            status["status"] = "audit_failed"
            raise RuntimeError("Timing/causality audit failed")
    except BaseException as exc:
        status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        (output / "status.json").write_text(json.dumps(status, indent=2))
        if adapter:
            adapter.close()
        if env:
            env.close_env(clear_cache=True)
    print(json.dumps({k: status[k] for k in ("status", "success", "simulated_seconds", "audit")}))


if __name__ == "__main__":
    main()
