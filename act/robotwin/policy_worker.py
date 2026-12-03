"""Long-lived SmolVLA inference worker; stdin/stdout JSON, data in local NPZs.

Runs in the policy venv, separate from RoboTwin's NumPy<2 environment.
Only paths inside --io-dir are accepted. No socket or external service is used.
"""

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--io-dir", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    root = Path(args.io_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def checked(path):
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Path outside IPC directory")
        return path

    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from safetensors.numpy import load_file
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

        torch.set_num_threads(2)
        cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
        if not isinstance(cfg, SmolVLAConfig):
            raise ValueError("Expected SmolVLA checkpoint")
        cfg.device = args.device
        cfg.load_vlm_weights = False  # the policy checkpoint already contains the backbone
        cfg.n_action_steps = cfg.chunk_size
        stats = load_file(
            str(
                Path(args.checkpoint)
                / "policy_preprocessor_step_5_normalizer_processor.safetensors"
            )
        )
        if stats["observation.state.mean"].shape != (14,):
            raise ValueError("Checkpoint normalization does not match RoboTwin 14-D state")
        policy = SmolVLAPolicy.from_pretrained(args.checkpoint, config=cfg).to(args.device).eval()
        pre, post = make_pre_post_processors(
            cfg,
            pretrained_path=args.checkpoint,
            preprocessor_overrides={"device_processor": {"device": args.device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
    print(
        json.dumps(
            {
                "ready": True,
                "chunk_size": cfg.chunk_size,
                "state_stats_dim": 14,
                "config_state_dim": cfg.input_features["observation.state"].shape[0],
            }
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("stop"):
                break
            with np.load(checked(request["input"]), allow_pickle=False) as data:
                state = np.asarray(data["state"], dtype=np.float32)
                if state.shape != (14,) or not np.isfinite(state).all():
                    raise ValueError("Invalid state")
                batch = {
                    "observation.state": torch.from_numpy(state),
                    "task": request["instruction"],
                }
                for i, cam in enumerate(("head_camera", "left_camera", "right_camera"), 1):
                    frame = data[cam]
                    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                        raise ValueError(f"Invalid RGB camera: {cam}")
                    batch[f"observation.images.camera{i}"] = (
                        torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255.0
                    )
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                if request.get("reset"):
                    policy.reset()
                    torch.manual_seed(int(request["seed"]))
                batch = pre(batch)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                start = time.perf_counter()
                actions = post(policy.predict_action_chunk(batch))[0].cpu().numpy()
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError("Invalid action chunk")
            np.save(checked(request["output"]), actions, allow_pickle=False)
            print(
                json.dumps(
                    {"ok": True, "inference_seconds": elapsed, "shape": list(actions.shape)}
                ),
                flush=True,
            )
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"ok": False, "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
