"""First-lift drop reference, frozen speed policy and four active acquisition rounds."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

import torch
from speedtuning_fasal.bimanual_peg_insertion import peg_contact_dynamics as task

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PEG_FIRST_LIFT_RUN_DIR", HERE / "first_lift_training"))
MODEL_DIR = Path(os.environ.get("PEG_MODEL_DIR", HERE))
CHECKPOINT = Path(os.environ.get("PEG_CHECKPOINT", HERE / "insertion.pt"))


def configure():
    torch.set_num_threads(1)
    task.ROOT = ROOT
    task.OFF = dict(
        initial=28684000, cal=28685000, acquire=28686000, final_cal=28687000, test=28688000
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def speed_policy():
    return task.RainbowSpeedPolicy.load(CHECKPOINT), sha(CHECKPOINT)


@lru_cache(maxsize=1)
def active_model(path):
    return task.loadgps(path), sha(path)


def episode(job):
    group, index, model_path = job
    if group in ("initial", "cal", "final_cal"):
        task.run(group, "nominal", "scout", index, first_lift=True)
        return
    policy, policy_hash = speed_policy()
    guard, guard_hash = active_model(model_path)
    if group == "acquire":
        arms = ("active",)
    else:
        arms = ("phase", "fasal_fast") if index % 2 == 0 else ("fasal_fast", "phase")
    for arm in arms:
        use_guard = arm != "phase"
        task.run(
            group,
            "nominal",
            arm,
            index,
            policy,
            guard if use_guard else None,
            [policy_hash, guard_hash if use_guard else None],
            first_lift=True,
        )


def freeze():
    spec = json.loads((ROOT / "active_4.json").read_text())
    for phase, params in spec.items():
        labels = []
        for i in range(64):
            record = json.loads(task.file("final_cal", "nominal", "scout", i).read_text())
            labels.extend(task.obs(record, phase))
        task.Guard(params).calibrate(labels)
    path = MODEL_DIR / "first_lift_guard.json"
    task.store(path, spec)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit-only", action="store_true", help="Skip the separate 400-scene evaluation"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not CHECKPOINT.is_file():
        parser.error(
            f"Missing Rainbow checkpoint: {CHECKPOINT}. Train it with speedtuning_fasal/train_rainbow_speed_policy.py peg or set PEG_CHECKPOINT."
        )
    configure()
    start = time.monotonic()
    with mp.get_context("spawn").Pool(args.workers, initializer=configure) as pool:
        pool.map(
            episode, [(g, i, None) for g in ("initial", "cal", "final_cal") for i in range(64)]
        )
        for n in range(5):
            task.fit(n, "active", paired_acquisition=False)
            print(f"Fit round {n}, elapsed {time.monotonic() - start:.1f}s", flush=True)
            if n < 4:
                pool.map(
                    episode,
                    [("acquire", i, ROOT / f"active_{n}.json") for i in range(8 * n, 8 * n + 8)],
                )
        deployed = freeze()
        print(f"Wrote {deployed}", flush=True)
        if not args.fit_only:
            pool.map(episode, [("test", i, deployed) for i in range(400)])
    print(f"Completed in {time.monotonic() - start:.1f}s")
