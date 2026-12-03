"""CPU policy loading, deterministic poses and per-training-seed checkpoint layout."""

import os, hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from sim_tasks import sample_box_pose
from speed_policy import RainbowSpeedPolicy

OUT = Path(__file__).resolve().parent
SEEDS = (57101, 57102, 57103, 57104, 57105)
BLOCK = 128
SPEEDS = (1.0, 1.5, 2.0, 2.5, 3.0)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def actor(checkpoint):
    torch.set_num_threads(1)
    return RainbowSpeedPolicy.load(checkpoint, device="cpu"), sha(checkpoint)


def position(seed, domain):
    return (
        np.array([0.15, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0])
        if domain == "fixed"
        else sample_box_pose(np.random.RandomState(seed))
    )


def checkpoint(task, seed, budget):
    return (
        Path(os.environ.get("CUBE_TRAINING_DIR", OUT / "training"))
        / task
        / str(seed)
        / f"model.decision-{budget}.pt"
    )
