"""Collect and calibrate the active physical-safety guard for extended simulation speeds."""

import hashlib
import json
import multiprocessing as mp
from functools import lru_cache
import os
from pathlib import Path
import torch
from speedtuning_fasal.bimanual_peg_insertion import peg_contact_dynamics as task

ROOT = Path(__file__).resolve().parent / "wide_model"
MENUS = {"pre": (0.5, 1.0, 1.5, 2.0, 3.0, 4.0), "post": (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)}
CHECKPOINT = Path(
    os.environ.get("PEG_CHECKPOINT", Path(__file__).resolve().parent / "insertion.pt")
)


def configure():
    torch.set_num_threads(1)
    task.ROOT = ROOT
    task.OFF = dict(initial=28800000, cal=28801000, acquire=28802000, final_cal=28803000)


@lru_cache(maxsize=1)
def get_policy():
    return task.RainbowSpeedPolicy.load(CHECKPOINT), hashlib.sha256(
        CHECKPOINT.read_bytes()
    ).hexdigest()


@lru_cache(maxsize=1)
def get_guard(round_id):
    path = ROOT / f"active_{round_id}.json"
    return task.loadgps(path), hashlib.sha256(path.read_bytes()).hexdigest()


def episode(job):
    group, i, n = job
    if group == "acquire":
        policy, ph = get_policy()
        guard, gh = get_guard(n)
        task.run(
            group,
            "nominal",
            "active",
            i,
            policy,
            guard,
            [ph, gh],
            first_lift=True,
            safety_menus=MENUS,
        )
    else:
        task.run(group, "nominal", "scout", i, first_lift=True, safety_menus=MENUS)


if __name__ == "__main__":
    configure()
    with mp.get_context("fork").Pool(8, initializer=configure) as pool:
        pool.map(episode, [(g, i, 0) for g in ("initial", "cal", "final_cal") for i in range(64)])
        for n in range(5):
            task.fit(n, "active", paired_acquisition=False)
            if n < 4:
                pool.map(episode, [("acquire", i, n) for i in range(8 * n, 8 * n + 8)])
    spec = json.loads((ROOT / "active_4.json").read_text())
    for phase, params in spec.items():
        labels = [
            r
            for i in range(64)
            for r in task.obs(
                json.loads(task.file("final_cal", "nominal", "scout", i).read_text()), phase
            )
        ]
        task.Guard(params).calibrate(labels)
    task.store(ROOT / "deployment.json", spec)
