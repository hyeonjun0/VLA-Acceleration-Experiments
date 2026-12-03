"""Paired fixed-seed speed-envelope experiments on the active first-lift guard."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from speedtuning_fasal.bimanual_peg_insertion import peg_contact_dynamics as task

ROOT = Path(__file__).resolve().parent
SEEDS = dict(
    screen=28700000,
    refine=28710000,
    validate=28720000,
    test=28730000,
    check=28740000,
    extra=28750000,
)
MODEL_DIR = Path(os.environ.get("PEG_MODEL_DIR", ROOT))
MODEL = MODEL_DIR / "first_lift_guard.json"
CHECKPOINT = Path(
    os.environ.get("PEG_CHECKPOINT", Path(__file__).resolve().parent / "insertion.pt")
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_features(pos):
    x, y = pos[0, :2]
    u, v = pos[1, :2]
    return (x, y, u, v, x - u, y - v, abs(y - v), abs(y - 0.5) + abs(v - 0.5))


def resolve(config, monitor):
    if "tree" not in config:
        return config
    node = config["tree"]
    features = pose_features(monitor.start)
    while "leaf" not in node:
        node = node["left"] if features[node["feature"]] <= node["threshold"] else node["right"]
    return config["programs"][node["leaf"]]


def choose(config, env, monitor, proposed):
    config = resolve(config, monitor)
    if monitor.peak == 0:
        cap = config.get("pre", 2.0)
        if "pre_after" in config and env.policy_time >= config["pre_after"][0]:
            cap = min(cap, config["pre_after"][1])
    else:
        cap = config.get("post", 1.5)
    for start, end, speed in config.get("windows", []):
        if start <= env.policy_time < end:
            cap = min(cap, proposed if speed == "q" else speed)
    after = config.get("after_socket")
    if after and 3 in monitor.events and monitor.peak < 4:
        if env.physics_steps - monitor.events[3] < after[0]:
            cap = min(cap, after[1])
    return cap


def init(use_guard=True):
    global policy, guard, hashes
    torch.set_num_threads(1)
    policy = task.RainbowSpeedPolicy.load(CHECKPOINT)
    guard = task.loadgps(MODEL) if use_guard else None
    hashes = [sha(CHECKPOINT), sha(MODEL) if use_guard else None]
    task.ROOT = ROOT
    task.OFF = SEEDS


@lru_cache(maxsize=1)
def extended_guard():
    from train_wide import MENUS

    path = MODEL_DIR / "wide_model/deployment.json"
    return task.loadgps(path), sha(path), MENUS


class SpeedSpecificGuard:
    """Assign original-range and newly introduced speeds to their own calibrated models."""

    def __init__(self, original, extended, limit):
        self.original = original
        self.extended = extended
        self.limit = limit

    def score(self, state, menu, depth, *, backup):
        rates = np.asarray(menu)
        high = rates > self.limit
        lower = np.empty(len(menu))
        for mask, model in ((high, self.extended), (~high, self.original)):
            if mask.any():
                lower[mask], _ = model.score(state, rates[mask], depth, backup=backup)
        return lower, None


@lru_cache(maxsize=1)
def transport_model():
    path = MODEL_DIR / "transport_model.json"
    head = task.Guard(json.loads(path.read_text()))
    return {"post": SpeedSpecificGuard(guard["post"], head, 1.5)}, sha(path)


def scene(job):
    cohort, domain, index, configs = job
    names = list(configs)
    # Rotate ordering so model order is not tied to simulator load.
    offset = index % len(names)
    for name in names[offset:] + names[:offset]:
        config = configs[name]
        is_base = name == "phase"
        model, model_hash, menus = (
            extended_guard() if config.get("wide") else (guard, hashes[1], None)
        )
        identifier = [hashes[0], None] if is_base else [hashes[0], model_hash, config]
        profile = None
        if config.get("split_by_speed"):
            model = {
                ph: SpeedSpecificGuard(guard[ph], model[ph], limit)
                for ph, limit in [("pre", 2.0), ("post", 1.5)]
            }
        if config.get("transport"):
            lift_guard, lift_hash = transport_model()
            identifier.append(lift_hash)
        if "wide_before" in config:
            identifier.append(hashes[1])

            def profile(e, m, ph):
                schedule = resolve(config, m)
                post_window = schedule.get("wide_post_window", (0, 0))
                if (
                    config.get("transport")
                    and m.peak == 2
                    and post_window[0] <= e.policy_time < post_window[1]
                ):
                    return lift_guard, menus["post"]
                if (ph == "pre" and e.policy_time < schedule["wide_before"]) or (
                    ph == "post" and post_window[0] <= e.policy_time < post_window[1]
                ):
                    return model, menus[ph]
                return guard, task.FREE if ph == "pre" else task.CONTACT

        task.run(
            cohort,
            domain,
            name,
            index,
            policy,
            None if is_base else model,
            identifier,
            first_lift=True,
            safety_profile=profile,
            safety_menus=menus,
            interrupt_on_socket=config.get("interrupt_on_socket", False),
            speed_cap=None if is_base else lambda e, m, q: choose(config, e, m, q),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="A JSON policy plan, or baseline for SpeedTuning alone")
    parser.add_argument("cohort", choices=list(SEEDS))
    parser.add_argument("n", type=int)
    parser.add_argument("domains", nargs="+", choices=["nominal", "ood"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configs = (
        {"phase": {}} if args.config == "baseline" else json.loads(Path(args.config).read_text())
    )
    if not configs:
        parser.error("The policy plan is empty")
    use_guard = any(name != "phase" for name in configs)
    if not CHECKPOINT.is_file():
        parser.error(f"Missing Rainbow checkpoint: {CHECKPOINT}")
    if use_guard and not MODEL.is_file():
        parser.error(f"Missing trained first-lift guard: {MODEL}")
    with mp.get_context("fork").Pool(args.workers, initializer=init, initargs=(use_guard,)) as pool:
        for _ in pool.imap_unordered(
            scene,
            [(args.cohort, d, i, configs) for i in range(args.n) for d in args.domains],
            chunksize=2,
        ):
            pass
