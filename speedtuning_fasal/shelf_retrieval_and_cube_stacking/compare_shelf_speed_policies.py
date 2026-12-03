"""Train shelf-specific Rainbow controllers and evaluate frozen, paired policies."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from evaluate_shelf_retrieval import episode, layouts
from shelf_scene import DT, Shelf
from shelf_task import execute, SPEEDS
from shelf_speed_policy import PhaseGP, SafetyScales
from trajectory import make_references, predict_rollouts

HERE = Path(__file__).resolve().parent
from speed_policy import RainbowSpeedPolicy
from speed_training import RainbowTrainingConfig, train_rainbow_speed_policy
import torch

FIXED = [0.40, 0.08, 0.40, 0.40]
SCALES = {
    "fa_speed": SafetyScales(beta_g_scale=0.04, beta_f_scale=0.01),
    "fa_lowrisk": SafetyScales(beta_g_scale=0.16, beta_f_scale=0.04),
}
METHODS = ("fixed_grasp_slow", "speedtuning", *SCALES)
ROUNDS = 40
CASES = 128


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def logrow(path, data):
    with path.open("a") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def features(context, stage):
    return np.asarray([*context, *np.eye(4)[min(stage, 3)]], dtype=np.float32)


class ShelfSpeedEnv:
    speed_values = [float(v) for v in SPEEDS]
    obs_space = 8
    action_space = 4
    episode_len = round(8.42 / DT)

    def __init__(self, scene, seed):
        self.scene = scene
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.context = layouts(self.rng.integers(0, 2**32), 1)[0]
        depth, gap, side, mass = self.context
        self.scene.reset(depth, gap, mass, side)
        self.stage = 0
        self.speed_list = []
        return features(self.context, self.stage)

    def step(self, action):
        speed = self.speed_values[action]
        result = execute(self.scene, self.stage, speed)
        self.speed_list.append(speed)
        self.stage += 1
        done = self.stage == 4 or result["status"] != "ok"
        success = self.stage == 4 and result["status"] == "ok"
        reward = 0.01 * (speed / SPEEDS[0]) ** 2 + 100.0 * success
        return (
            features(self.context, self.stage),
            reward,
            done,
            {"physics_steps": self.scene.elapsed, "success": success},
        )

    def observation_spec(self):
        return {"features": ["depth", "back_gap", "side", "mass_scale", "four_phase_onehot"]}

    def environment_spec(self):
        return {"task": "shelf_retrieval", "step": "one physical motion phase", "physics_dt": DT}

    def observation_encoder_state_dict(self):
        return None


def acquire(scene, seed, out):
    models = [PhaseGP(i) for i in range(4)]
    anchors = layouts(130000 + seed, 16)
    for idx, context in enumerate(anchors):
        profile = FIXED if idx % 2 else [0.08] * 4
        row = episode(
            scene,
            context,
            models,
            "initial",
            idx,
            "known_profile",
            [],
            None,
            planned_speeds=profile,
            update=True,
        )
        logrow(out / "acquisition.jsonl", dict(row, speeds=profile))
    refs = make_references(models, anchors, scales=SCALES["fa_speed"])
    for idx, context in enumerate(layouts(140000 + seed, ROUNDS)):
        queries = []
        row = episode(
            scene,
            context,
            models,
            "active",
            idx,
            "fa_sal",
            [],
            None,
            update=True,
            references=refs,
            queries=queries,
            scales=SCALES["fa_speed"],
        )
        logrow(out / "acquisition.jsonl", dict(row, query=queries[0]))
    save(out / "active_model.json", [{"x": m.x, "y": m.y} for m in models])
    return models


def plans(policy, models, context, *, fixed=FIXED, distances=None, rounds=ROUNDS):
    states = np.stack([features(context, i) for i in range(4)])
    with torch.inference_mode():
        q = policy.network(torch.from_numpy(states)).numpy()
    yield METHODS[0], fixed, {}
    yield METHODS[1], SPEEDS[q.argmax(axis=1)], {}
    for method, scale in SCALES.items():
        paths = predict_rollouts(models, context, t=rounds + 1, scales=scale)
        slack = paths.margins.min(axis=1)
        feasible = np.flatnonzero(slack >= 0)
        info = {"feasible": len(feasible), "best_slack_m": float(slack.max())}
        if len(feasible) == 0:
            yield method, None, info
            continue
        # Among safe profiles within 100 ms of the fastest, retain Rainbow's
        # strongest predicted stage actions. Break equal Q scores by duration.
        duration = (
            paths.nominal_motion_s if distances is None else (distances / paths.speeds).sum(axis=1)
        )
        near = feasible[duration[feasible] <= duration[feasible].min() + 0.100]
        scores = q[np.arange(4), np.searchsorted(SPEEDS, paths.speeds[near])].sum(axis=1)
        best = near[np.lexsort((duration[near], -scores))[0]]
        yield method, paths.speeds[best], dict(info, chosen_slack_m=float(slack[best]))


def summarize(rows, methods=METHODS):
    summary = {}
    for name in methods:
        selected = [r for r in rows if r["method"] == name]
        if not selected:
            continue
        successes = sum(r["success"] for r in selected)
        seconds = sum(r["elapsed_s"] for r in selected)
        refused = sum(r["status"] == "no_certified_trajectory" for r in selected)
        summary[name] = {
            "cases": len(selected),
            "success": successes,
            "success_rate": successes / len(selected),
            "refused": refused,
            "refusal_rate": refused / len(selected),
            "sim_s_per_attempt": seconds / len(selected),
            "total_sim_s_per_success": seconds / successes if successes else None,
            "status": dict(Counter(r["status"] for r in selected)),
        }
    return summary


def worker(seed, out):
    out.mkdir(parents=True, exist_ok=True)
    scene = Shelf()
    torch.set_num_threads(1)
    cfg = RainbowTrainingConfig(
        decisions=2400,
        batch_size=48,
        learning_starts=96,
        exploration_steps=1200,
        memory_size=4000,
        frame_skip=1,
        gradient_steps=2,
        atom_size=61,
        hidden_dim=96,
        learning_rate=0.0004,
        checkpoint_interval=600,
    )
    checkpoint = out / "rainbow.pt"
    if not checkpoint.exists():
        training = train_rainbow_speed_policy(
            ShelfSpeedEnv(scene, 120000 + seed), checkpoint, config=cfg, seed=seed, device="cpu"
        )
        save(out / "training.json", training)
    if (out / "active_model.json").exists():
        models = [PhaseGP(k) for k in range(4)]
        for m, values in zip(models, json.loads((out / "active_model.json").read_text())):
            for x, y in zip(values["x"], values["y"]):
                m.observe(x, y)
    else:
        (out / "acquisition.jsonl").write_text("")
        models = acquire(scene, seed, out)
    policy = RainbowSpeedPolicy.load(checkpoint, device="cpu")
    paired = out / "paired.jsonl"
    rows = (
        [r for line in paired.read_text().splitlines() for r in json.loads(line)]
        if paired.exists()
        else []
    )
    for idx, context in enumerate(layouts(170000 + seed, CASES)):
        if idx < len(rows) // len(METHODS):
            continue
        batch = []
        for name, profile, info in plans(policy, models, context):
            if profile is None:
                row = dict(
                    case=idx,
                    method=name,
                    success=0,
                    status="no_certified_trajectory",
                    elapsed_s=0.0,
                    completed_phases=0,
                )
            else:
                row = episode(
                    scene, context, models, "test", idx, name, [], None, planned_speeds=profile
                )
            batch.append(
                dict(
                    row,
                    seed=seed,
                    layout=list(context),
                    speeds=None if profile is None else list(profile),
                    **info,
                )
            )
        logrow(paired, batch)
        rows.extend(batch)
        save(out / "summary.json", summarize(rows))
    save(
        out / "complete.json",
        {"paired_cases": len(rows) // len(METHODS), "completed_at": time.time()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    worker(args.seed, args.output)
