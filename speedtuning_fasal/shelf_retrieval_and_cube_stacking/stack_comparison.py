"""Run a stacking pilot, then Rainbow / active FA-SAL comparisons as clock permits."""

from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent


import json
import subprocess
import time
import numpy as np
from compare_shelf_speed_policies import (
    PhaseGP,
    SCALES,
    SPEEDS,
    METHODS,
    RainbowTrainingConfig,
    RainbowSpeedPolicy,
    features,
    logrow,
    make_references,
    plans,
    save,
    summarize,
    torch,
    train_rainbow_speed_policy,
)
from trajectory import select_query

DEADLINE = float("inf")
STACK_PY = os.environ.get("STACK_PYTHON", sys.executable)
PROFILES = [[0.08] * 4, [0.40, 0.08, 0.40, 0.08], [0.4] * 4]


def contexts(seed, n):
    return np.random.default_rng(seed).uniform(
        [-0.07, -0.09, -0.07, 0.045], [0.07, -0.045, 0.07, 0.09], (n, 4)
    )


class ClockExpired(Exception):
    pass


class World:
    def __init__(self):
        self.proc = subprocess.Popen(
            [str(STACK_PY), "-u", str(HERE / "stack_physics.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def call(self, command, args):
        if time.time() >= DEADLINE - 3:
            raise ClockExpired
        self.proc.stdin.write(json.dumps([command, args]) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"stack physics stopped while handling {command}")
        return json.loads(line)

    def reset(self, c, offset):
        return np.array(self.call("reset", [list(c), offset]))

    def phase(self, speed):
        return self.call("phase", [float(speed)])

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=4)


def run(world, c, offset, profile, models=None):
    world.reset(c, offset)
    state = 0.0
    logs = []
    for k, speed in enumerate(profile):
        row = world.phase(speed)
        if models is not None:
            models[k].observe([*c, state, speed], [row["state"], row["margin"]])
        logs.append(row)
        state = row["state"]
        if row["status"] != "ok":
            break
    return dict(
        layout=list(c),
        speeds=list(profile),
        phases=logs,
        status=logs[-1]["status"],
        elapsed_s=logs[-1]["sim_s"],
        success=int(len(logs) == 4 and logs[-1]["status"] == "ok"),
    )


def pilot(world):
    trials = []
    best = None
    start = time.monotonic()
    for offset in (0.0, -0.008, 0.008):
        # Only try a different grasp height if the first one does not work.
        for i, c in enumerate(contexts(303011, 8)):
            for j, profile in enumerate(PROFILES):
                r = dict(run(world, c, offset, profile), case=i, offset=offset, profile_id=j)
                trials.append(r)
                logrow(OUT / "pilot.jsonl", r)
        scores = []
        for j, profile in enumerate(PROFILES):
            rows = [r for r in trials if r["offset"] == offset and r["profile_id"] == j]
            won = sum(r["success"] for r in rows)
            if won >= 6:
                scores.append((-won, sum(r["elapsed_s"] for r in rows) / won, j))
        if scores:
            best = (offset, PROFILES[min(scores)[2]])
            break
    wall_per_episode = (time.monotonic() - start) / len(trials)
    summary = {
        "trials": len(trials),
        "wall_s_per_episode": wall_per_episode,
        "reference": best,
        "selection": "at least 6/8 successes, then most successes and least total simulated time per success",
    }
    save(OUT / "pilot_summary.json", summary)
    return best, wall_per_episode


class StackSpeedEnv:
    speed_values = list(map(float, SPEEDS))
    obs_space = 8
    action_space = 4
    episode_len = 240

    def __init__(self, world, offset, seed):
        self.world, self.offset = world, offset
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.context = contexts(self.rng.integers(2**32), 1)[0]
        self.world.reset(self.context, self.offset)
        self.stage = 0
        self.speed_list = []
        return features(self.context, 0)

    def step(self, action):
        speed = self.speed_values[action]
        r = self.world.phase(speed)
        self.speed_list.append(speed)
        self.stage += 1
        done = self.stage == 4 or r["status"] != "ok"
        success = self.stage == 4 and r["status"] == "ok"
        return (
            features(self.context, self.stage),
            0.01 * (speed / 0.08) ** 2 + 100.0 * success,
            done,
            dict(physics_steps=round(r["sim_s"] / 0.05), success=success),
        )

    def observation_spec(self):
        return {"features": ["cube_a_x", "cube_a_y", "cube_b_x", "cube_b_y", "four_phase_onehot"]}

    def environment_spec(self):
        return {"task": "robosuite Stack", "step": "one motion phase", "control_hz": 20}

    def observation_encoder_state_dict(self):
        return None


def compare(world, seed, offset, fixed, decisions, ncase):
    folder = OUT / f"seed_{seed}"
    folder.mkdir(exist_ok=True)
    rounds = 24
    save(
        folder / "design.json",
        dict(
            seed=seed,
            decisions=decisions,
            paired_layouts=ncase,
            active_rounds=rounds,
            safe_seed_layouts=16,
            grasp_offset=offset,
            fixed_profile=fixed,
        ),
    )
    config = RainbowTrainingConfig(
        decisions=decisions,
        frame_skip=1,
        memory_size=2400,
        batch_size=32,
        learning_starts=64,
        exploration_steps=decisions // 2,
        gradient_steps=2,
        hidden_dim=96,
        atom_size=61,
        learning_rate=0.0004,
        checkpoint_interval=200,
    )
    checkpoint = folder / "rainbow.pt"
    training = train_rainbow_speed_policy(
        StackSpeedEnv(world, offset, 380000 + seed),
        checkpoint,
        config=config,
        seed=seed,
        device="cpu",
    )
    save(folder / "training.json", training)
    policy = RainbowSpeedPolicy.load(checkpoint, device="cpu")
    models = [PhaseGP(i) for i in range(4)]
    anchors = contexts(390000 + seed, 16)
    for i, c in enumerate(anchors):
        logrow(
            folder / "acquisition.jsonl",
            dict(run(world, c, offset, fixed, models), case=i, split="anchors"),
        )
    refs = make_references(models, anchors, scales=SCALES["fa_speed"])
    for i, c in enumerate(contexts(400000 + seed, rounds)):
        q = select_query(models, c, round_number=i + 1, references=refs, scales=SCALES["fa_speed"])
        if q["plan"]:
            r = run(world, q["layout"], offset, [p["speed_mps"] for p in q["plan"]], models)
        else:
            r = dict(status="no_certified_trajectory", elapsed_s=0.0, success=0)
        logrow(
            folder / "acquisition.jsonl",
            dict(
                r,
                case=i,
                split="active",
                query_layout=q["layout"],
                objective=q["objective"],
                feasible=q["feasible_count"],
            ),
        )
    save(folder / "active_model.json", [{"x": m.x, "y": m.y} for m in models])
    rows = []
    for i, c in enumerate(contexts(410000 + seed, ncase)):
        e, a, b = world.reset(c, offset)
        distances = np.array(
            [
                np.linalg.norm(e - (a + [0, 0, 0.105])),
                0.105 - offset,
                0.12 + np.linalg.norm((a + [0, 0, 0.12]) - (b + [0, 0, 0.145])),
                0.099 + 0.08,
            ]
        )
        batch = []
        for method, profile, info in plans(
            policy, models, c, fixed=fixed, distances=distances, rounds=rounds
        ):
            if profile is None:
                r = dict(
                    layout=list(c),
                    speeds=None,
                    status="no_certified_trajectory",
                    success=0,
                    elapsed_s=0.0,
                )
            else:
                r = run(world, c, offset, profile)
            batch.append(
                dict(
                    r,
                    case=i,
                    seed=seed,
                    method="fixed_pilot_profile" if method == METHODS[0] else method,
                    **info,
                )
            )
        rows.extend(batch)
        logrow(folder / "paired.jsonl", batch)
        summary = summarize(rows, methods=("fixed_pilot_profile", *METHODS[1:]))
        save(folder / "summary.json", summary)
    save(folder / "complete.json", dict(paired_layouts=ncase))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    world = World()
    complete = []
    try:
        best, cost = pilot(world)
        if best is None:
            save(
                OUT / "status.json",
                dict(
                    stage="pilot_failed",
                    reason="no reference succeeded in at least 6 of 8 pilot layouts",
                ),
            )
            return
        offset, fixed = best
        for seed in (131, 147, 173):
            minutes = (DEADLINE - time.time()) / 60
            # Leave enough time to evaluate all methods, including failures.
            budget = (60 * minutes - 30) / max(0.1, cost) / 1.3
            if budget < 260:
                break
            decisions = 800 if budget >= 550 else 400
            ncase = min(96, max(24, int((budget - decisions / 3 - 40) / 4)))
            save(
                OUT / "status.json", dict(stage="train_and_compare", seed=seed, completed=complete)
            )
            compare(world, seed, offset, fixed, decisions, ncase)
            complete.append(seed)
        save(OUT / "status.json", dict(stage="finished", completed_seeds=complete))
    except ClockExpired:
        save(OUT / "status.json", dict(stage="deadline", completed_seeds=complete))
    finally:
        world.close()


if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    DEADLINE = float(sys.argv[2])
    main()
