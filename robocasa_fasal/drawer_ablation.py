"""Prospective matched-budget evaluation on untouched drawer scenes, without outcome tuning."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .drawer_gp import HorizonTracker, Tracker
from .drawer_pilot import OUT, TASK, PhaseEpisode, environment, replay, save, plan_control_ticks
from .runner import derived_seed

METHODS = ("random4", "joint1", "joint4")
SEEDS = tuple(range(1, 11))
BUDGETS = (4, 8)
OUT = OUT / "ablation"
TEST_SLICE = slice(30, 50)
THREAD_ENV = dict(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1"
)


@lru_cache(maxsize=1)
def adapter():
    return PhaseEpisode(TASK, 1)


class Recorder(Tracker):
    def reset_log(self):
        super().reset_log()
        self.frames = []

    def observe(self, o, speed, xyz, pos, tick):
        super().observe(o, speed, xyz, pos, tick)
        self.frames.append(
            [o["pos"], o["tick"], o["end"], *o["xyz"], *o["velocity"], pos, tick, *xyz, speed]
        )


def slim(result):
    return {
        k: v
        for k, v in result.items()
        if k not in ("trajectory", "sites", "applied", "first_close_xyz")
    }


def record_path(p, tracker):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        samples=np.asarray(tracker.samples),
        frames=np.asarray(tracker.frames),
        ref=tracker.ref,
        close=tracker.close,
        length=tracker.length,
    )
    tmp.replace(p)


def baseline(job):
    demo, kind = job
    p = OUT / "reference" / f"{demo}_{kind}.json"
    if p.exists():
        return
    tr = Recorder()
    r = replay(adapter(), demo, tr, carry=kind == "carry")
    record_path(p.with_suffix(".npz"), tr)
    save(p, slim(r))


def source(demo, kind, ext):
    return OUT / "reference" / f"{demo}_{kind}.{ext}"


def fit_data(seed):
    a = PhaseEpisode(TASK, seed)
    parts = []
    clean = []
    for demo in a.initial:
        with np.load(source(demo, "fixed", "npz")) as f:
            rows = f["samples"]
        parts.append(rows)
        if json.loads(source(demo, "fixed", "json").read_text())["success"]:
            clean.append(rows)
    limits = []
    for near in (0, 1):
        data = [r[r[:, -2] == near, -1] for r in clean]
        values = np.concatenate(data) if data else []
        if not len(values):
            raise ValueError("Missing successful initial reference for calibration")
        limits.append(float(np.quantile(values, 0.99)) + 0.005)
    return list(parts), limits


def posterior(parts):
    matrix = np.concatenate(parts)
    return matrix[:, :14], matrix[:, 14:18]


def frame_obs(frame, close, length, horizon=4):
    pos, tick, end = frame[:3]
    tick = int(tick)
    return dict(
        pos=pos,
        tick=tick,
        end=end,
        phase=0,
        close=close,
        length=length,
        xyz=frame[3:6],
        velocity=frame[6:9],
        ticks=plan_control_ticks(tick, 60, horizon),
        closing=False,
    )


def try_path(tr, f):
    # Consume only the recorded prefix matching this policy. Discard on the first divergence.
    tr.ref = f["ref"]
    tr.close = int(f["close"])
    tr.length = int(f["length"])
    tr.reset_log()
    for row in f["frames"]:
        o = frame_obs(row, tr.close, tr.length, tr.horizon)
        s = tr.select(o)
        if s != row[-1]:
            return False
        tr.observe(o, s, row[11:14], row[9], int(row[10]))
    return True


def trained_rollout(method, mode, history, limits, t, seed, demo, baseline_path=None, horizon=None):
    def new():
        args = (method, mode, history, limits, np.random.default_rng(seed), t)
        return Tracker(*args) if horizon is None else HorizonTracker(horizon, *args)

    tr = new()
    if baseline_path is not None:
        with np.load(baseline_path.with_suffix(".npz")) as f:
            if try_path(tr, f):
                return json.loads(baseline_path.read_text()), tr, True
    tr = new()
    result = slim(replay(adapter(), demo, tr, carry=True))
    return result, tr, False


def train(job, *, output=OUT, horizon=None):
    seed, method = job
    a = PhaseEpisode(TASK, seed)
    parts, limits = fit_data(seed)
    t = 1
    for n, demo in enumerate(a.train[:8], 1):
        p = output / "training" / method / f"s{seed}_{n}.json"
        if p.exists():
            metrics = json.loads(p.read_text())["metrics"]
            with np.load(p.with_suffix(".npz")) as f:
                parts.append(f["samples"])
        else:
            result, tr, _ = trained_rollout(
                method,
                "train",
                posterior(parts),
                limits,
                t,
                derived_seed(seed, 700, n),
                int(demo),
                horizon=horizon,
            )
            parts.append(np.asarray(tr.samples))
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
            np.savez_compressed(tmp, samples=parts[-1])
            tmp.replace(p.with_suffix(".npz"))
            metrics = tr.metrics()
            save(p, dict(result=result, metrics=metrics))
        t += metrics["plans"]
        if n in BUDGETS:
            path = output / "models" / f"{method}_{seed}_{n}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            x, y = posterior(parts)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
            np.savez_compressed(tmp, x=x, y=y, limits=limits, t=t)
            tmp.replace(path)


@lru_cache(maxsize=64)
def snapshot(method, seed, budget, output=OUT):
    with np.load(output / "models" / f"{method}_{seed}_{budget}.npz") as snap:
        return (snap["x"], snap["y"]), snap["limits"], int(snap["t"])


def evaluate(job, *, output=OUT, horizon=None):
    method, seed, budget, demo = job
    p = output / "evaluation" / method / f"s{seed}_b{budget}_d{demo}.json"
    if p.exists():
        return
    history, limits, t = snapshot(method, seed, budget, output)
    r, tr, reused = trained_rollout(
        method, "eval", history, limits, t, 0, demo, source(demo, "carry", "json"), horizon
    )
    save(p, dict(result=r, metrics=tr.metrics(), identical_nominal_approach=reused))


def run():
    workers = environment()
    test = adapter().test[TEST_SLICE].tolist()
    init = set()
    for s in SEEDS:
        a = PhaseEpisode(TASK, s)
        init.update(map(int, a.initial))
        assert set(test).isdisjoint(
            set(a.initial) | set(a.train) | set(a.test[:20]) | {a.probe_demo}
        )
    design = dict(
        task=TASK,
        seeds=SEEDS,
        methods=METHODS,
        budgets=BUDGETS,
        heldout=test,
        control_ms=50,
        command_ms=60,
        initial_per_seed=8,
        success_margin_pp=5,
        uncertainty="same beta and 32 Fourier features; four-command joint logdet",
        intervention="approach through first closing edge only; carry 1.25x; rest 1x",
        safety="99th percentile of nominal tracking error on successful initial scenes in far/near bins + 5 mm",
        scoring="official success; paired successful duration; simulated seconds per success including failures",
    )
    manifest = OUT / "design.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(design))
    else:
        save(manifest, design)

    def stage(label, jobs, fn, chunksize=1):
        print(label, len(jobs), flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(fn, jobs, chunksize=chunksize):
                pass
        print(label, "complete", flush=True)

    refs = [(d, "fixed") for d in sorted(init | set(test))] + [(d, "carry") for d in test]
    stage("reference", refs, baseline)
    stage("training", [(s, m) for s in SEEDS for m in METHODS], train)
    jobs = [(m, s, b, d) for d in test for b in BUDGETS for s in SEEDS for m in METHODS]
    stage("evaluation", jobs, evaluate)
    save(
        OUT / "complete.json",
        dict(reference=len(refs), training=len(METHODS) * len(SEEDS) * 8, evaluations=len(jobs)),
    )


if __name__ == "__main__":
    run()
