"""Matched 10 cm placement experiment with horizontal geometry in the carry success head."""

import argparse
import hashlib
from functools import lru_cache
from itertools import product

import numpy as np
from numba import njit

from . import drawer_mark_fasal as marked
from .casa_episode import DATA
from .drawer_ablation import adapter
from .drawer_carry_experiment import BUDGET, HORIZON, CarryRecorder, stage
from .drawer_carry_placement import RADIUS_M, object_reference
from .drawer_carry_policy import CarryPolicy, features
from .drawer_carry_target import TARGET, originals, target_adapter
from .drawer_event_report import logistic_fit
from .drawer_offset_success_m8 import RATES
from .drawer_pilot import SPEEDS, TASK, save
from .drawer_report import read


OUT = marked.OUT.parent / "carry_mark_geometry"
ARMS = ("fixed_100", "old_g", "geometry_g")


@njit(cache=True)
def reference_xy(ref, frame):
    # Reference clock in hundredths of a demonstration frame.
    i = min(frame // 100, len(ref) - 1)
    j = min(i + 1, len(ref) - 1)
    return ref[i] + (frame % 100) / 100.0 * (ref[j] - ref[i])


@njit(cache=True)
def geometry_xy(ref, frame, residual):
    remaining = ref[-1] - (reference_xy(ref, frame) + residual)
    return np.array([remaining[0], remaining[1], residual[0], residual[1]]) / RADIUS_M


@njit(cache=True)
def geometry_logits(ref, frame, residual, boundary, length, slip, velocity, grasped, g):
    z = geometry_xy(ref, frame, residual)
    shared = z @ g[12:16]
    interaction = z @ g[16:20]
    logits = np.empty(4)
    for i, rate in enumerate(RATES):
        x = features(frame, boundary, length, slip, velocity, grasped, rate)
        logits[i] = x @ g[:12] + shared + (rate - 100.0) / 25.0 * interaction
    return logits


class GeometryObservation:
    def reset(self, env, monitor, demo, close, length):
        super().reset(env, monitor, demo, close, length)
        self.ref = np.ascontiguousarray(object_reference(self.folder, demo, env)[:, :2])
        if len(self.ref) != length:
            raise ValueError("Action path and object reference clocks differ")

    def sample(self, obs):
        super().sample(obs)
        frame = round(obs["pos"] * 100)
        actual = self.env.sim.data.body_xpos[self.monitor.body, :2]
        self.residual = actual - reference_xy(self.ref, frame)


class GeometryRecorder(GeometryObservation, CarryRecorder):
    def __init__(self, folder, speed):
        super().__init__(speed)
        self.folder = folder

    def reset(self, env, monitor, demo, close, length):
        super().reset(env, monitor, demo, close, length)
        self.geometry = []

    def select(self, obs):
        rate = super().select(obs)
        self.geometry.append(geometry_xy(self.ref, round(obs["pos"] * 100), self.residual).tolist())
        return rate


class GeometryPolicy(GeometryObservation, CarryPolicy):
    def __init__(self, case, folder):
        demo = ("target", case["episode"]) if folder == TARGET else case["episode"]
        super().__init__(case["seed"], demo, horizon=HORIZON)
        self.folder = folder
        fit = geometry_model(case["seed"])
        if fit["baseline_sha256"] != marked.marked_model(case["seed"])[1] or not np.array_equal(
            fit["f"], self.f
        ):
            raise ValueError("Transition or baseline model mismatch")
        self.g = np.array(fit["g"])

    def logits(self, state):
        frame, _, slip, velocity = state
        return geometry_logits(
            self.ref,
            frame,
            self.residual,
            self.bound,
            self.length,
            slip,
            velocity,
            self.grasped,
            self.g,
        )


def training_path(demo, index):
    return OUT / "training" / f"d{demo}" / f"speed{index}.json"


def collect(job):
    demo, index = job
    dest = training_path(demo, index)
    if dest.exists():
        return
    base = adapter()
    policy = GeometryRecorder(base.folder, SPEEDS[index])
    result = marked.mark.replay_to_mark(base, demo, policy)
    original = marked.marked_branch(demo, index)
    label = read(marked.mark.path_for(demo, index))
    if (
        any(result[k] != label[k] for k in result)
        or policy.entry != original["entry"]
        or policy.rows != original["rows"]
        or len(policy.geometry) != len(policy.rows)
    ):
        raise ValueError(f"Geometry collection changed the physical training run {job}")
    save(dest, dict(demo=demo, index=index, geometry=policy.geometry))


@lru_cache(maxsize=10)
def geometry_model(seed):
    return read(OUT / "models" / f"s{seed}.json")


def fit_models(training):
    for seed, demos in training.items():
        baseline, digest = marked.marked_model(int(seed))
        if baseline["fit_scenes"] != demos or len(set(demos)) != 8 + BUDGET:
            raise ValueError("Changed training split")
        rows, labels, weights = [], [], []
        for demo, index in product(demos, range(len(SPEEDS))):
            branch = marked.marked_branch(demo, index)
            geometry = read(training_path(demo, index))
            if (geometry["demo"], geometry["index"]) != (demo, index):
                raise ValueError("Geometry does not belong to this branch")
            for raw, z in zip(branch["rows"], geometry["geometry"], strict=True):
                slip, vel, grasped, pos, _, end, length, _, speed, _, _ = raw
                rate = round(speed * 100)
                x = features(round(pos * 100), round(end * 100), length, slip, vel, grasped, rate)
                rows.append(np.r_[x, z, (rate - 100.0) / 25.0 * np.asarray(z)])
                labels.append(int(branch["success"]))
                weights.append(1.0 / (len(SPEEDS) * len(branch["rows"])))
        x, y, w = np.array(rows), np.array(labels), np.array(weights)
        if (
            len(y) != baseline["carry_observations"]
            or not np.isclose(w.sum(), len(baseline["reached_scenes"]))
            or not np.allclose(
                logistic_fit(np.ascontiguousarray(x[:, :12]), y, w),
                baseline["g"],
                rtol=1e-7,
                atol=1e-9,
            )
        ):
            raise ValueError(f"Failed to reproduce baseline g for seed {seed}")
        save(
            OUT / "models" / f"s{seed}.json",
            dict(
                seed=int(seed),
                baseline_sha256=digest,
                fit_scenes=demos,
                f=baseline["f"],
                g=logistic_fit(x, y, w).tolist(),
                observations=len(y),
            ),
        )
    geometry_model.cache_clear()


def freeze(path, contents):
    if path.exists() and read(path) != contents:
        raise ValueError(f"Frozen protocol differs at {path}")
    save(path, contents)


def prepare():
    design = read(marked.OUT / "design.json")
    training = design["train"]
    used = set(sum(training.values(), []))
    if used != set(read(marked.mark.OUT / "design.json")["parents"]):
        raise ValueError("Training and prior marked pilot union differ")
    pretrain = originals(DATA / TASK)
    target = read(marked.OUT / "cohort.json")
    hashes = [r["initial_sha256"] for r in pretrain + target]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Repeated original state")
    holdout = [r for r in pretrain if r["episode"] not in used]
    order = np.random.default_rng(20261124).permutation(len(holdout))
    for i, idx in enumerate(order):
        holdout[idx]["seed"] = 1 + i % 10
    freeze(
        OUT / "design.json",
        dict(
            train=training,
            old_models=design["model_sha256"],
            horizon=HORIZON,
            additional_train_parents=BUDGET,
            speeds=list(SPEEDS),
            radius_m=RADIUS_M,
            new_inputs="World XY (goal minus live object, live object minus interpolated human reference). "
            "Each component divided by target radius, plus its interaction with (rate-100)/25.",
            forecast="Hold latest observed tracking residual over the reference path during planning. "
            "Refresh before each actual command, including queued command rechecks.",
            unchanged="f, four fixed-speed training labels, scene weights, ridge penalty, same-state "
            "success relative to 1x, m=8 planner. Only CARRY can accelerate.",
            cohorts="All previously scored official target originals; separately, all pretrain originals "
            "outside the union of the ten training splits and prior marked pilot. "
            "Balanced seeded assignment without selection on any outcome.",
            primary="Paired marked success and total simulated seconds per marked success vs old g and fixed 1x.",
        ),
    )
    freeze(OUT / "cohort.json", dict(target=target, mark_holdout=holdout))
    return training, target, holdout


def case_file(split, case):
    return OUT / "episodes" / split / f"episode_{case['episode']:06d}.json"


@lru_cache(maxsize=10)
def model_digest(seed):
    return hashlib.sha256((OUT / "models" / f"s{seed}.json").read_bytes()).hexdigest()


def evaluate(job):
    split, case = job
    seed = case["seed"]
    dest = case_file(split, case)
    digest = model_digest(seed)
    if dest.exists():
        record = read(dest)
        if (
            record["case"] != case
            or record["model_sha256"] != digest
            or set(record["arms"]) != set(ARMS)
        ):
            raise ValueError(f"Mismatched checkpoint {dest}")
        return
    if split == "target":
        scene = target_adapter()
        archive = read(marked.case_file(case))
        if archive["case"] != case or archive["model_sha256"] != marked.marked_model(seed)[1]:
            raise ValueError("Mismatched target controls")
        control = archive["arms"]["fixed_100"]
        old = archive["arms"]["fasal"]
    elif split == "mark_holdout":
        scene = adapter()
        if case["episode"] in geometry_model(seed)["fit_scenes"]:
            raise ValueError("Holdout scene occurs in training")
        control = marked.run_arm(scene, case, "fixed_100")
        old = marked.run_arm(scene, case, "fasal") if control["entry"] is not None else control
    else:
        raise ValueError(f"Unknown evaluation split {split}")
    if control["entry"] is None:
        if control != old or any(control["counts"]):
            raise ValueError("Divergent trajectories before carry")
        candidate = control
    else:
        policy = GeometryPolicy(case, scene.folder)
        candidate = marked.run_policy(scene, case, policy, SPEEDS)
    arms = dict(fixed_100=control, old_g=old, geometry_g=candidate)
    for arm, row in arms.items():
        if row["entry"] != control["entry"] or row["goal_xy"] != control["goal_xy"]:
            raise ValueError(f"Different entry or placement target in {split}/{case}/{arm}")
    if split == "target" and candidate["entry"] is not None:
        for name, rate in marked.FIXED.items():
            counts = candidate["counts"]
            if counts[SPEEDS.index(rate)] == sum(counts) and candidate != archive["arms"][name]:
                raise ValueError(f"Fixed-speed reproduction failed on {case} at {rate}")
    save(dest, dict(case=case, model_sha256=digest, arms=arms))


def run(workers):
    training, target, holdout = prepare()
    demos = sorted(set(sum(training.values(), [])))
    stage(workers, collect, product(demos, range(len(SPEEDS))))
    fit_models(training)
    jobs = [("mark_holdout", c) for c in holdout] + [("target", c) for c in target]
    stage(workers, evaluate, jobs)
    from .drawer_mark_geometry_report import summarize

    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    run(parser.parse_args().workers)
