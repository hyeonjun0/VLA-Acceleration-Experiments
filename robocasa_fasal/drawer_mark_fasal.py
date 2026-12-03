"""Frozen carry FA-SAL and four paired fixed speeds on the independent marked-placement cohort."""

import argparse
import hashlib
from functools import lru_cache

import numpy as np

from . import drawer_carry_placement as mark
from .drawer_carry_experiment import BUDGET, HORIZON, OUT as ARCHIVE, CarryRecorder, stage
from .drawer_carry_policy import CarryPolicy, fit_models, model, read_training_branch
from .drawer_carry_target import FIXED, cohort, target_adapter
from .drawer_pilot import PERIOD, SPEEDS, save
from .drawer_report import read


OUT = ARCHIVE.parent / "carry_mark_fasal"
ARMS = (*FIXED, "fasal")


def marked_branch(demo, index):
    branch = read_training_branch(demo, index)
    marked = read(mark.path_for(demo, index))
    if (
        marked["demo"],
        marked["speed"],
        marked["entry"],
        marked["seconds"],
        marked["official_success"],
    ) != (demo, SPEEDS[index], branch["entry"], branch["seconds"], branch["success"]):
        raise ValueError(f"Unpaired training label for {demo}/{index}")
    if marked["mark_success"] != (
        marked["official_success"] and marked["distance_m"] <= mark.RADIUS_M
    ):
        raise ValueError(f"Invalid marked placement label for {demo}/{index}")
    return {**branch, "success": marked["mark_success"]}


@lru_cache(maxsize=10)
def marked_model(seed):
    path = OUT / "models" / f"s{seed}.json"
    return read(path), hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    training = read(ARCHIVE / "design.json")["train"]
    cases = cohort()
    if mark.RADIUS_M != read(mark.OUT / "design.json")["radius_m"]:
        raise ValueError("Pilot and evaluation target sizes differ")
    manifest = OUT / "design.json"
    if not manifest.exists() or not all((OUT / "models" / f"s{s}.json").exists() for s in training):
        fit_models(training, read_branch=marked_branch, output=OUT)
    marked_model.cache_clear()
    digests = {}
    for seed, demos in training.items():
        marked, digest = marked_model(int(seed))
        native = model(int(seed))
        if (
            len(set(demos)) != 8 + BUDGET
            or marked["fit_scenes"] != demos
            or any(marked[k] != native[k] for k in ("f", "reached_scenes", "carry_observations"))
        ):
            raise ValueError(f"Mismatched transition model or training budget for seed {seed}")
        digests[seed] = digest
    design = dict(
        radius_m=mark.RADIUS_M,
        horizon=HORIZON,
        extra_train_parents=BUDGET,
        train=training,
        speeds=list(SPEEDS),
        model_sha256=digests,
        arms=list(ARMS),
        task="Same first placement and 10 cm diameter as the training pilot; native grip and path.",
        head="Ridge-logistic final marked success on whole fixed-speed carry branches. "
        "One total weight per reached parent, divided across rates and commands.",
        control="Only carry speed varies. All arms use 1x approach, extraction and placement like the marked pilot. "
        "Original mixed-speed planner, state inputs and per-state acceptance relative to 1x.",
        evaluation="All official target originals, previous balanced assignment of one training seed per scene. "
        "No model or threshold selection on target placement outcomes.",
        primary="Paired marked success and total simulated seconds per marked success versus fixed 1x. "
        "Also report other fixed speeds and the carry-reaching subset.",
    )
    for path, contents in ((manifest, design), (OUT / "cohort.json", cases)):
        if path.exists() and read(path) != contents:
            raise ValueError(f"Frozen experiment contents differ at {path}")
        save(path, contents)
    return cases


class RepeatedScene:
    """Reinitialize the same native controller and MuJoCo scene for paired rollouts."""

    def __init__(self, base, demo):
        self.base, self.demo = base, demo
        self.folder = base.folder
        self.path = None

    def reset(self, demo):
        if demo != self.demo:
            raise ValueError("Paired reset requested a different scene")
        if self.path is None:
            self.path = self.base.reset(demo)
            self.env = self.base.env
            self.initial = self.env.sim.get_state().flatten()
        else:
            env = self.env
            original = env.deterministic_reset
            env.deterministic_reset = True
            try:
                env.reset()
            finally:
                env.deterministic_reset = original
            env.sim.reset()
            env.sim.set_state_from_flattened(self.initial)
            env.sim.forward()
            env.update_state()
            if not np.array_equal(env.sim.get_state().flatten(), self.initial):
                raise ValueError("Paired scene reset failed to restore the initial state")
        return self.path


def marked_policy(case, *, horizon=HORIZON, command_ms=PERIOD):
    policy = CarryPolicy(
        case["seed"], ("target", case["episode"]), horizon=horizon, command_ms=command_ms
    )
    fit, _ = marked_model(case["seed"])
    if not np.array_equal(policy.f, fit["f"]):
        raise ValueError("Frozen carry transition model differs")
    policy.g = np.asarray(fit["g"])
    return policy


def run_arm(scene, case, arm):
    if arm in FIXED:
        policy = CarryRecorder(FIXED[arm])
        allowed = (FIXED[arm],)
    else:
        if arm != "fasal":
            raise ValueError(f"Unknown arm {arm}")
        policy = marked_policy(case)
        allowed = SPEEDS
    return run_policy(scene, case, policy, allowed)


def run_policy(scene, case, policy, allowed, *, speeds=SPEEDS, initial_transform=None):
    result = mark.replay_to_mark(
        scene, case["episode"], policy, initial_transform=initial_transform
    )
    trace = np.asarray(policy.rows, dtype="<f8")
    rates = [row[8] for row in policy.rows]
    counts = [rates.count(s) for s in speeds]
    if sum(counts) != len(rates) or not set(rates).issubset(allowed):
        raise ValueError("Invalid applied rates")
    return dict(
        **result,
        entry=policy.entry,
        counts=counts,
        carry_ticks=sum(r[9] for r in policy.rows),
        trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
    )


def case_file(case):
    return OUT / "episodes" / f"target_{case['episode']:06d}.json"


def evaluate(case):
    _, digest = marked_model(case["seed"])
    dest = case_file(case)
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["model_sha256"] != digest or tuple(row["arms"]) != ARMS:
            raise ValueError(f"Invalid saved target scene {dest}")
        return
    base = target_adapter()
    scene = RepeatedScene(base, case["episode"])
    control = run_arm(scene, case, "fixed_100")
    arms = {"fixed_100": control}
    method = "common_before_carry"
    if control["entry"] is None:
        if any(control["counts"]) or control["carry_ticks"]:
            raise ValueError("Unexpected carry commands without carry entry")
        arms.update({arm: control for arm in ARMS[1:]})
    else:
        # Audit the entire native 1x trace and placement, not just the starting coordinates.
        method = "matched_scene_reset"
        if run_arm(scene, case, "fixed_100") != control:
            scene, method = base, "full_native_reset"
        for arm in ARMS[1:]:
            result = run_arm(scene, case, arm)
            if result["entry"] != control["entry"] or result["goal_xy"] != control["goal_xy"]:
                raise ValueError(f"Unmatched carry entry or target in {case}/{arm}")
            arms[arm] = result
    save(dest, dict(case=case, model_sha256=digest, reset_method=method, arms=arms))


def run(workers):
    cases = prepare()
    stage(workers, evaluate, cases)
    from .drawer_mark_report import summarize

    summarize(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    run(parser.parse_args().workers)
