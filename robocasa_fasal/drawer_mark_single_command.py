"""Matched one-command training for 10 cm placement and expanded carry rate evaluation."""

import argparse
import hashlib
import os
import traceback
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product

import numpy as np

from . import drawer_mark_fasal as marked
from . import drawer_mark_geometry as geometry
from . import drawer_mark_rates as previous
from .drawer_ablation import adapter
from .drawer_carry_experiment import CarryRecorder, entry_fingerprint, stage
from .drawer_carry_intervention import SingleCommand
from .drawer_carry_policy import CarryPolicy, features
from .drawer_carry_target import target_adapter
from .drawer_event_report import logistic_fit
from .drawer_mark_dense_planner import exact_plan
from .drawer_pilot import SPEEDS, save
from .drawer_report import read


OUT = marked.OUT.parent / "carry_mark_single_command"
RATES = (100, 102, 105, 108, 110, 112, 115, 118, 120, 122, 125)
DENSE = tuple(r / 100 for r in RATES)
QUANTILES = (0.15, 0.50, 0.85)
HORIZON = 8
ARMS = ("fixed_100", "whole_four", "whole_dense", "single_four", "single_dense")


def sites(demo):
    rows = marked.read_training_branch(demo, 0)["rows"]
    # Give every rate room to use the full scheduled command before a reference-mode boundary.
    eligible = [i for i, r in enumerate(rows) if r[5] - r[3] >= DENSE[-1] * r[9]]
    return sorted({eligible[round(q * (len(eligible) - 1))] for q in QUANTILES}) if eligible else []


def prepare():
    prior = read(previous.OUT / "design.json")
    training = prior["train"]
    frozen_hashes = read(previous.OUT / "shared_models.json")
    if prior["horizon"] != HORIZON or any(
        previous.shared_model(int(s))[1] != h for s, h in frozen_hashes.items()
    ):
        raise ValueError("Previously trained rate-sweep models do not match the archived design")
    pools = read(geometry.OUT / "cohort.json")
    trained = set(sum(training.values(), []))
    if any(c["episode"] in trained for c in pools["mark_holdout"]):
        raise ValueError("Evaluation holdout overlaps training")
    forks = {str(demo): sites(demo) for demo in sorted(trained)}
    geometry.freeze(
        OUT / "design.json",
        dict(
            training=training,
            sites=forks,
            quantiles=list(QUANTILES),
            control_ms=50,
            command_ms=60,
            radius_m=marked.mark.RADIUS_M,
            horizon=HORIZON,
            sparse=list(SPEEDS),
            dense=list(DENSE),
            previous_hashes=frozen_hashes,
            arms=list(ARMS),
            label="Compare one carry command at up to three prespecified sites per nominal training replay. "
            "The prefix and all subsequent commands are nominal 1x. Label with official placement and 5 cm target success.",
            learning="Refit the same ridge-logistic head on single-command trial outcomes. Give each training original "
            "equal total weight, split equally across sites then speeds. Freeze the same prior six-rate slip f in all arms.",
            evaluation="Factorial comparison of whole-rollout vs one-command head with four vs eleven available rates. "
            "Use the same exact m=8 timing objective and predicted success at least nominal. Compare to fixed 1x. "
            "Evaluate the 501 target originals and the separate 60 pretrain holdout parents. Both cohorts have "
            "been used for previous comparisons and this experiment is exploratory.",
            limits="Labels estimate an isolated acceleration followed by 1x. Repeated accelerations on a planned or "
            "closed-loop trajectory can have cumulative effects. Training sites come from nominal 1x prefixes.",
        ),
    )
    geometry.freeze(OUT / "cohort.json", pools)
    return training, forks, pools


def training_path(demo, site, rate):
    return OUT / "training" / f"d{demo}" / f"c{site}" / f"a{rate}.json"


def enable_fast_scene_loading():
    import yaml

    if getattr(yaml, "CSafeLoader", None) is not None:
        # RoboCasa parses large kitchen layout files on each reset.
        yaml.safe_load = lambda stream: yaml.load(stream, Loader=yaml.CSafeLoader)


def collect(job):
    demo, site, rate = job
    dest = training_path(demo, site, rate)
    if dest.exists():
        row = read(dest)
        if (row["demo"], row["site"], row["rate"]) != job:
            raise ValueError(f"Wrong checkpoint {dest}")
        return
    nominal = marked.read_training_branch(demo, 0)
    goal = read(marked.mark.path_for(demo, 0))
    policy = SingleCommand(rate / 100, site)
    score = marked.mark.replay_to_mark(adapter(), demo, policy)
    save_branch(demo, site, rate, policy, score, nominal, goal, policy.fork, policy.next_tick)


def save_branch(demo, site, rate, policy, score, nominal, goal, fork, after):
    job = demo, site, rate
    if (
        fork is None
        or policy.entry != nominal["entry"]
        or score["goal_xy"] != goal["goal_xy"]
        or policy.rows[:site] != nominal["rows"][:site]
        or policy.rows[site][:8] != nominal["rows"][site][:8]
    ):
        raise ValueError(f"Intervention starts at the wrong state for {job}")
    if any(r[8] != (rate / 100 if i == site else 1.0) for i, r in enumerate(policy.rows)):
        raise ValueError(f"Unexpected speed before or after intervention {job}")
    if rate == 100 and (policy.rows != nominal["rows"] or any(score[k] != goal[k] for k in score)):
        raise ValueError(f"Archived nominal trajectory did not reproduce in {job}")
    save(
        training_path(*job),
        dict(
            demo=demo,
            site=site,
            rate=rate,
            entry=policy.entry,
            fork=fork,
            state=policy.rows[site][:8],
            after=after,
            **score,
        ),
    )


class ForkCommands(CarryRecorder):
    """Use a process copy of the live, headless simulation at the intervention site."""

    def __init__(self, demo, indices):
        super().__init__(1.0)
        self.demo = demo
        self.indices = indices
        self.forks = {}
        self.after = {}
        self.branch = None

    def select(self, obs):
        self.sample(obs)
        index = len(self.rows)
        if self.branch is not None or index not in self.indices:
            return 1.0
        self.forks[index] = entry_fingerprint(self.env, self.monitor, obs)
        for rate in RATES[1:]:
            if training_path(self.demo, index, rate).exists():
                continue
            pid = os.fork()
            if pid == 0:
                self.branch = (index, rate)
                return rate / 100
            _, status = os.waitpid(pid, 0)
            if status:
                raise RuntimeError(f"Branch process failed for {self.demo}/{index}/{rate}")
        return 1.0

    def observe(self, obs, speed, after_xyz, after_pos, after_tick):
        index = len(self.rows)
        if index in self.forks:
            self.after[index] = dict(tick=after_tick, frame=after_pos, xyz=after_xyz.tolist())
        super().observe(obs, speed, after_xyz, after_pos, after_tick)


def collect_parent(demo):
    indices = [i for i in sites(demo) if any(not training_path(demo, i, r).exists() for r in RATES)]
    if not indices:
        return
    enable_fast_scene_loading()
    nominal = marked.read_training_branch(demo, 0)
    goal = read(marked.mark.path_for(demo, 0))
    policy = ForkCommands(demo, indices)
    try:
        score = marked.mark.replay_to_mark(adapter(), demo, policy)
        if policy.branch is not None:
            site, rate = policy.branch
            save_branch(
                demo,
                site,
                rate,
                policy,
                score,
                nominal,
                goal,
                policy.forks[site],
                policy.after[site],
            )
            os._exit(0)
        for site in indices:
            save_branch(
                demo,
                site,
                100,
                policy,
                score,
                nominal,
                goal,
                policy.forks[site],
                policy.after[site],
            )
    except BaseException:
        if policy.branch is not None:
            traceback.print_exc()
            os._exit(1)
        raise


def fit_heads(training, forks):
    examples = {}
    for name, indices in forks.items():
        demo = int(name)
        examples[demo] = []
        for site in indices:
            branches = [read(training_path(demo, site, r)) for r in RATES]
            first = branches[0]
            if any(
                b["rate"] != rate
                or any(b[k] != first[k] for k in ("entry", "fork", "state", "goal_xy"))
                for b, rate in zip(branches, RATES, strict=True)
            ):
                raise ValueError(f"Mismatched single-command branches for {demo}/{site}")
            if len({b["after"]["frame"] for b in branches}) != len(RATES):
                raise ValueError(
                    f"Some rates produced the same intervention length for {demo}/{site}"
                )
            slip, vel, grasped, pos, _, end, length, _ = first["state"]
            for rate, b in zip(RATES, branches, strict=True):
                x = features(round(pos * 100), end * 100, length, slip, vel, grasped, rate)
                examples[demo].append((x, int(b["mark_success"]), 1 / (len(indices) * len(RATES))))
    for s, demos in training.items():
        x, y, w = zip(*(example for d in demos for example in examples[d]), strict=True)
        g = logistic_fit(np.asarray(x), np.asarray(y), np.asarray(w))
        geometry.freeze(
            OUT / "models" / f"s{s}.json",
            dict(
                seed=int(s),
                fit_scenes=demos,
                f=previous.shared_model(int(s))[0]["f"],
                g=g.tolist(),
                observations=len(y),
            ),
        )


def train(workers):
    training, forks, _ = prepare()
    stage(workers, collect_parent, [int(d) for d, indices in forks.items() if indices])
    fit_heads(training, forks)


@lru_cache(maxsize=10)
def single_model(seed):
    path = OUT / "models" / f"s{seed}.json"
    return read(path), hashlib.sha256(path.read_bytes()).hexdigest()


class DenseCarryPolicy(CarryPolicy):
    def choose_plan(self, state, boundary):
        return exact_plan(
            *state,
            boundary,
            self.length,
            self.grasped,
            self.command_ms,
            np.asarray(self.rates),
            self.f,
            self.g,
            self.horizon,
        ).tolist()


def policy_for(case, arm, *, speeds=None):
    if speeds is None:
        speeds = DENSE if arm.endswith("_dense") else SPEEDS
    policy = DenseCarryPolicy(
        case["seed"],
        ("evaluation", case["episode"]),
        horizon=HORIZON,
        rates=tuple(round(s * 100) for s in speeds),
    )
    whole = previous.shared_model(case["seed"])[0]
    model = single_model(case["seed"])[0] if arm.startswith("single_") else whole
    if model["f"] != whole["f"] or model["fit_scenes"] != whole["fit_scenes"]:
        raise ValueError("Transition model or training parents changed in the comparison")
    policy.f, policy.g = np.asarray(model["f"]), np.asarray(model["g"])
    return policy, speeds


def expanded(row, speeds):
    counts = dict(zip(speeds, row["counts"], strict=True))
    return {**row, "counts": [counts.get(s, 0) for s in DENSE]}


def case_file(split, case):
    return OUT / "episodes" / split / f"{case['episode']:06d}.json"


class ForkPolicies:
    """Replay the approach once and copy its live simulator at the first carry decision."""

    horizon = HORIZON

    def __init__(self, policies):
        self.policies = policies
        self.active = next(reversed(policies))
        self.forked = False
        self.is_child = False

    @property
    def rows(self):
        return self.policies[self.active].rows

    @property
    def entry(self):
        return self.policies[self.active].entry

    def reset(self, *args):
        for policy in self.policies.values():
            policy.reset(*args)

    def select(self, obs):
        if not self.forked:
            self.forked = True
            for arm in list(self.policies)[:-1]:
                pid = os.fork()
                if pid == 0:
                    self.is_child = True
                    self.active = arm
                    break
                _, status = os.waitpid(pid, 0)
                if status:
                    code = os.waitstatus_to_exitcode(status)
                    raise RuntimeError(f"Carry policy branch {arm} exited with code {code}")
        return self.policies[self.active].select(obs)

    def observe(self, *args):
        self.policies[self.active].observe(*args)


def paired_rollouts(base, case, names):
    policies = {arm: policy_for(case, arm)[0] for arm in names}
    policy = ForkPolicies(policies)
    with TemporaryDirectory(prefix="marked_carry_") as temp:
        try:
            result = marked.run_policy(base, case, policy, DENSE, speeds=DENSE)
            if policy.is_child:
                save(Path(temp) / f"{policy.active}.json", result)
                os._exit(0)
            return {arm: read(Path(temp) / f"{arm}.json") for arm in names[:-1]} | {
                names[-1]: result
            }
        except BaseException:
            if policy.is_child:
                traceback.print_exc()
                os._exit(1)
            raise


def evaluate(job):
    split, case = job
    dest = case_file(split, case)
    seed = case["seed"]
    hashes = {"whole": previous.shared_model(seed)[1], "single": single_model(seed)[1]}
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["model_sha256"] != hashes or set(row["arms"]) != set(ARMS):
            raise ValueError(f"Wrong checkpoint {dest}")
        return
    enable_fast_scene_loading()
    if split == "target":
        original = read(marked.case_file(case))
        rates = read(previous.record_path("human", case))
        if (
            original["case"] != case
            or rates["case"] != case
            or rates["shared_sha256"] != hashes["whole"]
        ):
            raise ValueError("Archived evaluation has a different scene or model assignment")
        nominal = expanded(rates["arms"]["fixed_100"], previous.SIX)
        archived = expanded(rates["arms"]["four"], previous.SIX)
        base = target_adapter()
    elif split == "mark_holdout":
        original = read(geometry.case_file(split, case))
        if original["case"] != case:
            raise ValueError("Archived nominal holdout has a different scene")
        nominal = expanded(original["arms"]["fixed_100"], SPEEDS)
        archived = None
        base = adapter()
    else:
        raise ValueError(f"Unknown cohort {split}")
    arms = {"fixed_100": nominal}
    reproduce_whole = archived is None or case["episode"] < 20
    names = ARMS[1:] if reproduce_whole else ARMS[2:]
    if nominal["entry"] is None:
        results = dict.fromkeys(ARMS[1:], nominal)
    else:
        results = paired_rollouts(base, case, names)
        if not reproduce_whole:
            results["whole_four"] = archived
        elif archived is not None and results["whole_four"] != archived:
            raise ValueError(f"Compiled search did not reproduce the sparse control in {case}")

    check = {}
    for arm, score in results.items():
        if arm.endswith("_four") and any(
            n for s, n in zip(DENSE, score["counts"], strict=True) if s not in SPEEDS
        ):
            raise ValueError(f"Sparse policy used a rate outside its action set in {case}/{arm}")
        if score["entry"] != nominal["entry"] or score["goal_xy"] != nominal["goal_xy"]:
            raise ValueError(f"Different carry entry or destination in {case}/{arm}")
        if not any(score["counts"][1:]) and score != nominal:
            raise ValueError(f"No-acceleration trace differs from 1x in {case}/{arm}")
        key = score["trace_sha256"]
        if key in check and check[key] != score:
            raise ValueError(f"Identical trace has different physical outcomes in {case}/{arm}")
        check[key] = score
        arms[arm] = score
    save(dest, dict(case=case, model_sha256=hashes, arms=arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    train(args.workers)
    if not args.training_only:
        from .drawer_mark_single_command_report import summarize

        pools = read(OUT / "cohort.json")
        # Compile once before forking replay workers instead of compiling separately in each branch.
        exact_plan(
            0, 0, 0.0, 0.0, 100, 1, True, 60, np.asarray(RATES), np.zeros(12), np.zeros(12), HORIZON
        )
        jobs = [(split, c) for split in ("mark_holdout", "target") for c in pools[split]]
        stage(args.workers, evaluate, jobs)
        summarize()
