"""Evaluate frozen carry controllers on every original in the independent human target split."""

import argparse
import hashlib
from functools import lru_cache

import numpy as np

from .casa_episode import CasaEpisode, DATA
from .drawer_carry_experiment import BUDGET, CarryRecorder, entry_fingerprint, stage
from .drawer_carry_intervention import OUT, SITE_SEED
from .drawer_carry_policy import CarryPolicy
from .drawer_offset_success_m8 import SuccessPolicy
from .drawer_pilot import SPEEDS, TASK, replay, save
from .drawer_report import read


TARGET = DATA.parent / "drawer_target" / "lerobot"
FIXED = {f"fixed_{round(100 * s)}": s for s in SPEEDS}
ARMS = (*FIXED, "old_g", "single_command_g")


def originals(folder):
    info = read(folder / "meta/info.json")
    ids = {int(d.name.split("_")[-1]): d for d in (folder / "extras").glob("episode_*")}
    if len(ids) != info["total_episodes"]:
        raise ValueError(f"Incomplete official split at {folder}")
    rows = []
    for i, d in sorted(ids.items()):
        with np.load(d / "states.npz") as data:
            digest = hashlib.sha256(data["states"][0].tobytes()).hexdigest()
        meta = read(d / "ep_meta.json")
        rows.append(
            dict(episode=i, initial_sha256=digest, layout=meta["layout_id"], style=meta["style_id"])
        )
    return rows


def cohort():
    train_source = originals(DATA / TASK)
    cases = originals(TARGET)
    old_hashes = {c["initial_sha256"] for c in train_source}
    new_hashes = {c["initial_sha256"] for c in cases}
    if old_hashes & new_hashes or len(new_hashes) != len(cases):
        raise ValueError("Duplicate initial state in the target split or overlap with pretrain")
    order = np.random.default_rng(SITE_SEED).permutation(len(cases))
    for i, idx in enumerate(order):
        cases[idx]["seed"] = 1 + i % 10
    path = OUT / "target_cohort.json"
    if path.exists() and read(path) != cases:
        raise ValueError("Target cohort differs from the frozen manifest")
    save(path, cases)
    return cases


@lru_cache(maxsize=1)
def target_adapter():
    return CasaEpisode(TASK, 1, folder=TARGET)


class TargetApproach(SuccessPolicy):
    def __init__(self, case):
        # Target and pretrain have distinct episode namespaces and overlapping numeric IDs.
        super().__init__(dict(demo=("target", case["episode"]), seed=case["seed"]), BUDGET)
        self.tracker.reference_folder = TARGET
        self.trace = []

    def audit_entry(self, obs, state):
        # Only the archived-placement audit changes. Selection, planning and rechecks are inherited.
        self.initial = entry_fingerprint(self.env, self.monitor, obs)
        if self.initial["tick"] != 0 or obs["pos"] != 0:
            raise ValueError("Missing initial approach observation")
        self.tracker.width = 0.0
        self.checked = True

    def select(self, obs):
        rate = super().select(obs)
        self.trace.append((obs["tick"], obs["pos"], rate))
        return rate


def policy_for(case, arm):
    if arm in FIXED:
        return CarryRecorder(FIXED[arm])
    policy = CarryPolicy(case["seed"], ("target", case["episode"]))
    if arm == "single_command_g":
        fit = read(OUT / "models" / f"s{case['seed']}.json")
        if fit["seed"] != case["seed"] or not np.array_equal(fit["f"], policy.f):
            raise ValueError("Frozen transition model mismatch")
        policy.g = np.asarray(fit["g"])
    elif arm != "old_g":
        raise ValueError(f"Unknown arm {arm}")
    return policy


def path_for(case, arm):
    return OUT / "episodes" / arm / f"target_{case['episode']:06d}.json"


def evaluate(job):
    case, arm = job
    dest = path_for(case, arm)
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["arm"] != arm:
            raise ValueError(f"Mismatched saved row at {dest}")
        return
    control = None
    if arm != "fixed_100":
        control = read(path_for(case, "fixed_100"))
        if control["case"] != case:
            raise ValueError("Wrong nominal control")
        if control["entry"] is None:
            if sum(control["counts"]) or control["carry_ticks"]:
                raise ValueError("Expected a common no-carry trajectory")
            save(dest, {**control, "arm": arm, "source": "common_pre_carry"})
            return
    approach = TargetApproach(case)
    policy = policy_for(case, arm)
    result = replay(target_adapter(), case["episode"], approach, carry_controller=policy)
    if not approach.checked:
        raise ValueError("Initial approach was not audited")
    rates = [r[8] for r in policy.rows]
    counts = [rates.count(s) for s in SPEEDS]
    row = dict(
        case=case,
        arm=arm,
        initial=approach.initial,
        entry=policy.entry,
        source="physics",
        approach_trace=hashlib.sha256(
            np.asarray(approach.trace, dtype="<f8").tobytes()
        ).hexdigest(),
        counts=counts,
        carry_ticks=sum(r[9] for r in policy.rows),
        commands=[[r[4], r[3], r[8], r[9]] for r in policy.rows],
        success=result["success"],
        seconds=result["seconds"],
    )
    if sum(counts) != len(rates) or (arm in FIXED and set(rates) - {FIXED[arm]}):
        raise ValueError("Invalid carry speeds")
    if control and any(row[k] != control[k] for k in ("initial", "entry", "approach_trace")):
        raise ValueError(f"Unmatched rollout prefix at {dest}")
    save(dest, row)


def run(workers):
    cases = cohort()
    stage(workers, evaluate, [(c, "fixed_100") for c in cases])
    # Batch the same target scene together to preserve cache locality.
    stage(workers, evaluate, [(c, a) for c in cases for a in ARMS if a != "fixed_100"])
    from .drawer_carry_intervention_report import summarize

    summarize(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    run(parser.parse_args().workers)
