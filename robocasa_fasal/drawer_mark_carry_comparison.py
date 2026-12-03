"""Compare capped carry policies from identical simulator states on two frozen cohorts."""

import argparse
from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np

from . import drawer_mark_all_phases_eval as evaluation
from . import drawer_mark_low_rates as low
from . import drawer_mark_single_command as carry
from .drawer_carry_baselines import CounterProximity, SailReplay
from .drawer_carry_experiment import CarryRecorder, stage
from .drawer_mark_all_phases import SCORE_KEYS, freeze, replay_to_mark
from .drawer_mark_phase_attribution import SharedReplay
from .drawer_pilot import save
from .drawer_report import read

OUT = low.OUT.with_name("mark_carry_comparison")
GRIDS = {
    "fixed_100": (100,),
    "fixed_105": (105,),
    "fixed_110": (110,),
    "fasal_two_105": (100, 105),
    "fasal_six_105": tuple(range(100, 106)),
    "fasal_two_110": (100, 110),
    "fasal_three_110": (100, 105, 110),
    "sail_105": (100, 105),
    "robopace_105": (100, 105),
    "sail_110": (100, 110),
    "robopace_110": (100, 110),
}
TICK_RATES = (100, 101, 102, 103, 104, 105, 110)


def make_policy(name, case, folder, *, grids=GRIDS):
    grid = grids[name]
    if name.startswith("fixed"):
        return CarryRecorder(grid[0] / 100.0)
    if name.startswith("fasal"):
        return carry.policy_for(case, "single_dense", speeds=tuple(r / 100 for r in grid))[0]
    if name.startswith("sail"):
        policy = SailReplay(None)
        policy.reference_folder = folder
    else:
        policy = CounterProximity(None)
    policy.fast_speed = grid[-1] / 100.0
    return policy


def pack(result, ticks, entry, *, tick_rates=TICK_RATES):
    return {
        **{k: result[k] for k in SCORE_KEYS},
        "entry": entry,
        "carry_ticks_by_rate": [int(ticks.get(r, 0)) for r in tick_rates],
    }


def policy_score(result, policy, name, *, grids=GRIDS, tick_rates=TICK_RATES):
    ticks = Counter()
    for row in policy.rows:
        ticks[round(row[8] * 100)] += row[9]
    if not ticks.keys() <= set(grids[name]):
        raise ValueError(f"Unexpected speed in {name}")
    return pack(result, ticks, policy.entry, tick_rates=tick_rates)


def simulate(base, case, names, *, grids=GRIDS, tick_rates=TICK_RATES):
    policies = {n: make_policy(n, case, base.folder, grids=grids) for n in names}
    group = SharedReplay(case, policies=policies)
    with TemporaryDirectory(prefix="paired_carry_") as temporary:
        try:
            result = replay_to_mark(base, case["episode"], group)
            for name, policy in group.group.items():
                save(
                    Path(temporary) / f"{name}.json",
                    policy_score(result, policy, name, grids=grids, tick_rates=tick_rates),
                )
            if group.child:
                os._exit(0)
            return {name: read(Path(temporary) / f"{name}.json") for name in names}
        except BaseException:
            if group.child:
                traceback.print_exc()
                os._exit(1)
            raise


def fixed_archive(split, case):
    if split == "target":
        prior = read(carry.previous.record_path("human", case))
        names = ("fixed_100", "fixed_105", "fixed_110")
    else:
        prior = read(carry.case_file(split, case))
        names = ("fixed_100",)
    if prior["case"] != case:
        raise ValueError("Wrong archived case")
    result = {}
    for name in names:
        arm = prior["arms"][name]
        result[name] = pack(arm, {GRIDS[name][0]: arm["carry_ticks"]}, arm["entry"])
    return result


def archived_six(case, entry):
    path = low.OUT / "episodes" / f"{case['episode']:06d}.json"
    if not path.exists():
        return None
    saved = read(path)
    if saved["case"] != case or saved["model_hash"] != evaluation.load_seed(case["seed"])[1]:
        raise ValueError(f"Wrong six-rate checkpoint {path}")
    arm = saved["arms"]["carry"]
    ticks = dict(zip(low.RATES, arm["rate_ticks"], strict=True))
    ticks[100] -= sum(arm["phase_ticks"]) - arm["eligible_ticks"]
    if min(ticks.values()) < 0 or sum(ticks.values()) != arm["phase_ticks"][2]:
        raise ValueError("Invalid archived carry clock")
    return pack(arm, ticks, entry)


def dest(split, case):
    return OUT / "episodes" / split / f"{case['episode']:06d}.json"


def evaluate(job):
    split, case, audit = job
    path = dest(split, case)
    model, digest = carry.single_model(case["seed"])
    if split == "mark_holdout" and case["episode"] in model["fit_scenes"]:
        raise ValueError("Holdout overlaps training")
    if path.exists():
        saved = read(path)
        if (saved["case"], saved["model_hash"], set(saved["arms"])) != (case, digest, set(GRIDS)):
            raise ValueError(f"Invalid local checkpoint {path}")
        return
    carry.enable_fast_scene_loading()
    fixed = fixed_archive(split, case)
    nominal = fixed["fixed_100"]
    entry = nominal["entry"]
    six = archived_six(case, entry) if split == "target" else None
    archived = dict(fixed)
    if six is not None:
        archived["fasal_six_105"] = six
    if entry is None:
        if any(any(a["carry_ticks_by_rate"]) or a != nominal for a in archived.values()):
            raise ValueError("Inconsistent no-carry archive")
        arms = dict.fromkeys(GRIDS, nominal)
    else:
        base = carry.target_adapter() if split == "target" else carry.adapter()
        # Repeat the nominal control to audit every live reset, even when archived.
        names = [n for n in GRIDS if n not in archived or n == "fixed_100" or audit]
        fresh = simulate(base, case, names)
        if any(fresh[n] != archived[n] for n in archived.keys() & fresh.keys()):
            raise ValueError(f"Replay and archive differ on {split}/{case}")
        if audit:
            for n in names:
                single = make_policy(n, case, base.folder)
                score = replay_to_mark(base, case["episode"], single)
                if policy_score(score, single, n) != fresh[n]:
                    raise ValueError(f"Independent replay differs on {split}/{case}/{n}")
        arms = archived | fresh
        for n, arm in arms.items():
            ts = arm["carry_ticks_by_rate"]
            if (
                arm["entry"] != entry
                or arm["goal_xy"] != nominal["goal_xy"]
                or not sum(ts)
                or sum(ts) > round(arm["seconds"] * 20)
            ):
                raise ValueError(f"Unmatched physics or carry clock on {split}/{case}/{n}")
            active = [r for r, t in zip(TICK_RATES, ts, strict=True) if t]
            if (
                len(active) == 1
                and f"fixed_{active[0]}" in arms
                and arm != arms[f"fixed_{active[0]}"]
            ):
                raise ValueError(f"Constant-speed controls differ on {split}/{case}/{n}")
    save(
        path,
        dict(
            case=case,
            model_hash=digest,
            reused_six=six is not None,
            independent_audit=audit,
            arms=arms,
        ),
    )


def run(workers):
    import robocasa

    cohorts = evaluation.evaluation_cases()
    freeze(
        OUT / "design.json",
        dict(
            cohorts=cohorts,
            grids={n: list(g) for n, g in GRIDS.items()},
            carry_only=True,
            horizon=8,
            control_ms=50,
            command_ms=60,
            target_radius_m=0.05,
            heads="Frozen single-command mark-success models, seed and simulator state paired.",
            sail_radius_m=0.025,
            sail_min_neighbors=3,
            robopace_distance_m=0.02,
            target_gates=dict(min_success=455, min_common_mean_saved_s=0.10),
            subgroups="Both fixed 105/110 succeed; fixed 105 succeeds and 110 fails.",
            references=["fixed_100", "fixed_105"],
            unchanged_holdout=True,
        ),
    )
    carry.exact_plan(
        0, 0, 0.0, 0.0, 100, 1, True, 60, np.asarray((100, 105, 110)), np.zeros(12), np.zeros(12), 8
    )
    jobs = []
    for split in ("target", "mark_holdout"):
        cases = cohorts[split]
        first_reached = next(
            c["episode"] for c in cases if fixed_archive(split, c)["fixed_100"]["entry"] is not None
        )
        jobs.extend((split, c, c["episode"] == first_reached) for c in cases)
    stage(workers, evaluate, jobs)
    from .drawer_mark_carry_comparison_report import summarize

    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
