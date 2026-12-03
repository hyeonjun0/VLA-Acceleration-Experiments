"""Matched carry-speed baselines on the cabinet GP pilot's frozen evaluation scenes."""

import argparse
from time import monotonic

from . import cabinet_mark_grasp_pilot as pilot
from . import drawer_mark_carry_comparison as carry
from .drawer_carry_baselines import CLUSTER_RADIUS_M, COUNTER_DISTANCE_M, MIN_NEIGHBORS
from .drawer_mark_grasp_timing import stage
from .drawer_pilot import save
from .drawer_report import read, write_table

OUT = pilot.OUT / "carry_baselines"
GRASP_OUT = pilot.OUT / "grasp_baselines"
RATES = (100, 105, 110, 125)
GRIDS = {"fixed_100": (100,)}
for cap in RATES[1:]:
    GRIDS[f"fixed_{cap}"] = (cap,)
    for method in ("sail", "robopace"):
        GRIDS[f"{method}_{cap}"] = (100, cap)


def evaluate(case):
    ep = case["episode"]
    dest = OUT / "episodes" / f"{ep:06d}.json"
    if dest.exists():
        saved = read(dest)
        if saved["case"] != case or set(saved["arms"]) != set(GRIDS):
            raise ValueError(f"Incompatible cabinet checkpoint {ep}")
        return
    original = read(pilot.OUT / "evaluation" / dest.name)
    if case != original["case"]:
        raise ValueError(f"Cabinet pilot scene mismatch {ep}")
    arms = carry.simulate(pilot.adapter(), case, tuple(GRIDS), grids=GRIDS, tick_rates=RATES)
    control = arms["fixed_100"]
    prior = original["arms"]["fixed"]
    if (control["mark_success"], control["official_success"], control["seconds"]) != (
        prior["success"],
        prior["official"],
        prior["seconds"],
    ):
        raise ValueError(f"Prior 1x outcome or time failed to reproduce in {ep}")
    for name, row in arms.items():
        if row["entry"] != control["entry"] or row["goal_xy"] != control["goal_xy"]:
            raise ValueError(f"Unmatched carry entry or placement goal: {ep}/{name}")
        if not any(row["carry_ticks_by_rate"][1:]) and row != control:
            raise ValueError(f"Changed nominal replay: {ep}/{name}")
    save(dest, dict(case=case, arms=arms))


def grasp_record(case, score, previous, policy, model):
    measured = policy.result(score)
    steps = policy.fast_steps
    if set(steps) - {pilot.study.EXTRACT}:
        raise ValueError("Acceleration outside grasp/extraction")
    ticks = [0] * len(RATES)
    if steps:
        first, last, rate = steps[pilot.study.EXTRACT]
        if rate != 1.25:
            raise ValueError("Unexpected speed in one-command control")
        ticks[-1] = last - first + 1
    elif (score["mark_success"], score["official_success"], score["seconds"]) != (
        previous["success"],
        previous["official"],
        previous["seconds"],
    ):
        raise ValueError("Unmodified command stream differs from the original 1x")
    if sum(sum(c[1:]) for c in measured["counts"]) != len(steps):
        raise ValueError("Grasp/extraction command budget exceeded")
    return dict(**score, carry_ticks_by_rate=ticks)


def evaluate_grasp(case):
    ep = case["episode"]
    dest = GRASP_OUT / "episodes" / f"{ep:06d}.json"
    if dest.exists():
        saved = read(dest)
        if saved["case"] != case or set(saved["arms"]) != set(grasp_names()):
            raise ValueError("Invalid one-command checkpoint")
        return
    prior = read(pilot.OUT / "evaluation" / dest.name)
    if case != prior["case"]:
        raise ValueError("Original case mismatch")
    base = pilot.adapter()
    policies = {}
    for name in grasp_names():
        p = pilot.study.IsolatedPolicy(case, "fixed")
        p.once_per_phase = True
        if name != "fixed_100":
            p.policies[pilot.study.EXTRACT] = carry.make_policy(
                name, case, base.folder, grids=GRIDS
            )
        policies[name] = p
    arms = pilot.study.replay_gp_policies(
        base, case, prior["arms"]["fixed"], policies, record=grasp_record
    )
    if any(r["goal_xy"] != arms["fixed_100"]["goal_xy"] for r in arms.values()):
        raise ValueError("Mismatched placement target")
    save(dest, dict(case=case, arms=arms))


def grasp_names():
    return ("fixed_100", "fixed_125", "sail_125", "robopace_125")


def run(workers, phase):
    import robocasa

    start = monotonic()
    cases = read(pilot.OUT / "design.json")["evaluation"]
    grasp = phase == "grasp"
    out = GRASP_OUT if grasp else OUT
    names = grasp_names() if grasp else tuple(GRIDS)
    pilot.trial.freeze(
        out / "design.json",
        dict(
            task=pilot.TASK,
            cases=cases,
            grids={k: list(GRIDS[k]) for k in names},
            tick_rates=list(RATES),
            sail_radius_m=CLUSTER_RADIUS_M,
            sail_min_neighbors=MIN_NEIGHBORS,
            robopace_distance_m=COUNTER_DISTANCE_M,
            command_ms=60,
            native_tick_ms=50,
            method=(
                "Replicate fixed 1x and permit only one accelerated grasp/extraction command at up to 1.25x. "
                "Use the same phase and command budget as the GP; native placement and 5 cm XY radius."
                if grasp
                else "Replicate fixed 1x and apply each preset speed cap only in carry. All other phases 1x. "
                "Native cabinet placement plus 5 cm XY target. Time includes every episode."
            ),
        ),
    )
    stage(workers, evaluate_grasp if grasp else evaluate, cases)
    paired = []
    for c in cases:
        ep = c["episode"]
        arms = read(out / "episodes" / f"{ep:06d}.json")["arms"]
        for name, r in arms.items():
            paired.append(
                dict(
                    episode=ep,
                    arm=name,
                    success=int(r["mark_success"]),
                    seconds=r["seconds"],
                    official=int(r["official_success"]),
                    fast_ticks=sum(r["carry_ticks_by_rate"][1:]),
                    fixed_success=int(arms["fixed_100"]["mark_success"]),
                    fixed_seconds=arms["fixed_100"]["seconds"],
                )
            )
    write_table(out / "paired.csv", paired)
    rows = []
    for name in names:
        group = [r for r in paired if r["arm"] == name]
        ticks = sum(round(20 * r["seconds"]) for r in group)
        saved = sum(round(20 * r["fixed_seconds"]) for r in group) - ticks
        rows.append(
            dict(
                arm=name,
                n=len(group),
                success=sum(r["success"] for r in group),
                mean_seconds=ticks / (20 * len(group)),
                mean_ms_saved=50 * saved / len(group),
                official=sum(r["official"] for r in group),
                gained=sum(r["success"] and not r["fixed_success"] for r in group),
                lost=sum(r["fixed_success"] and not r["success"] for r in group),
                accelerated=sum(r["fast_ticks"] > 0 for r in group),
            )
        )
    write_table(out / "summary.csv", rows)
    save(
        out / "completed.json",
        dict(scenes=len(cases), conditions=len(names), wall_seconds=monotonic() - start),
    )
    print(rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--phase", choices=("carry", "grasp"), default="carry")
    args = parser.parse_args()
    run(args.workers, args.phase)
