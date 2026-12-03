"""Minimize paired simulated time by tuning only the grasp FA-SAL confidence parameters."""

import argparse
from itertools import product
from math import log

from . import drawer_mark_grasp_confidence as confidence
from .drawer_mark_grasp_timing import stage
from .drawer_report import read, write_table

ref = confidence.reference
OUT = ref.OUT / "grasp_only_time_sweep"
ALPHAS = (0.00625, 0.0125, 0.015, 0.02, 0.0225, 0.025, 0.0275, 0.03, 0.035, 0.05, 0.075, 0.10, 0.20)
KAPPAS = (
    0.35,
    0.50,
    0.65,
    0.75,
    0.85,
    0.90,
    0.95,
    0.975,
    1.0,
    1.025,
    1.05,
    1.10,
    1.15,
    1.25,
    1.4,
    1.65,
)
BETAS = (0.25, 0.49, 0.81, 1.0, 1.21, 2.25, 4.0)
LOCAL = product(
    (a / 1000 for a in range(20, 31)),
    (k / 1000 for k in range(950, 1051, 5)),
    (0.9025, 1.0, 1.1025),
)
SETTINGS = tuple(dict.fromkeys((*confidence.SETTINGS, *product(ALPHAS, KAPPAS, BETAS), *LOCAL)))
BASE = SETTINGS.index((0.025, 1.0, 1.0))


def evaluate(job):
    return confidence.evaluate(job, settings=SETTINGS, output=OUT)


def archived_base(case):
    path = ref.OUT / "episodes" / f"{case['episode']:06d}.json"
    old = read(path)
    if old["case"] != case:
        raise ValueError(f"Archived scene mismatch at {path}")
    r = old["arms"][ref.MAIN]
    out = dict(
        command=confidence.native_command(r), success=r["gp_success"], seconds=r["gp_seconds"]
    )
    return dict(case=case, indices=[BASE], choices=[0], outcomes=[out])


def verify_previous_sweep(batch):
    old = read(confidence.OUT / "episodes" / f"{batch['case']['episode']:06d}.json")
    if old["case"] != batch["case"]:
        raise ValueError("Previous tuning scene mismatch")
    for i, choice in zip(old["indices"], old["choices"], strict=True):
        old_out = old["outcomes"][choice]
        new_out = batch["outcomes"][batch["choices"][i]]
        if (new_out["success"], new_out["seconds"], tuple(new_out["command"] or ())) != (
            old_out["success"],
            old_out["seconds"],
            tuple(old_out["command"] or ()),
        ):
            raise ValueError(
                f"Previous tuning trajectory mismatch at {batch['case']['episode']}, setting {i}"
            )


def metrics(label, batches, indices):
    # A tuning batch holds every setting. A validation batch holds only the locked settings.
    totals = {
        i: dict(success=0, total_ticks=0, gained=0, lost=0, faster=0, slower=0) for i in indices
    }
    positions = {}
    base_ticks = 0
    for batch in batches:
        order = tuple(batch["indices"])
        if order not in positions:
            index_of = {i: pos for pos, i in enumerate(order)}
            positions[order] = [(i, index_of[i]) for i in indices]
        ref_out = batch["outcomes"][batch["choices"][order.index(BASE)]]
        ticks = round(ref_out["seconds"] * 20)
        base_ticks += ticks
        for i, pos in positions[order]:
            out = batch["outcomes"][batch["choices"][pos]]
            t = round(out["seconds"] * 20)
            row = totals[i]
            row["success"] += out["success"]
            row["total_ticks"] += t
            row["gained"] += out["success"] and not ref_out["success"]
            row["lost"] += ref_out["success"] and not out["success"]
            row["faster"] += t < ticks
            row["slower"] += t > ticks
    rows = []
    for i, total in totals.items():
        alpha, kappa, beta = SETTINGS[i]
        rows.append(
            dict(
                split=label,
                index=i,
                alpha_g=alpha,
                kappa=kappa,
                f_beta_scale=beta,
                n=len(batches),
                success=total["success"],
                mean_seconds=total["total_ticks"] / (20 * len(batches)),
                saved_ticks=base_ticks - total["total_ticks"],
                gained=total["gained"],
                lost=total["lost"],
                faster=total["faster"],
                slower=total["slower"],
            )
        )
    return rows


def pick(rows, *, preserve_scenes):
    eligible = [
        r
        for r in rows
        if r["saved_ticks"] > 0
        and r["gained"] >= r["lost"]
        and (not preserve_scenes or r["lost"] == 0)
    ]

    def rank(row):
        distance = sum(
            abs(log(value / ref_value))
            for value, ref_value in zip(SETTINGS[row["index"]], SETTINGS[BASE], strict=True)
        )
        return -row["saved_ticks"], row["lost"], -row["success"], distance, row["index"]

    return min(eligible, key=rank)["index"] if eligible else BASE


def run(workers):
    import robocasa

    split = ref.prepare()
    indices = tuple(range(len(SETTINGS)))
    confidence.trial.freeze(
        OUT / "design.json",
        dict(
            cases=split,
            settings=list(map(list, SETTINGS)),
            base=BASE,
            policy="Original two exact GPs and original training data, strict m=2, Eq.13 speed selection, identical speed grid, at most one accelerated grasp/extraction command. Tune only alpha_g, kappa and the multiplier on beta_f.",
            timing="Mean native simulator seconds over all scenes, including unsuccessful placements. Each native tick is 50ms.",
            selection="Minimize total tuning ticks versus the original grasp GP under two criteria: zero paired losses (primary), or unchanged or higher aggregate success (secondary). Require strictly shorter time. Ties prefer fewer losses, more successes, then minimum summed absolute log ratios to baseline, then declared order. Freeze before evaluation on the reused 263 scenes. Reuse the archived validation reference if no setting advances.",
        ),
    )
    for seed in {case["seed"] for cs in split.values() for case in cs}:
        confidence.gp.grasp_models(seed)
    print("Tuning settings:", len(SETTINGS), flush=True)
    tuning = stage(workers, evaluate, [(c, indices) for c in split["tuning"]])
    for batch in tuning:
        verify_previous_sweep(batch)
    grid = metrics("tuning", tuning, indices)
    write_table(OUT / "tuning.csv", grid)
    choice = dict(
        same_scenes=pick(grid, preserve_scenes=True), same_rate=pick(grid, preserve_scenes=False)
    )
    confidence.trial.freeze(OUT / "selection.json", {k: grid[i] for k, i in choice.items()})
    locked = tuple(dict.fromkeys((BASE, *choice.values())))
    print("Locked settings:", {k: grid[i] for k, i in choice.items()}, flush=True)
    if len(locked) > 1:
        validation = stage(workers, evaluate, [(c, locked) for c in split["validation"]])
    else:
        validation = [archived_base(c) for c in split["validation"]]
    cohorts = [("tuning", tuning), ("validation", validation)]
    rows = [
        r
        for label, batches in cohorts + [("all", tuning + validation)]
        for r in metrics(label, batches, locked)
    ]
    write_table(OUT / "summary.csv", rows)
    paired = []
    for label, batches in cohorts:
        for b in batches:
            for i in locked:
                out = b["outcomes"][b["choices"][b["indices"].index(i)]]
                tick, rate = out["command"] or (None, 100)
                paired.append(
                    dict(
                        split=label,
                        episode=b["case"]["episode"],
                        index=i,
                        success=out["success"],
                        seconds=out["seconds"],
                        fast_tick=tick,
                        rate=rate / 100.0,
                    )
                )
    write_table(OUT / "paired.csv", paired)
    print("All official scenes:", [r for r in rows if r["split"] == "all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
