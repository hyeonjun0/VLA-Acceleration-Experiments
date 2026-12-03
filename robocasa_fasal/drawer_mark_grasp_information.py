"""Equation 13 speed selection and tuning on the 501 official drawer originals."""

import argparse

import numpy as np

from . import drawer_mark_phase_attribution as study
from . import drawer_mark_grasp_scale_sweep as archive
from .drawer_mark_grasp_timing import stage, summarize
from .drawer_pilot import save
from .drawer_report import read, write_table

OUT = archive.OUT.parent / "information_target501"
MAIN = "ig_m2_a0.025"
REFERENCE = ("fastest_prior", "ig_prior_boundary", "fastest_m2_a0.025", MAIN)
GRID = [(m, a) for m in (1, 2, 3) for a in (0.0125, 0.025, 0.05, 0.10, 1.0)]
GRID_NAMES = [f"ig_m{m}_a{a}" for m, a in GRID]
SPLIT_SEED = 2026112413


def settings(name):
    if name in ("fastest_prior", "ig_prior_boundary"):
        rule = "fastest" if name == "fastest_prior" else "information_gain"
        return 2, 0.025, rule, False
    kind, horizon, scale = name.split("_")
    rule = {"ig": "information_gain", "fastest": "fastest"}[kind]
    return int(horizon[1:]), float(scale[1:]), rule, True


def prepare():
    cases = study.evaluation.evaluation_cases()["target"]
    if len(cases) != 501 or len({c["initial_sha256"] for c in cases}) != 501:
        raise ValueError("Expected all unique official originals")
    kitchens = sorted({(c["layout"], c["style"]) for c in cases})
    order = np.random.default_rng(SPLIT_SEED).permutation(len(kitchens))
    tuning = {kitchens[i] for i in order[: len(kitchens) // 2]}
    split = {"tuning": [], "validation": []}
    for case in cases:
        kitchen = (case["layout"], case["style"])
        split["tuning" if kitchen in tuning else "validation"].append(case)
    protocol = dict(
        source="Official target originals only",
        cases=split,
        seed=SPLIT_SEED,
        tuning_kitchens=sorted(map(list, tuning)),
        training=read(study.trial.OUT / "design.json")["training"],
        grid=GRID_NAMES,
        reference=list(REFERENCE),
        rule="FA-SAL Eq. 13 with exact posterior path MI for each GP (Eq. 139). Strict full depth for primary, equally scored feasible speeds tied toward 1x. Prior-boundary diagnostic keeps the original truncated feasible paths.",
        constants="Lx=Ly=1; Lf=1 from task transition setting; Lg approximated by the RKHS norm of the fitted g mean; Lell=Lg+effective g width. Drop common positive sqrt(m*Ceta).",
        execution="Frozen independent exact GPs. Up to one accelerated grasp command, all later candidate actions restricted to 1x. No legal candidate falls back to 1x.",
        selection="Largest paired success difference vs fixed 1x on tuning kitchens, then fewer losses, then lowest mean episode time (native tick totals), then original m2/.025 if tied, then declared grid order. Lock before validation.",
    )
    study.trial.freeze(OUT / "design.json", protocol)
    return split


def evaluate(job):
    case, requested = job
    ep = case["episode"]
    dest = OUT / "episodes" / f"{ep:06d}.json"
    batch = read(dest) if dest.exists() else dict(case=case, arms={})
    if batch["case"] != case:
        raise ValueError(f"Initial scene mismatch for {ep}")
    missing = [n for n in requested if n not in batch["arms"]]
    if missing:
        ref = read(study.trial.carry.case_file("target", case))
        if ref["case"] != case:
            raise ValueError(f"Invalid fixed control {ep}")
        fixed = ref["arms"]["fixed_100"]
        policies = {}
        for name in missing:
            m, scale, rule, full = settings(name)
            policies[name] = study.IsolatedPolicy(
                case, "grasp_first", horizon=m, g_std_scale=scale, selection=rule, full_horizon=full
            )
        study.trial.carry.enable_fast_scene_loading()
        results = study.replay_gp_policies(study.trial.target_adapter(), case, fixed, policies)
        if "fastest_prior" in results:
            control = read(archive.OUT / "target" / f"{ep:06d}.json")
            if control["case"] != case or results["fastest_prior"] != control["scales"]["0.025"]:
                raise ValueError(f"Different legacy policy replay at {ep}")
        batch["arms"].update(results)
        save(dest, batch)
    return batch["arms"]


def metrics(split, name, batches):
    rows = [b[name] for b in batches]
    m, scale, rule, full = settings(name)
    return dict(
        split=split,
        **summarize(name, rows),
        m=m,
        g_std_scale=scale,
        selection=rule,
        full_horizon=full,
        total_ticks=sum(round(r["gp_seconds"] * 20) for r in rows),
        competitive=sum(r["competitive_decisions"] for r in rows)
        if rule == "information_gain"
        else None,
        nonfastest=sum(r["nonfastest_decisions"] for r in rows)
        if rule == "information_gain"
        else None,
    )


def run(workers):
    import robocasa

    split = prepare()
    for seed in {c["seed"] for cases in split.values() for c in cases}:
        study.gp.grasp_models(seed)
    tuning_names = tuple(dict.fromkeys((*REFERENCE, *GRID_NAMES)))
    tuning = stage(workers, evaluate, [(c, tuning_names) for c in split["tuning"]])
    grid = [metrics("tuning", name, tuning) for name in GRID_NAMES]
    winner = max(
        grid,
        key=lambda r: (
            r["net"],
            -r["losses"],
            -r["total_ticks"],
            r["arm"] == MAIN,
            -GRID_NAMES.index(r["arm"]),
        ),
    )
    study.trial.freeze(OUT / "selection.json", winner)
    write_table(OUT / "tuning.csv", grid)
    print("Selected before validation:", winner, flush=True)
    matched = winner["arm"].replace("ig_", "fastest_", 1)
    locked = tuple(dict.fromkeys((*REFERENCE, winner["arm"], matched)))
    pending = []
    if matched not in tuning_names:
        pending.extend((c, (matched,)) for c in split["tuning"])
    pending.extend((c, locked) for c in split["validation"])
    stage(workers, evaluate, pending)

    by_split = {
        label: [read(OUT / "episodes" / f"{c['episode']:06d}.json")["arms"] for c in cases]
        for label, cases in split.items()
    }
    summary = []
    paired = []
    for name in locked:
        for label, batches in by_split.items():
            summary.append(metrics(label, name, batches))
            for case, batch in zip(split[label], batches, strict=True):
                row = batch[name]
                command = row["first_fast"] or {}
                paired.append(
                    dict(
                        arm=name,
                        split=label,
                        episode=case["episode"],
                        layout=case["layout"],
                        style=case["style"],
                        fixed_success=row["fixed_success"],
                        gp_success=row["gp_success"],
                        fixed_seconds=row["fixed_seconds"],
                        gp_seconds=row["gp_seconds"],
                        first_fast_tick=command.get("tick"),
                        rate=command.get("rate"),
                    )
                )
        summary.append(metrics("all", name, by_split["tuning"] + by_split["validation"]))
    write_table(OUT / "summary.csv", summary)
    write_table(OUT / "paired.csv", paired)
    print("All official originals:", [r for r in summary if r["split"] == "all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    run(parser.parse_args().workers)
