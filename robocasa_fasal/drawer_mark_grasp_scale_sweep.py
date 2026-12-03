"""Tune the grasp safety GP standard-deviation multiplier on disjoint development scenes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from . import drawer_mark_phase_attribution as study
from .drawer_carry_target import DATA, originals
from .drawer_pilot import TASK, save
from .drawer_report import read, write_table

HORIZON = 2
SCALES = (0.0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
OUT = study.OUT.with_name("mark_grasp_gp") / "g_std_scale_m2"


def development_cases(training):
    # Each original counts once and is evaluated by a model fitted without it.
    usage = Counter()
    original = {c["episode"]: c for c in originals(DATA / TASK)}
    cases = []
    for demo in sorted(set().union(*training.values())):
        eligible = [int(s) for s, ds in training.items() if demo not in ds]
        seed = min(eligible, key=lambda s: (usage[s], s))
        usage[seed] += 1
        cases.append(dict(original[demo], seed=seed))
    return cases


def evaluate(job):
    split, case = job
    demo = case["episode"]
    if split != "target" and demo in study.gp.grasp_models(case["seed"])[2]:
        raise ValueError(f"Demo {demo} belongs to the training set of seed {case['seed']}")
    dest = OUT / split / f"{demo:06d}.json"
    if dest.exists():
        result = read(dest)
        if result["case"] != case or set(result["scales"]) != {str(a) for a in SCALES}:
            raise ValueError(f"Mismatched saved result at {dest}")
        return result["scales"]
    study.trial.carry.enable_fast_scene_loading()
    base = study.trial.target_adapter() if split == "target" else study.trial.adapter()
    if split == "development":
        fixed = read(study.trial.nominal_path(demo))["score"]
    else:
        ref = read(study.trial.carry.case_file(split, case))
        if ref["case"] != case:
            raise ValueError(f"Mismatched reference for {split}/{demo}")
        fixed = ref["arms"]["fixed_100"]
    policies = {
        str(a): study.IsolatedPolicy(
            case, "grasp_first", horizon=HORIZON, g_std_scale=a, selection="fastest"
        )
        for a in SCALES
    }
    results = study.replay_gp_policies(base, case, fixed, policies)
    save(dest, dict(case=case, scales=results))
    return results


def summarize(split, scores):
    rows = []
    for scale in SCALES:
        scenes = [s[str(scale)] for s in scores]
        common = [r for r in scenes if r["gp_success"] and r["fixed_success"]]
        gains = sum(r["gp_success"] and not r["fixed_success"] for r in scenes)
        losses = sum(r["fixed_success"] and not r["gp_success"] for r in scenes)
        rows.append(
            dict(
                split=split,
                scale=scale,
                n=len(scenes),
                fixed=sum(r["fixed_success"] for r in scenes),
                success=sum(r["gp_success"] for r in scenes),
                gains=gains,
                losses=losses,
                net=gains - losses,
                accelerated=sum(r["first_fast"] is not None for r in scenes),
                checked=sum(r["checked_commands"] for r in scenes),
                first_pass=sum(r["fast_passed_first_step"] for r in scenes),
                gated_success=sum(r["gated_gp_success"] for r in scenes),
                common_success=len(common),
                mean_saved_s=mean(r["fixed_seconds"] - r["gp_seconds"] for r in common)
                if common
                else None,
            )
        )
    return rows


def run(workers):
    import robocasa  # register the simulated tasks before forking

    training = read(study.trial.OUT / "design.json")["training"]
    splits = {"development": development_cases(training), **study.evaluation.evaluation_cases()}
    hashes = [c["initial_sha256"] for cases in splits.values() for c in cases]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Overlapping or repeated initial state")
    study.trial.freeze(
        OUT / "design.json",
        dict(
            study.gp.SETTINGS,
            objective=study.gp.FASTEST_OBJECTIVE,
            horizon=HORIZON,
            scales=list(SCALES),
            cohorts=splits,
            training=training,
            gate_m=0.05,
            scale_definition="Multiply only the safety SD term and its contribution to the LCB Lipschitz constant.",
            selection="Development full-episode ungated success, then fewer losses vs 1x, then larger scale.",
            evaluation="Preselected scale is primary. Other grid results describe sensitivity on reused evaluation cohorts.",
        ),
    )
    for seed in training:
        study.gp.grasp_models(int(seed))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, cases in splits.items():
            scores = []
            for i, result in enumerate(pool.map(evaluate, ((split, case) for case in cases)), 1):
                scores.append(result)
                if i % 50 == 0 or i == len(cases):
                    print(f"{split} {i}/{len(cases)}", flush=True)
            metrics = summarize(split, scores)
            if split == "development":
                best = max(metrics, key=lambda r: (r["success"], -r["losses"], r["scale"]))
                study.trial.freeze(OUT / "selection.json", best)
                print("Development selection", best, flush=True)
            rows.extend(metrics)
            write_table(OUT / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    run(parser.parse_args().workers)
