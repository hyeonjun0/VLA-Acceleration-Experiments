"""Paired grasp rule and training-time experiment with episode-level validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from statistics import mean
import traceback

from . import drawer_mark_grasp_scale_sweep as sweep
from . import drawer_mark_phase_attribution as study
from .drawer_pilot import save
from .drawer_report import read, write_table

gp, trial = study.gp, study.trial
OUT = sweep.OUT.parent / "timing_m2"
ARMS = ("original_fastest", "original_best_lcb", "adjacent_fastest", "adjacent_best_lcb")


def added_sites(nominal):
    rows = nominal["rows"]
    center = nominal["sites"][str(study.EXTRACT)]
    # Do not skip across a phase change or a discrete-action boundary.
    return [
        i
        for i in (center - 1, center + 1)
        if 0 <= i < len(rows)
        and rows[i][0] == study.EXTRACT
        and rows[i][3] == rows[center][3]
        and rows[i][3] - rows[i][1] >= 1.25 * rows[i][9]
    ]


def branch_file(demo, index, rate):
    return OUT / "training" / f"d{demo}" / f"i{index}" / f"{rate}.json"


def collect(job):
    demo, index = job
    rates = trial.RATES
    full = all(branch_file(demo, index, r).exists() for r in rates)
    if full:
        return
    trial.carry.enable_fast_scene_loading()
    nominal = read(trial.nominal_path(demo))
    policy = trial.BranchRecorder(demo, nominal, output_for=branch_file)
    policy.sites = {index}
    try:
        score = trial.replay_to_mark(trial.adapter(), demo, None, phase_controller=policy)
        if policy.branch is not None:
            idx, phase, rate = policy.branch
            if (
                idx != index
                or phase != study.EXTRACT
                or score["goal_xy"] != nominal["score"]["goal_xy"]
                or any(row[8] != (rate if j == idx else 100) for j, row in enumerate(policy.trace))
            ):
                raise ValueError(f"Unmatched training intervention {demo}/{policy.branch}")
            save(
                branch_file(demo, idx, rate),
                dict(
                    demo=demo,
                    index=idx,
                    rate=rate,
                    fork=policy.fork,
                    row=policy.trace[idx],
                    score=score,
                ),
            )
            os._exit(0)
        if score != nominal["score"] or policy.trace != nominal["rows"]:
            raise ValueError(f"Nominal branch mismatch {demo}/{index}")
        fork = read(branch_file(demo, index, rates[1]))["fork"]
        save(
            branch_file(demo, index, 100),
            dict(demo=demo, index=index, rate=100, fork=fork, row=policy.trace[index], score=score),
        )
    except BaseException:
        if policy.branch is not None:
            traceback.print_exc()
            os._exit(1)
        raise


@lru_cache(maxsize=None)
def grasp_branches(demo):
    nominal = read(trial.nominal_path(demo))
    center = nominal["sites"][str(study.EXTRACT)]
    records = []
    for idx in (center, *added_sites(nominal)):
        data = [
            read(
                trial.branch_path(demo, study.EXTRACT, r)
                if idx == center
                else branch_file(demo, idx, r)
            )
            for r in trial.RATES
        ]
        for rate, b in zip(trial.RATES, data, strict=True):
            row = b["row"]
            if (
                b["demo"],
                b["index"],
                b["rate"],
                b["fork"],
                row[:8],
                row[8],
                b["score"]["goal_xy"],
            ) != (
                demo,
                idx,
                rate,
                data[0]["fork"],
                nominal["rows"][idx][:8],
                rate,
                nominal["score"]["goal_xy"],
            ):
                raise ValueError(f"Training record mismatch at {demo}/{idx}/{rate}")
            records.append((idx != center, row, b["score"]["mark_success"]))
    return records


@lru_cache(maxsize=10)
def adjacent_models(seed):
    f, _, demos = gp.grasp_models(seed)
    xs, ys = [], []
    for demo in demos:
        for _, row, success in grasp_branches(demo):
            xs.append(gp.training_input(row))
            ys.append(float(success) - 0.5)
    return f, gp.ExactGP(xs, ys, gp.SETTINGS["g_noise_sd"]), demos


def policy(case, arm):
    expanded = arm.startswith("adjacent_")
    models = adjacent_models(case["seed"]) if expanded else gp.grasp_models(case["seed"])
    return study.IsolatedPolicy(
        case,
        "grasp_first",
        horizon=2,
        g_std_scale=0.025,
        models=models,
        selection=arm.split("_", 1)[1],
    )


def development(job):
    case, arms = job
    demo = case["episode"]
    path = OUT / "development" / arms[0] / f"{demo:06d}.json"
    if path.exists():
        batch = read(path)
        if batch["case"] != case or set(batch["arms"]) != set(arms):
            raise ValueError(f"Different case or arms at {path}")
        return batch["arms"]
    if demo in gp.grasp_models(case["seed"])[2]:
        raise ValueError(f"Training overlap in development case {demo}")
    trial.carry.enable_fast_scene_loading()
    fixed = read(trial.nominal_path(demo))["score"]
    policies = {a: policy(case, a) for a in arms}
    results = study.replay_gp_policies(trial.adapter(), case, fixed, policies)
    if "original_fastest" in results:
        archived = read(sweep.OUT / "development" / f"{demo:06d}.json")
        if archived["case"] != case or archived["scales"]["0.025"] != results["original_fastest"]:
            raise ValueError(f"Failed to reproduce original policy at {demo}")
    save(path, dict(case=case, arms=results))
    return results


def summarize(arm, rows):
    gains = sum(r["gp_success"] and not r["fixed_success"] for r in rows)
    losses = sum(r["fixed_success"] and not r["gp_success"] for r in rows)
    return dict(
        arm=arm,
        n=len(rows),
        fixed_success=sum(r["fixed_success"] for r in rows),
        success=sum(r["gp_success"] for r in rows),
        gains=gains,
        losses=losses,
        net=gains - losses,
        accelerated=sum(r["first_fast"] is not None for r in rows),
        mean_seconds=mean(r["gp_seconds"] for r in rows),
        fixed_mean_seconds=mean(r["fixed_seconds"] for r in rows),
    )


def stage(workers, func, jobs):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        output = []
        for i, value in enumerate(pool.map(func, jobs), 1):
            output.append(value)
            if i % 20 == 0 or i == len(jobs):
                print(f"{func.__name__} {i}/{len(jobs)}", flush=True)
    return output


def training_summary(sites):
    totals = []
    for group in ("original", "added"):
        mixed = recoveries = losses = count = 0
        recovered_parents = set()
        for key, adjacent in sites.items():
            demo = int(key)
            nominal = read(trial.nominal_path(demo))
            indices = [nominal["sites"][str(study.EXTRACT)]] if group == "original" else adjacent
            for idx in indices:
                outcomes = []
                for rate in trial.RATES:
                    path = (
                        trial.branch_path(demo, study.EXTRACT, rate)
                        if group == "original"
                        else branch_file(demo, idx, rate)
                    )
                    outcomes.append(read(path)["score"]["mark_success"])
                if outcomes[0] != nominal["score"]["mark_success"]:
                    raise ValueError(f"Different nominal training label at {demo}/{idx}")
                count += 1
                mixed += len(set(outcomes)) > 1
                if outcomes[0]:
                    losses += outcomes.count(False)
                else:
                    recoveries += outcomes.count(True)
                    if any(outcomes):
                        recovered_parents.add(demo)
        totals.append(
            dict(
                sites=group,
                n=count,
                branches=count * len(trial.RATES),
                mixed_sites=mixed,
                recoveries=recoveries,
                losses=losses,
                recovery_parents=" ".join(map(str, sorted(recovered_parents))),
            )
        )
    write_table(OUT / "training_summary.csv", totals)


def train_and_select(workers):
    training = read(trial.OUT / "design.json")["training"]
    cases = sweep.development_cases(training)
    demos = [c["episode"] for c in cases]
    sites = {str(d): added_sites(read(trial.nominal_path(d))) for d in demos}
    trial.freeze(
        OUT / "design.json",
        dict(
            horizon=2,
            g_std_scale=0.025,
            kappa=1,
            rates=list(trial.RATES),
            training=training,
            development=cases,
            added_indices=sites,
            arms=list(ARMS),
            rule="Highest current-command g LCB among fully feasible fast speeds, strictly above nominal LCB; otherwise 1x and replan. Equal best fast scores prefer the lower speed.",
            data="Add immediate eligible predecessor and successor of each original training site. One physical command then nominal to episode end. Refit g only. Each validation original is excluded from its assigned model including all its interventions.",
            selection="Maximize recoveries minus losses vs fixed 1x across original development episodes, then fewer losses, then earlier entry in arms.",
        ),
    )
    for seed in training:
        gp.grasp_models(int(seed))

    def compare(arms):
        results = stage(workers, development, [(c, arms) for c in cases])
        return [summarize(a, [r[a] for r in results]) for a in arms]

    metrics = compare(ARMS[:2])
    write_table(OUT / "development_summary.csv", metrics)
    print("Original models", metrics, flush=True)
    stage(workers, collect, [(d, i) for d in demos for i in sites[str(d)]])
    training_summary(sites)
    for seed in training:
        adjacent_models(int(seed))
    metrics.extend(compare(ARMS[2:]))
    write_table(OUT / "development_summary.csv", metrics)
    best = max(metrics, key=lambda m: (m["net"], -m["losses"], -ARMS.index(m["arm"])))
    trial.freeze(OUT / "selection.json", best)
    print("Frozen selection", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    import robocasa

    train_and_select(args.workers)
