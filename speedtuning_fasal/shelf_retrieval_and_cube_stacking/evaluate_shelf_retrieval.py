"""Run development, acquisition and paired blind evaluation in one process."""

import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path


import numpy as np
from shelf_speed_policy import (
    ACTIVE_ROUNDS,
    DEFAULT_SCALES,
    EVALUATION_ROUND,
    PhaseGP,
    SafetyScales,
    one_step_speed,
)
from shelf_scene import Shelf, DT, HAND_Y, OFFSET
from shelf_task import execute, post_success_margin, PHASES, SPEEDS, HOLD_STEPS
from trajectory import make_references, select_query

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "task_success"
FIELDS = ["depth", "back_gap", "side", "mass_scale"]


def layouts(seed, n):
    return np.random.default_rng(seed).uniform(
        [0.535, 0.160, 0.176, 0.92], [0.573, 0.196, 0.207, 1.08], (n, 4)
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def episode(
    scene,
    context,
    models,
    split,
    index,
    method,
    stages,
    trace_rows,
    cap=None,
    update=False,
    slow_grasp=False,
    queries=None,
    references=(),
    planned_speeds=None,
    evaluation_round=EVALUATION_ROUND,
    scales=DEFAULT_SCALES,
    observe_after_success=False,
):
    if observe_after_success and not update:
        raise ValueError("Post-success measurements are for training only")
    query = None
    if method in ("fa_sal", "random_data") and planned_speeds is None:
        query = select_query(
            models,
            context,
            round_number=index + 1 if update else None,
            references=references,
            slow_grasp=slow_grasp,
            evaluation_round=evaluation_round,
            scales=scales,
        )
        context = query["layout"]
    depth, gap, side, mass = context
    scene.reset(depth, gap, mass, side)
    state = 0.0
    status = "ok"
    observations = []
    completed = 0
    extra_steps = 0
    for k, name in enumerate(PHASES):
        if query is not None:
            if not query["plan"]:
                status = (
                    query["objective"]
                    if query["objective"] in ("reference_unavailable", "no_initial_reference")
                    else "no_certified_trajectory"
                )
                break
            speed = query["plan"][k]["speed_mps"]
        elif planned_speeds is not None:
            speed = planned_speeds[k]
        elif cap is not None:
            speed = SPEEDS[0] if slow_grasp and k == 1 else cap
        elif method == "one_step":
            speed = one_step_speed(
                models, context, k, state, slow_grasp, t=evaluation_round, scales=scales
            )
            if speed is None:
                status = "no_certified_command"
                break
        else:
            raise ValueError(f"Unknown policy: {method}")
        path = [] if trace_rows is not None else None
        r = execute(scene, k, speed, path, hold_scale_m=scales.hold_scale_m)
        status = r["status"]
        x = [*context, state, speed]
        if k == 0:
            state = float(scene.d.xpos[scene.palm, 0] + OFFSET[0] - scene.target_x)
        else:
            state = float(scene.d.xpos[scene.can, 1] - (HAND_Y + OFFSET[1]))
        task_margin = r["safety_margin"]
        gp_margin = scales.g_scale * task_margin
        if observe_after_success and k == 3 and status == "ok":
            # Keep the official finish and its next-state observation intact.
            extra = post_success_margin(scene, scales.hold_scale_m)
            gp_margin = scales.g_scale * min(r["min_height_margin_m"], extra)
            extra_steps = HOLD_STEPS
            r["post_success_margin_m"] = extra
        observations.append((k, x, [state, gp_margin]))
        completed += int(status == "ok")
        stages.append(
            dict(
                r,
                split=split,
                case=index,
                method=method,
                stage=name,
                speed=speed,
                state_in=x[-2],
                state_out=state,
                task_margin_m=task_margin,
                safety_margin=gp_margin,
            )
        )
        if path is not None:
            keys = [
                "time_s",
                "stage_id",
                "speed",
                "can_x",
                "can_y",
                "can_z",
                "hand_x",
                "contacts",
                "can_far_x",
            ]
            trace_rows.extend(dict(case=index, method=method, **dict(zip(keys, t))) for t in path)
        if status != "ok":
            break
    # Use measurements at the actual visited states, including the observed prefix
    # of a stopped trial. The entire query is over before either GP is refit.
    if update:
        for k, x, y in observations:
            models[k].observe(x, y)
    if query is not None and queries is not None:
        query.update(
            split=split, case=index, method=method, status=status, executed_points=len(observations)
        )
        queries.append(query)
    return dict(
        split=split,
        case=index,
        method=method,
        **dict(zip(FIELDS, context)),
        success=int(completed == len(PHASES)),
        status=status,
        elapsed_s=(scene.elapsed - extra_steps) * DT,
        completed_phases=completed,
    )


def write_queries(out, queries):
    with (out / "queries.jsonl").open("w") as stream:
        for query in queries:
            stream.write(json.dumps(query, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=ACTIVE_ROUNDS)
    parser.add_argument(
        "--g-scale",
        type=float,
        default=DEFAULT_SCALES.g_scale,
        help="Multiplier on the observed safety GP target",
    )
    parser.add_argument(
        "--hold-scale-m",
        type=float,
        default=DEFAULT_SCALES.hold_scale_m,
        help="Hold and contact margin scale in metres",
    )
    parser.add_argument(
        "--beta-g-scale",
        type=float,
        default=DEFAULT_SCALES.beta_g_scale,
        help="Multiplier on safety beta before its square root",
    )
    parser.add_argument(
        "--beta-f-scale",
        type=float,
        default=DEFAULT_SCALES.beta_f_scale,
        help="Multiplier on transition beta before its square root",
    )
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("--rounds must be nonnegative")
    try:
        scales = SafetyScales(
            g_scale=args.g_scale,
            hold_scale_m=args.hold_scale_m,
            beta_g_scale=args.beta_g_scale,
            beta_f_scale=args.beta_f_scale,
        )
    except ValueError as error:
        parser.error(str(error))
    out = RESULTS if args.rounds == ACTIVE_ROUNDS else RESULTS / f"rounds_{args.rounds}"
    if scales != DEFAULT_SCALES:
        out /= (
            f"g_{scales.g_scale}_hold_{scales.hold_scale_m}"
            f"_beta_g_{scales.beta_g_scale}_beta_f_{scales.beta_f_scale}"
        )
    out = args.out or out
    out.mkdir(parents=True, exist_ok=True)
    scene = Shelf()
    models = [PhaseGP(k) for k in range(4)]
    runs, stages, traces, queries = [], [], [], []
    # Separate seeds and scene resets for all four splits. Lock before test.
    for i, c in enumerate(layouts(107, 8)):
        runs.append(
            episode(
                scene,
                c,
                models,
                "seed",
                i,
                "slow_seed",
                stages,
                None,
                cap=SPEEDS[0],
                update=True,
                scales=scales,
            )
        )
    print("Seed runs", [r["status"] for r in runs], flush=True)
    for speed in SPEEDS:
        results = [
            episode(
                scene,
                c,
                models,
                "development",
                i,
                f"fixed_{speed:.2f}",
                stages,
                None,
                cap=speed,
                scales=scales,
            )
            for i, c in enumerate(layouts(211, 6))
        ]
        runs.extend(results)
        print("Development", speed, [r["status"] for r in results], flush=True)
    baseline = SPEEDS[0]
    random_models = deepcopy(models)
    random_profiles = np.random.default_rng(402).choice(SPEEDS, size=(args.rounds, len(PHASES)))
    references = make_references(models, layouts(107, 8), scales=scales)
    anchors = [
        dict(
            layout=list(ref.layout),
            speed_mps=ref.speed,
            initial_margin_m=ref.initial_margin_m,
            certified_steps=ref.certified_steps,
        )
        for ref in references
    ]
    (out / "references.json").write_text(json.dumps(anchors, indent=2) + "\n")
    for i, c in enumerate(layouts(401, args.rounds)):
        runs.append(
            episode(
                scene,
                c,
                models,
                "active",
                i,
                "fa_sal",
                stages,
                None,
                update=True,
                queries=queries,
                references=references,
                scales=scales,
            )
        )
        runs.append(
            episode(
                scene,
                c,
                random_models,
                "random",
                i,
                "random_data",
                stages,
                None,
                update=True,
                planned_speeds=random_profiles[i],
                scales=scales,
            )
        )
    write_csv(out / "episodes.csv", runs)
    write_csv(out / "phases.csv", stages)
    print("Active collection complete. Fixed reference", baseline, flush=True)
    for i, c in enumerate(layouts(938, 20)):
        for method in ("fixed", "one_step", "fa_sal", "random_data"):
            fitted = random_models if method == "random_data" else models
            runs.append(
                episode(
                    scene,
                    c,
                    fitted,
                    "test",
                    i,
                    method,
                    stages,
                    traces,
                    cap=baseline if method == "fixed" else None,
                    queries=queries,
                    evaluation_round=args.rounds + 1,
                    scales=scales,
                )
            )
        print("Test", i, [r["status"] for r in runs[-4:]], flush=True)
    write_csv(out / "episodes.csv", runs)
    write_csv(out / "phases.csv", stages)
    write_csv(out / "traces.csv", traces)
    write_queries(out, queries)
    from summarize_shelf_retrieval import summarize

    summarize(out, baseline, scales=scales)


if __name__ == "__main__":
    main()
