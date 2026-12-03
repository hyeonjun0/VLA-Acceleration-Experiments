"""Paired rerun of the shelf and stacking safety policies with frozen Rainbow weights."""

import argparse
import json

import numpy as np

from shelf_speed_policy import PhaseGP
from evaluate_shelf_retrieval import episode, layouts
from shelf_scene import Shelf
from shelf_task import HOLD_SECONDS, SPEEDS
from compare_shelf_speed_policies import (
    HERE,
    FIXED,
    SCALES,
    RainbowSpeedPolicy,
    logrow,
    save,
    summarize,
    torch,
    features,
)
from trajectory import make_references, select_query, predict_rollouts
import stack_comparison as stack

PREVIOUS = HERE / "results/speedtuning_20261202"
OUTPUT = HERE / "results/active_retest_20261202"
STACK_SEEDS = (131, 147, 173)
SHELF_SEEDS = (31, 47, 73)


def collect(task, seed, folder):
    if task == "shelf":
        scene = Shelf()
        anchors = layouts(130000 + seed, 16)
        active = layouts(140000 + seed, 40)
        models = [PhaseGP(k) for k in range(4)]

        def measure(c, plan, i, split):
            stages = []
            r = episode(
                scene,
                c,
                models,
                split,
                i,
                "planned",
                stages,
                None,
                planned_speeds=plan,
                update=True,
                observe_after_success=True,
            )
            return dict(r, phases=stages, extra_observation_s=HOLD_SECONDS * r["success"])
    else:
        world = stack.World()
        anchors = stack.contexts(390000 + seed, 16)
        active = stack.contexts(400000 + seed, 24)
        models = [PhaseGP(k) for k in range(4)]

        def measure(c, plan, i, split):
            return stack.run(world, c, 0.0, plan, models)

    try:
        data = []
        for i, c in enumerate(anchors):
            plan = (FIXED if i % 2 else [0.08] * 4) if task == "shelf" else [0.40] * 4
            row = dict(
                measure(c, plan, i, "anchor"), layout=list(c), profile=plan, split="anchor", case=i
            )
            data.append(row)
        save(folder / "anchors.json", data)
        if task == "stack":
            # Refit the anchor observations with the task-specific covariance.
            from retest_gp import CalibratedPhaseGP

            models[:] = [
                CalibratedPhaseGP.fit_anchors(k, m.x, m.y, task) for k, m in enumerate(models)
            ]
        refs = make_references(models, anchors, scales=SCALES["fa_speed"])
        for i, c in enumerate(active):
            q = select_query(
                models, c, round_number=i + 1, references=refs, scales=SCALES["fa_speed"]
            )
            if q["plan"]:
                row = measure(q["layout"], [p["speed_mps"] for p in q["plan"]], i, "active")
            else:
                row = dict(status="no_certified_trajectory", success=0, elapsed_s=0.0)
            data.append(dict(row, decision=q, split="active", case=i))
        save(folder / "acquisition.json", data)
        save(
            folder / "model.json",
            [{"x": m.x, "y": m.y, "gp": getattr(m, "params", None)} for m in models],
        )
    finally:
        if task == "stack":
            world.close()


def refine_shelf(seed, folder):
    """Use the same 16 training anchors and 40 active-query budget as the first run."""
    from retest_gp import CalibratedPhaseGP

    scene = Shelf()
    anchor_data = json.loads((folder / "anchors.json").read_text())
    models = []
    for k in range(4):
        x, y = [], []
        for r in anchor_data:
            if len(r["phases"]) <= k:
                continue
            phase = r["phases"][k]
            x.append([*r["layout"], phase["state_in"], phase["speed"]])
            y.append([phase["state_out"], phase["safety_margin"]])
        models.append(CalibratedPhaseGP.fit_anchors(k, x, y, "shelf"))
    refs = make_references(models, layouts(130000 + seed, 16), scales=SCALES["fa_speed"])
    rows = []
    for i, c in enumerate(layouts(140000 + seed, 40)):
        q = select_query(models, c, round_number=i + 1, references=refs, scales=SCALES["fa_speed"])
        context = q["layout"]
        plan = [p["speed_mps"] for p in q["plan"]]
        source = q["objective"]
        if not plan:
            best = -np.inf
            train_pool = np.vstack([c, layouts(190000 + seed * 100 + i, 7)])
            for other in train_pool:
                paths = predict_rollouts(models, other, t=i + 1, scales=SCALES["fa_speed"])
                j = paths.best("information_gain")
                if j is not None and paths.information_score[j] > best:
                    best = paths.information_score[j]
                    plan = list(paths.speeds[j])
                    context = list(other)
                    source = "certified_active_pool"
        stages = []
        if plan:
            row = episode(
                scene,
                context,
                models,
                "active",
                i,
                "planned",
                stages,
                None,
                planned_speeds=plan,
                update=True,
                observe_after_success=True,
            )
        else:
            row = dict(status="no_certified_trajectory", success=0, elapsed_s=0.0)
        rows.append(dict(row, source=source, profile=plan, layout=list(context), phases=stages))
    save(folder / "refined_acquisition.json", rows)
    save(folder / "refined_model.json", [{"x": m.x, "y": m.y, "gp": m.params} for m in models])


def restore(file):
    from retest_gp import CalibratedPhaseGP

    models = []
    for k, entry in enumerate(json.loads(file.read_text())):
        if entry["gp"] is not None:
            model = CalibratedPhaseGP(k, entry["gp"], entry["x"], entry["y"])
        else:
            model = PhaseGP(k)
            for x, y in zip(entry["x"], entry["y"]):
                model.observe(x, y)
        models.append(model)
    return models


def screen(models, c, rounds, method, cap, stage, distances, q):
    paths = predict_rollouts(models, c, t=rounds + 1, scales=SCALES[method])
    slack = paths.margins.min(axis=1)
    table = []
    for limit in cap:
        eligible = np.flatnonzero((slack >= 0) & (paths.speeds[:, stage] <= limit))
        if not len(eligible):
            table.append((None, 0))
            continue
        duration = (
            paths.nominal_motion_s if distances is None else (distances / paths.speeds).sum(axis=1)
        )
        near = eligible[duration[eligible] <= duration[eligible].min() + 0.1]
        scores = q[np.arange(4), np.searchsorted(SPEEDS, paths.speeds[near])].sum(axis=1)
        j = near[np.lexsort((duration[near], -scores))[0]]
        table.append((list(paths.speeds[j]), len(eligible)))
    return table


CAPS = [0.40, 0.28, 0.16, 0.08]
METHOD_NAMES = ("fixed", "speedtuning", "fa_speed", "fa_lowrisk")


def evaluate(task, seed, split, shard, nshards):
    prior = PREVIOUS / (f"seed_{seed}" if task == "shelf" else f"stack/seed_{seed}")
    folder = OUTPUT / task / f"seed_{seed}"
    newfile = folder / ("refined_model.json" if task == "shelf" else "model.json")
    models = restore(newfile)
    pol = RainbowSpeedPolicy.load(prior / "rainbow.pt", device="cpu")
    if split != "validation":
        picked = json.loads((OUTPUT / task / "selection.json").read_text())["caps"]
    cases = (
        32
        if split == "validation"
        else 64
        if split == "fresh"
        else (128 if task == "shelf" else 96)
    )
    if task == "shelf":
        scene = Shelf()
        coords = layouts(
            {"validation": 210000, "fresh": 220000, "paired": 170000}[split] + seed, cases
        )
        fixed = FIXED

        def runplan(c, plan, i):
            return episode(scene, c, [], split, i, "planned", [], None, planned_speeds=plan)
    else:
        world = stack.World()
        coords = stack.contexts(
            {"validation": 430000, "fresh": 440000, "paired": 410000}[split] + seed, cases
        )
        fixed = [0.40] * 4

        def runplan(c, plan, i):
            return stack.run(world, c, 0.0, plan)

    dest = folder / f"{split}_{shard:02d}.jsonl"
    existing = [json.loads(l) for l in dest.read_text().splitlines()] if dest.exists() else []
    done = {rs[0]["case"] for rs in existing}
    try:
        for i in range(shard, cases, nshards):
            if i in done:
                continue
            c = coords[i]
            distances = None
            if task == "stack":
                e, a, b = world.reset(c, 0.0)
                distances = np.array(
                    [
                        np.linalg.norm(e - (a + [0, 0, 0.105])),
                        0.105,
                        0.12 + np.linalg.norm((a + [0, 0, 0.12]) - (b + [0, 0, 0.145])),
                        0.179,
                    ]
                )
            states = np.stack([features(c, k) for k in range(4)])
            with torch.inference_mode():
                q = pol.network(torch.from_numpy(states)).numpy()
            actions = [
                ("fixed", fixed, None, None),
                ("speedtuning", SPEEDS[q.argmax(axis=1)], None, None),
            ]
            for method in METHOD_NAMES[2:]:
                caps = CAPS if split == "validation" else [picked[method]]
                scored = screen(
                    models,
                    c,
                    40 if task == "shelf" else 24,
                    method,
                    caps,
                    1 if task == "shelf" else 2,
                    distances,
                    q,
                )
                for limit, (profile, feasible) in zip(caps, scored):
                    key = method if split != "validation" else f"{method}_{limit:.2f}"
                    actions.append((key, profile, limit, feasible))
            cache = {}
            rows = []
            for name, profile, limit, feasible in actions:
                if profile is None:
                    row = dict(status="no_certified_trajectory", elapsed_s=0.0, success=0)
                else:
                    key = tuple(profile)
                    if key not in cache:
                        cache[key] = runplan(c, profile, i)
                    row = cache[key]
                rows.append(
                    dict(
                        row,
                        method=name,
                        case=i,
                        seed=seed,
                        layout=list(c),
                        split=split,
                        speeds=None if profile is None else list(profile),
                        cap=limit,
                        feasible=feasible,
                    )
                )
            logrow(dest, rows)
    finally:
        if task == "stack":
            world.close()


def task_rows(task, split):
    rows = []
    seeds = SHELF_SEEDS if task == "shelf" else STACK_SEEDS
    n = 32 if split == "validation" else 64 if split == "fresh" else 128 if task == "shelf" else 96
    for seed in seeds:
        seen = set()
        for f in sorted((OUTPUT / task / f"seed_{seed}").glob(f"{split}_*.jsonl")):
            for l in f.read_text().splitlines():
                batch = json.loads(l)
                key = batch[0]["case"]
                if key in seen:
                    raise ValueError("duplicated paired layout")
                seen.add(key)
                rows.extend(batch)
        if seen != set(range(n)):
            raise ValueError(f"incomplete split {task} {seed} {split}: {len(seen)}/{n}")
    return rows


def select(task):
    rows = task_rows(task, "validation")
    scores = summarize(rows, methods=sorted({r["method"] for r in rows}))
    base = scores["speedtuning"]["success"]
    caps = {}
    for m in METHOD_NAMES[2:]:

        def criterion(limit):
            s = scores[f"{m}_{limit:.2f}"]
            return (
                max(0, base - s["success"]),
                s["total_sim_s_per_success"] or np.inf,
                -s["success"],
                -limit,
            )

        caps[m] = min(CAPS, key=criterion)
    save(
        OUTPUT / task / "selection.json",
        dict(
            caps=caps,
            criterion="minimize success deficit vs baseline, then total sim seconds per success",
            validation=scores,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "refine", "evaluate", "select"])
    parser.add_argument("task", choices=["shelf", "stack"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", choices=["validation", "paired", "fresh"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "select":
        select(args.task)
    elif args.action == "evaluate":
        evaluate(args.task, args.seed, args.split, args.shard, args.nshards)
    else:
        folder = OUTPUT / args.task / f"seed_{args.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        if args.action == "refine":
            refine_shelf(args.seed, folder)
        else:
            collect(args.task, args.seed, folder)
