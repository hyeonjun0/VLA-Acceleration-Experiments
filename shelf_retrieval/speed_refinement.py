"""Select refinements to actively learned safe speed plans, with paired outcome metrics."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
import json
import time

import numpy as np
from rejection_retest import (
    HERE,
    PREVIOUS,
    OUTPUT as OLD,
    SHELF_SEEDS,
    STACK_SEEDS,
    FIXED,
    SCALES,
    SPEEDS,
    RainbowSpeedPolicy,
    Shelf,
    episode,
    features,
    layouts,
    logrow,
    restore,
    save,
    screen,
    stack,
    torch,
)
from trajectory import PROFILES, predict_rollouts

OUT = HERE / "results/active_speed_refinement_20261202"
KINDS = ("fa_speed", "fa_lowrisk")
METHODS = ("fixed", "speedtuning", "prior_fa_speed", "fa_speed", "prior_fa_lowrisk", "fa_lowrisk")
SIZES = {"development": 36, "validation": 32, "test": 96}
SHARDS = 4


def options(task):
    if task == "stack":
        return [(v, 0.0) for v in (0.30, 0.32, 0.34, 0.36, 0.38, 0.40)]
    return list(product((0.08, 0.22, 0.28, 0.34), (0.28, 0.40)))


def routed_features(task, c):
    if task == "shelf":
        return np.array(c)
    dx, dy = c[2] - c[0], c[3] - c[1]
    return np.r_[c, dx, dy, np.hypot(dx, dy)]


def pick(rule, x):
    if "axis" not in rule:
        return rule["option"]
    return rule["left"] if x[rule["axis"]] <= rule["threshold"] else rule["right"]


def variants(task, models, ctx, kind, q, rainbow, distances, cap):
    rounds, k = (40, 1) if task == "shelf" else (24, 2)
    old, _ = screen(models, ctx, rounds, kind, [cap], k, distances, q)[0]
    base = np.array(old if old is not None else rainbow)
    profiles = []
    for key, extension in options(task):
        p = base.copy()
        p[k] = key
        if task == "shelf":
            p[-1] = extension
        profiles.append(p)
    whole = np.vstack([PROFILES, profiles])
    roll = predict_rollouts(models, ctx, t=rounds + 1, scales=SCALES[kind], profiles=whole)
    safe = (roll.margins[-len(profiles) :] >= 0).all(axis=1)
    return [old] + [p if ok else old for p, ok in zip(profiles, safe)]


def physical_summary(task, r):
    phases = r["phases"]
    if task == "shelf":
        margin = [p["task_margin_m"] for p in phases]
        hold = len(phases) == 4 and phases[-1]["max_stable_hold_s"] >= 0.5
    else:
        margin = [p["margin"] for p in phases]
        hold = len(phases) == 4 and phases[-1]["hold_s"] >= 0.5
    bad = any(v < 0 for v in margin)
    return dict(
        success=int(r["success"]),
        elapsed_s=r["elapsed_s"],
        status=r["status"],
        violated=int(bad),
        retained=int(hold),
        clean=int(r["success"] and not bad),
    )


def worker(task, seed, split, shard):
    folder = OUT / task / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{split}_{shard}.jsonl"
    done = (
        {json.loads(l)["case"] for l in dest.read_text().splitlines()} if dest.exists() else set()
    )
    seedbase = {"development": 520000, "validation": 560000, "test": 600000}[split]
    prev = PREVIOUS / (f"seed_{seed}" if task == "shelf" else f"stack/seed_{seed}")
    fitted = (
        OLD / task / f"seed_{seed}" / ("refined_model.json" if task == "shelf" else "model.json")
    )
    models = restore(fitted)
    policy = RainbowSpeedPolicy.load(prev / "rainbow.pt", device="cpu")
    caps = json.loads((OLD / task / "selection.json").read_text())["caps"]
    rules = (
        json.loads((OUT / task / "selection.json").read_text())["rules"] if split == "test" else {}
    )
    if task == "shelf":
        coords = layouts(seedbase + seed, SIZES[split])
        scene = Shelf()

        def run(c, p, i):
            stages = []
            r = episode(scene, c, [], split, i, "planned", stages, None, planned_speeds=p)
            return physical_summary(task, dict(r, phases=stages))
    else:
        coords = stack.contexts(seedbase + seed, SIZES[split])
        world = stack.World()

        def run(c, p, i):
            return physical_summary(task, stack.run(world, c, 0.0, p))

    try:
        for i in range(shard, len(coords), SHARDS):
            if i in done:
                continue
            c = coords[i]
            x = routed_features(task, c)
            obs = np.stack([features(c, j) for j in range(4)])
            with torch.inference_mode():
                q = policy.network(torch.from_numpy(obs)).numpy()
            rainbow = SPEEDS[q.argmax(axis=1)]
            dist = None
            if task == "stack":
                e, a, b = world.reset(c, 0.0)
                dist = np.array(
                    [
                        np.linalg.norm(e - (a + [0, 0, 0.105])),
                        0.105,
                        0.12 + np.linalg.norm((a + [0, 0, 0.12]) - (b + [0, 0, 0.145])),
                        0.179,
                    ]
                )
            methods = {"fixed": FIXED if task == "shelf" else [0.40] * 4, "speedtuning": rainbow}
            for kind in KINDS:
                choices = variants(task, models, c, kind, q, rainbow, dist, caps[kind])
                methods["prior_" + kind] = choices[0]
                if split == "test":
                    methods[kind] = choices[pick(rules[kind], x)]
                else:
                    methods.update({kind + "_" + str(j): plan for j, plan in enumerate(choices)})
            cache = {}
            records = {}
            for key, plan in methods.items():
                if plan is None:
                    record = dict(
                        success=0,
                        elapsed_s=0.0,
                        status="no_certified_trajectory",
                        violated=0,
                        retained=0,
                        clean=0,
                    )
                else:
                    pk = tuple(plan)
                    if pk not in cache:
                        cache[pk] = run(c, plan, i)
                    record = cache[pk]
                records[key] = dict(record, speeds=None if plan is None else list(plan))
            logrow(dest, dict(seed=seed, case=i, layout=list(c), x=list(x), methods=records))
    finally:
        if task == "stack":
            world.close()


def read_split(task, split):
    allrows = []
    for seed in SHELF_SEEDS if task == "shelf" else STACK_SEEDS:
        rows = [
            json.loads(l)
            for f in (OUT / task / f"seed_{seed}").glob(f"{split}_*.jsonl")
            for l in f.read_text().splitlines()
        ]
        if sorted(r["case"] for r in rows) != list(range(SIZES[split])):
            raise ValueError(f"incomplete {task} {seed} {split}")
        allrows.extend(sorted(rows, key=lambda r: r["case"]))
    return allrows


def metrics(rows):
    n = len(rows)
    success = sum(r["success"] for r in rows)
    clean = sum(r["clean"] for r in rows)
    sim = sum(r["elapsed_s"] for r in rows)
    bad = sum(r["violated"] for r in rows)
    refused = sum(r["status"] == "no_certified_trajectory" for r in rows)
    return dict(
        n=n,
        success=success,
        success_rate=success / n,
        sim_s_per_attempt=sim / n,
        sim_s_per_success=sim / success if success else None,
        violations=bad,
        violation_rate=bad / n,
        clean_success=clean,
        sim_s_per_clean_success=sim / clean if clean else None,
        terminal_retention_rate=sum(r["retained"] for r in rows) / n,
        refused=refused,
        refusal_rate=refused / n,
        status_counts=dict(Counter(r["status"] for r in rows)),
    )


def fit(task):
    train = read_split(task, "development")
    val = read_split(task, "validation")
    rules = {}
    audit = {}
    for kind in KINDS:

        def arrays(rows):
            return np.array(
                [
                    [
                        [
                            r["methods"][f"{kind}_{j}"][key]
                            for key in ("success", "elapsed_s", "violated")
                        ]
                        for j in range(len(options(task)) + 1)
                    ]
                    for r in rows
                ]
            )

        a = arrays(train)
        v = arrays(val)

        def best(sub):
            cnt, sec, bad = sub.sum(axis=0).T
            return int(
                np.lexsort(
                    (
                        np.arange(len(cnt)),
                        np.divide(sec, cnt, out=np.full_like(sec, np.inf), where=cnt > 0),
                        bad,
                        -cnt,
                    )
                )[0]
            )

        xx = np.array([r["x"] for r in train])
        # Learn one split per feature using only development outcomes. The validation
        # set subsequently compares one stump per feature with all constant choices.
        candidates = [{"option": j} for j in range(a.shape[1])]
        for axis in range(xx.shape[1]):
            local = []
            for cut in np.quantile(xx[:, axis], [0.25, 0.50, 0.75]):
                left = xx[:, axis] <= cut
                j, k = best(a[left]), best(a[~left])
                if j == k:
                    continue
                cnt, sec, bad = a[np.arange(len(a)), np.where(left, j, k)].sum(axis=0)
                local.append(
                    (
                        (-cnt, bad, sec / max(cnt, 1)),
                        dict(axis=axis, threshold=float(cut), left=j, right=k),
                    )
                )
            if local:
                candidates.append(min(local, key=lambda p: p[0])[1])
        baseline = metrics([r["methods"]["speedtuning"] for r in val])
        previous = metrics([r["methods"]["prior_" + kind] for r in val])
        success_floor = max(previous["success"], baseline["success"])
        ceiling = min(previous["violations"], baseline["violations"])
        ordered = []
        for idx, rule in enumerate(candidates):
            picks = [pick(rule, r["x"]) for r in val]
            cnt, sec, bad = v[np.arange(len(v)), picks].sum(axis=0)
            # First retain the prior/baseline success and safety counts, then optimize cost.
            rank = (
                max(0, success_floor - cnt),
                max(0, bad - ceiling),
                sec / max(cnt, 1),
                -cnt,
                len(rule),
                idx,
            )
            ordered.append((rank, rule, int(cnt), float(sec), int(bad)))
        ordered.sort(key=lambda it: it[0])
        _, rules[kind], cnt, secs, bad = ordered[0]
        audit[kind] = dict(
            previous=previous,
            baseline=baseline,
            chosen_successes=cnt,
            chosen_sim_s=secs,
            chosen_violation_scenes=bad,
            n=len(val),
            rules_tested=len(candidates),
        )
    save(
        OUT / task / "selection.json",
        dict(
            rules=rules, options=["previous"] + [list(x) for x in options(task)], validation=audit
        ),
    )


def finish():
    summary = {}
    for task in ("shelf", "stack"):
        rows = read_split(task, "test")
        comparison = {}
        scores = {m: metrics([r["methods"][m] for r in rows]) for m in METHODS}
        n = SIZES["test"]
        rng = np.random.default_rng(357)
        draws = np.concatenate(
            [rng.integers(j * n, (j + 1) * n, size=(2000, n)) for j in range(3)], axis=1
        )
        for kind in KINDS:
            comparison[kind] = {}
            for control in ("prior_" + kind, "speedtuning", "fixed"):

                def bootstrap(m):
                    z = np.array(
                        [[r["methods"][m]["success"], r["methods"][m]["elapsed_s"]] for r in rows]
                    )
                    sim = z[draws].sum(axis=1)
                    return sim[:, 0] / len(rows), sim[:, 1] / sim[:, 0]

                a, b = bootstrap(kind)
                c, d = bootstrap(control)
                comparison[kind][control] = dict(
                    delta_success_pp_ci95=list(np.percentile(100 * (a - c), [2.5, 97.5])),
                    delta_cost_s_ci95=list(np.percentile(b - d, [2.5, 97.5])),
                )
        summary[task] = dict(
            metrics=scores, paired_bootstrap_conditional_on_training_seeds=comparison
        )
    save(OUT / "summary.json", summary)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save(
        OUT / "design.json",
        dict(
            layouts_per_training_seed=SIZES,
            shelf_options=options("shelf"),
            stack_options=options("stack"),
            objective="match or exceed baseline/prior validation success and do not exceed violation counts, then minimize total sim time per success",
            notes="Frozen active FA-SAL and Rainbow checkpoints; revised candidates pass all four stage checks. An ineligible variant falls back only to the prior screened plan or refuses. No randomized collection model. No test labels used for selection.",
            metrics="All assigned layouts included. Violation = any measured executed phase with original g < 0. Refusal costs zero simulated seconds and counts as failure, reported separately. Terminal retention is the original task-specific 0.5 s hold.",
        ),
    )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=24, mp_context=get_context("fork")) as pool:
        for split in SIZES:
            save(OUT / "status.json", dict(stage=split, updated=time.time()))
            jobs = [
                pool.submit(worker, t, s, split, j)
                for t, seeds in (("shelf", SHELF_SEEDS), ("stack", STACK_SEEDS))
                for s in seeds
                for j in range(SHARDS)
            ]
            for job in jobs:
                job.result()
            if split == "validation":
                for t in ("shelf", "stack"):
                    fit(t)
    finish()
    save(OUT / "status.json", dict(stage="finished", finished=time.time()))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        save(OUT / "status.json", dict(stage="error", message=repr(exc)))
        raise
