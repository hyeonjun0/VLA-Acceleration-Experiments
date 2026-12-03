"""Complete validation before selecting the guard and evaluating both paired cohorts."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time
import json
import numpy as np
from rejection_retest import (
    OUTPUT,
    PREVIOUS,
    SHELF_SEEDS,
    STACK_SEEDS,
    METHOD_NAMES,
    CAPS,
    collect,
    refine_shelf,
    evaluate,
    select,
    save,
    task_rows,
    summarize,
    torch,
)

SHARDS = 3


def train(task, seed):
    folder = OUTPUT / task / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "model.json").exists():
        collect(task, seed, folder)
    if task == "shelf" and not (folder / "refined_model.json").exists():
        refine_shelf(seed, folder)


def report(task, split):
    rows = task_rows(task, split)
    result = summarize(rows, methods=METHOD_NAMES)
    delta = {}
    by_method = {
        m: sorted([r for r in rows if r["method"] == m], key=lambda r: (r["seed"], r["case"]))
        for m in METHOD_NAMES
    }

    def paired(a, b):
        a = np.array([[r["success"], r["elapsed_s"]] for r in a])
        b = np.array([[r["success"], r["elapsed_s"]] for r in b])
        rng = np.random.default_rng(1773)
        ix = np.concatenate(
            [
                rng.integers(i, i + len(a) // 3, (2000, len(a) // 3))
                for i in range(0, len(a), len(a) // 3)
            ],
            axis=1,
        )
        x = a[ix].sum(axis=1)
        y = b[ix].sum(axis=1)
        diff = (x[:, 0] - y[:, 0]) / len(a)
        valid = (x[:, 0] > 0) & (y[:, 0] > 0)
        c = x[valid, 1] / x[valid, 0] - y[valid, 1] / y[valid, 0]
        rate = lambda z: z[:, 1].sum() / z[:, 0].sum() if z[:, 0].sum() else None
        ra, rb = rate(a), rate(b)
        return dict(
            success_delta_pp=100 * (a[:, 0] - b[:, 0]).mean(),
            success_delta_ci95_pp=list(100 * np.percentile(diff, [2.5, 97.5])),
            cost_delta_s=ra - rb if ra is not None and rb is not None else None,
            cost_delta_ci95_s=list(np.percentile(c, [2.5, 97.5])) if valid.all() else None,
        )

    for m in METHOD_NAMES[2:]:
        delta[m] = paired(by_method[m], by_method["speedtuning"])
    details = dict(
        methods=result,
        paired_vs_speedtuning=delta,
        bootstrap="within-seed, paired layouts, 2000 draws; conditional on the three trained seeds",
    )
    if split == "paired":
        seeds = SHELF_SEEDS if task == "shelf" else STACK_SEEDS
        old = []
        for seed in seeds:
            folder = PREVIOUS / (f"seed_{seed}" if task == "shelf" else f"stack/seed_{seed}")
            for l in (folder / "paired.jsonl").read_text().splitlines():
                batch = json.loads(l)
                for m, r in zip(METHOD_NAMES, batch):
                    old.append(dict(r, method=m))
        for m in METHOD_NAMES:
            former = sorted(
                [r for r in old if r["method"] == m], key=lambda r: (r["seed"], r["case"])
            )
            assert [r["layout"] for r in former] == [r["layout"] for r in by_method[m]]
            if m in ("fixed", "speedtuning"):
                details[m + "_control_replay_disagreements"] = sum(
                    (r["success"] != s["success"] or abs(r["elapsed_s"] - s["elapsed_s"]) > 1e-6)
                    for r, s in zip(former, by_method[m])
                )
            else:
                details[m + "_change_vs_previous"] = paired(by_method[m], former)
        details["previous"] = summarize(old, methods=METHOD_NAMES)
    return details


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    tasks = [
        (task, s) for task, seeds in [("shelf", SHELF_SEEDS), ("stack", STACK_SEEDS)] for s in seeds
    ]
    save(
        OUTPUT / "design.json",
        dict(
            seeds=tasks,
            validation_layouts_per_seed=32,
            fresh_layouts_per_seed=64,
            speed_caps_mps=CAPS,
            shelf_cap_stage="grasp",
            stack_cap_stage="transport",
            notes="Existing paired layouts are retrospective. Independent fresh cohort was not used for development or selection. Training extra observation time is excluded from all test runs.",
        ),
    )
    with ProcessPoolExecutor(max_workers=18, mp_context=get_context("fork")) as pool:
        for f in [pool.submit(train, t, s) for t, s in tasks]:
            f.result()
        for split in ("validation", "paired", "fresh"):
            save(OUTPUT / "status.json", dict(stage=split, updated=time.time()))
            jobs = [
                pool.submit(evaluate, t, s, split, j, SHARDS)
                for t, s in tasks
                for j in range(SHARDS)
            ]
            for f in jobs:
                f.result()
            if split == "validation":
                for task in ("shelf", "stack"):
                    select(task)
            else:
                save(
                    OUTPUT / (split + "_summary.json"),
                    {t: report(t, split) for t in ("shelf", "stack")},
                )
    save(OUTPUT / "status.json", dict(stage="finished", finished=time.time()))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        save(OUTPUT / "status.json", dict(stage="error", error=repr(exc)))
        raise
