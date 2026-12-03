import argparse
import csv
import os
from collections import defaultdict
from functools import lru_cache
from multiprocessing import get_context
import numpy as np
from handoff_checkpoints_and_seeds import OUT, BLOCK, SEEDS, actor, checkpoint, position, read, save, sha
import simulate_cube_handoff as cube
from handoff_safety_gp import LocalGP
from handoff_outcome_model import spread
from handoff_outcome_model import Outcome as BaseOutcome


class Outcome(BaseOutcome):
    """Keep Bernoulli uncertainty on probability units for both outcome heads."""

    def __init__(self, data):
        super().__init__(data)
        scale = max(0.12, float(np.std([v[1][1] for v in data])))
        self.w[:, 1] *= self.scale[1] / scale
        self.scale[1] = scale


def cube_one(args):
    return cube.episode(*args)


def parallel(fn, jobs, workers):
    with get_context("fork").Pool(workers) as pool:
        return list(pool.imap(fn, jobs, chunksize=4))


def guard_training(ck, root, seed, workers):
    base = 61000000 + (seed - 57101) * 100000

    def labels(start, n, guard=None, active=False):
        jobs = [
            (s, "nominal", ck, (s - base) % len(cube.PROGRAMS), guard, active, True)
            for s in range(start, start + n)
        ]
        return [z for r in parallel(cube_one, jobs, workers) for z in r["trace"]]

    data = [z[:2] for z in spread(labels(base, 96), 160)]
    cal = [z[:2] for z in labels(base + 1000, 80)]
    counts = []
    for i in range(3):
        gp = LocalGP(dict(data=data, multipliers=[1.28] * 6))
        gp.calibrate(cal)
        stage = root / f"guard-{i}.json"
        save(stage, gp.spec)
        obs = labels(base + 2000 + 200 * i, 48, stage, True)
        eligible = [z for z in obs if z[2]]
        chosen = spread(sorted(eligible, key=lambda z: -z[3])[: max(40, len(eligible) // 2)], 40)
        data.extend([z[:2] for z in chosen])
        counts.append(len(chosen))
    if not any(counts):
        raise ValueError("No eligible active transition queries")
    gp = LocalGP(dict(data=data, multipliers=[1.28] * 6, active_round_sizes=counts))
    gp.calibrate([z[:2] for z in labels(base + 4000, 96)])
    save(root / "guard.json", gp.spec)


def active_poses(fit, xy, seeds, n):
    mean, sd, var = fit.predict(xy)
    # Prefer unobserved poses with plausible success and uncertain clean completion.
    p = np.clip(mean[:, 1], 0, 1)
    score = (
        np.log1p(var / fit.noise**2)
        * np.clip(mean[:, 0] + sd[:, 0], 0.10, 1)
        * (0.25 + 3 * p * (1 - p))
    )
    selected = []
    for _ in range(n):
        j = int(np.argmax(score))
        selected.append(int(seeds[j]))
        score *= 1 - np.exp(-0.5 * np.sum(((xy - xy[j]) / 0.02) ** 2, axis=1))
        score[j] = -1
    return selected


def fit_routes(spec, xy):
    preds = [Outcome(d).predict(xy)[:2] for d in spec["data"]]
    mean = np.stack([x[0] for x in preds])
    sd = np.stack([x[1] for x in preds])
    return mean, sd


def decisions(mean, sd, kind, penalty):
    success = np.clip(mean[:, :, 0] - 0.25 * sd[:, :, 0], 0.01, 1.0)
    clean = np.clip(mean[:, :, 1] - 0.25 * sd[:, :, 1], 0.01, 1.0)
    if kind == "fast":
        return np.argmin(mean[:, :, 2] + penalty * (1 - success) + 0.5 * (1 - clean), axis=0)
    return np.argmin(mean[:, :, 2] / clean + penalty * (1 - clean), axis=0)


def cube_train(seed, ck, workers, root=None):
    root = root or OUT / "models" / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    actor(ck)
    if not (root / "guard.json").exists():
        guard_training(ck, root, seed, workers)
    gf = root / "guard.json"
    base = 62000000 + (seed - 57101) * 100000
    nprog = len(cube.PROGRAMS)

    def collect(pairs):
        return parallel(cube_one, [(s, "nominal", ck, p, gf) for s, p in pairs], workers)

    def append(data, pairs, rows):
        for (s, p), r in zip(pairs, rows):
            data[p].append(
                [
                    position(s, "nominal")[:2].tolist(),
                    [float(r["ok"]), float(r["clean"]), r["ticks"] / 50],
                ]
            )

    data = [[] for _ in range(nprog)]
    pairs = [(s, p) for s in range(base, base + 36) for p in range(nprog)]
    append(data, pairs, collect(pairs))
    for i in range(3):
        seeds = np.arange(base + 1000 + i * 1000, base + 1800 + i * 1000)
        xy = np.stack([position(int(s), "nominal")[:2] for s in seeds])
        pairs = []
        for p in range(nprog):
            pairs.extend((s, p) for s in active_poses(Outcome(data[p]), xy, seeds, 20))
        append(data, pairs, collect(pairs))
    ss = list(range(base + 6000, base + 6160))
    xy = np.stack([position(s, "nominal")[:2] for s in ss])
    pairs = [(s, p) for s in ss for p in range(nprog)]
    results = collect(pairs)
    reference = parallel(cube_one, [(s, "nominal", ck, None, None) for s in ss], workers)
    spec = dict(
        data=data,
        training_seed=seed,
        checkpoint=sha(ck),
        guard_sha=sha(gf),
        settings={},
        validated={},
        validation={},
    )
    mean, sd = fit_routes(spec, xy)

    def score(rows):
        ok = sum(r["ok"] for r in rows)
        clean = sum(r["clean"] for r in rows)
        t = sum(r["ticks"] for r in rows) / 50
        return dict(
            ok=ok,
            clean=clean,
            bad=sum(r["bad_ticks"] > 0 for r in rows),
            ticks=sum(r["bad_ticks"] for r in rows),
            time=t / len(rows),
            safe_cost=t / clean if clean else 1e12,
        )

    bench = score(reference)
    spec["baseline_validation"] = bench
    for kind in ["fast", "clean"]:
        scores = {}
        for weight in [0, 1, 3, 6, 12, 24, 48]:
            picks = decisions(mean, sd, kind, weight)
            rs = [results[j * nprog + p] for j, p in enumerate(picks)]
            assert all(r["initial"] == reference[j]["initial"] for j, r in enumerate(rs))
            scores[weight] = score(rs)
        good = [
            w
            for w, v in scores.items()
            if v["ok"] >= bench["ok"] and v["bad"] <= bench["bad"] and v["ticks"] <= bench["ticks"]
        ]
        metric = "time" if kind == "fast" else "safe_cost"
        choice = min(good or scores, key=lambda w: (scores[w][metric], -scores[w]["ok"]))
        spec["settings"][kind] = choice
        spec["validated"][kind] = bool(good)
        spec["validation"][kind] = scores
    save(root / "routes.json", spec)


def scene(args):
    task, seed, domain, ck, plans, guard_file, ablate = args
    rows = []
    ident = None
    for label, (plan, miss) in zip(
        ("baseline", "fast", "clean", "fast_no_guard", "clean_no_guard"), plans
    ):
        gf = None if label == "baseline" or "no_guard" in label else guard_file
        r = cube.episode(seed, domain, ck, plan, gf)
        clean = r["clean"]
        identity = (r["initial"], r["policy"], r["mass"], r["friction"])
        if ident is not None and ident != identity:
            raise ValueError("Initial state mismatch")
        ident = identity
        rows.append(
            dict(
                seed=seed,
                method=label,
                ok=int(r["ok"]),
                clean=int(clean),
                bad=int(r["bad_ticks"] > 0),
                bad_ticks=r["bad_ticks"],
                ticks=r["ticks"],
                first=r["first"],
                retained=int(r["retained"]),
                error=int(bool(r["error"])),
                initial=r["initial"],
                checkpoint=r["policy"],
                mass=r["mass"],
                friction=r["friction"],
                program=plan,
                checked=r["checked"],
                veto=r["veto"],
                fallback=r["fallback"],
                route_fallback=int(miss),
            )
        )
    return rows


def evaluate(task, train_seed, budget, domain, block, workers, ck=None, root=None):
    ck = ck or checkpoint(task, train_seed, budget)
    root = root or OUT / "paired" / task / str(train_seed) / str(budget) / domain
    root.mkdir(parents=True, exist_ok=True)
    actor(ck)
    start = 65000000 + block * BLOCK
    seeds = list(range(start, start + BLOCK))
    xy = np.stack([position(s, domain)[:2] for s in seeds])
    gf = None
    folder = OUT / "models" / str(train_seed)
    spec = read(folder / "routes.json")
    gf = folder / "guard.json"
    assert sha(gf) == spec["guard_sha"]
    mu, sd = fit_routes(spec, xy)
    selections = [decisions(mu, sd, k, spec["settings"][k]) for k in ["fast", "clean"]]
    plans = [((None, False), (int(f), False), (int(c), False)) for f, c in zip(*selections)]
    ablate = domain == "nominal" and block < 4
    if ablate:
        plans = [p + p[1:] for p in plans]
    jobs = [(task, s, domain, ck, p, gf, ablate) for s, p in zip(seeds, plans)]
    rows = [r for rs in parallel(scene, jobs, workers) for r in rs]
    path = root / f"{block:04d}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    totals = {}
    for label in dict.fromkeys(r["method"] for r in rows):
        vals = [r for r in rows if r["method"] == label]
        totals[label] = {
            k: sum(r[k] for r in vals)
            for k in [
                "ok",
                "clean",
                "bad",
                "ticks",
                "retained",
                "error",
                "veto",
                "checked",
                "fallback",
            ]
        }
        totals[label]["n"] = len(vals)
    save(
        path.with_suffix(".json"),
        dict(
            task=task,
            train_seed=train_seed,
            budget=budget,
            domain=domain,
            block=block,
            first_seed=start,
            last_seed=seeds[-1],
            checkpoint=rows[0]["checkpoint"],
            totals=totals,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "eval"))
    parser.add_argument("task")
    parser.add_argument("seed", type=int)
    parser.add_argument("budget", type=int)
    parser.add_argument("domain", nargs="?", default="nominal")
    parser.add_argument("block", type=int, nargs="?", default=0)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ck = checkpoint(args.task, args.seed, args.budget)
    if args.mode == "fit":
        cube_train(args.seed, ck, args.workers)
    else:
        evaluate(args.task, args.seed, args.budget, args.domain, args.block, args.workers)
