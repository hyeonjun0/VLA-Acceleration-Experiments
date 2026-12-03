"""Scene-grouped evaluation of paired success differences for constant approach speeds."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit

from . import drawer_ablation as old
from .drawer_event_report import choose, forecast, logistic_fit
from .drawer_gp import Tracker, confidence_multiplier
from .drawer_paired_gain import OUT, extra_path
from .drawer_pilot import OUT as PILOT, SPEEDS, environment, replay, save
from .drawer_report import crossed_success_interval, read, write_table
from .drawer_window_sweep import full_path


VARIANTS = ("paired", "paired_distance", "paired_path")


def nominal_record(d):
    original = old.source(d, "fixed", "npz")
    if original.exists():
        return original
    dest = OUT / "nominal" / f"d{d}.npz"
    if not dest.with_suffix(".json").exists() or not dest.exists():
        recorder = old.Recorder()
        episode = replay(old.adapter(), d, recorder)
        old.record_path(dest, recorder)
        save(dest.with_suffix(".json"), old.slim(episode))
    return dest


def pooled_tracker(train_ids, nominal):
    parts = [nominal[d][0] for d in train_ids]
    successful = [nominal[d][0] for d in train_ids if nominal[d][1]]
    limits = [
        np.quantile(np.concatenate([p[p[:, -2] == near, -1] for p in successful]), 0.99) + 0.005
        for near in (0, 1)
    ]
    history = old.posterior(parts)
    t = 1 + len(history[0])
    model = Tracker("joint8", "eval", history, limits, t=t)
    model.width = confidence_multiplier(t, 0.05)
    return model


def geometry(context):
    relative = np.asarray(context["relative_grip"])
    close = context["close"]
    reference = np.asarray(context["ref"])[max(0, close - 20) : close + 1]
    segments = np.diff(reference, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    directions = segments[lengths > 1e-6] / lengths[lengths > 1e-6, None]
    dots = (directions[:-1] * directions[1:]).sum(axis=1)
    turn = np.arccos(np.clip(dots, -1, 1)).mean() if dots.size else 0.0
    return np.r_[relative, np.linalg.norm(relative), lengths.sum(), turn]


def load_scenes(protocol):
    scenes = {}
    for split in ("fit", "extra_train", "repeat_test", "new_test"):
        path = full_path if split in ("fit", "repeat_test") else extra_path
        for d in protocol[split]:
            branches = [read(path(d, i)) for i in range(len(SPEEDS))]
            c = branches[0]["context"]
            if (
                d in scenes
                or c["pos"] != 0
                or any(
                    r["demo"] != d or r["speed"] != s or r["context"] != c
                    for r, s in zip(branches, SPEEDS)
                )
            ):
                raise ValueError(f"Invalid matched branches or overlapping splits on scene {d}")
            scenes[d] = dict(
                context=c,
                geom=geometry(c),
                split=split,
                y=np.array([int(r["official_success"]) for r in branches]),
                seconds=[r["seconds"] for r in branches],
                closing_ticks=[r["closing_tick"] - c["tick"] for r in branches],
            )
    return scenes


def scaled_inputs(x, geom, center, scale, variant):
    if variant == "paired":
        return x
    z = (geom - center) / scale
    result = x.copy()
    result[:, :, 1:4] = z[:, None, :3]
    acceleration = (np.asarray(SPEEDS) - 1) / 0.25
    result[:, :, 9] = z[:, 3:4] * acceleration
    if variant == "paired_path":
        path = np.broadcast_to(z[:, None, 4:], (*x.shape[:2], 2))
        result = np.concatenate([result, path], axis=2)
    return result


def ridge(x, y):
    """Intercept plus slopes. Fit one head per speed with fixed unit slope penalty."""
    slopes = x[:, 1:]
    center = slopes.mean(axis=0)
    centered = slopes - center
    weights = np.linalg.solve(
        centered.T @ centered + np.eye(centered.shape[1]), centered.T @ (y - y.mean())
    )
    return np.r_[y.mean() - center @ weights, weights]


def highest_gain(gain, cost):
    return choose(np.isclose(gain, gain.max(), rtol=0, atol=1e-12), cost)[0]


def fit_and_score(scenes, model, train, test, regime, seed, fold, choices, predictions):
    if set(train) & set(test) or len(set(train)) != len(train):
        raise ValueError("Scene split overlaps")
    ids = train + test
    plans = [[forecast(scenes[d]["context"], s, model) for s in SPEEDS] for d in ids]
    x = np.array([[p["x"][0] for p in row] for row in plans])
    geom = np.stack([scenes[d]["geom"] for d in ids])
    n = len(train)
    y = np.stack([scenes[d]["y"] for d in train])
    center, scale = geom[:n].mean(axis=0), geom[:n].std(axis=0)
    scale[scale < 1e-8] = 1.0
    flat = x[:n].reshape(n * len(SPEEDS), -1)
    beta = logistic_fit(flat, y.ravel(), np.full(y.size, 1 / len(SPEEDS)))
    binary = expit(x[n:] @ beta)
    absolute = np.stack([ridge(x[:n, i], y[:, i]) for i in range(len(SPEEDS))])
    abs_preds = np.einsum("nsf,sf->ns", x[n:], absolute)
    gains = dict(absolute_ridge=abs_preds - abs_preds[:, :1])
    weights = {}
    for variant in VARIANTS:
        features = scaled_inputs(x, geom, center, scale, variant)
        w = np.stack([ridge(features[:n, i], y[:, i] - y[:, 0]) for i in range(1, len(SPEEDS))])
        gain = np.einsum("nsf,sf->ns", features[n:, 1:], w)
        gains[variant] = np.column_stack([np.zeros(len(test)), gain])
        weights[variant] = w.tolist()
    save(
        OUT / "models" / regime / f"s{seed}_f{fold}.json",
        dict(
            train=train,
            test=test,
            geometry_mean=center.tolist(),
            geometry_sd=scale.tolist(),
            logistic=beta.tolist(),
            absolute_ridge=absolute.tolist(),
            paired_heads=weights,
        ),
    )
    for j, d in enumerate(test):
        data = scenes[d]
        group = "loo" if regime == "loo42" else data["split"]
        tags = dict(regime=regime, evaluation=group, seed=seed, fold=fold, demo=d)
        cost = [p["cost"] for p in plans[n + j]]
        if cost != data["closing_ticks"]:
            raise ValueError(f"Physical and scheduled closing times disagree on scene {d}")
        slack = np.array([p["slack"] for p in plans[n + j]])
        absolute_gain = binary[j] - binary[j, 0]
        picks = dict(
            fixed_1=0,
            **{"fixed_1.25": len(SPEEDS) - 1},
            tracking_g=choose(slack >= 0, cost)[0],
            success_g=choose(absolute_gain >= 0, cost)[0],
            success_g_max=highest_gain(absolute_gain, cost),
        )
        for policy, diff in gains.items():
            picks[policy] = highest_gain(diff[j], cost)
        for policy, idx in picks.items():
            baseline, observed = map(int, (data["y"][0], data["y"][idx]))
            choices.append(
                dict(
                    **tags,
                    policy=policy,
                    speed=SPEEDS[idx],
                    success=observed,
                    nominal=baseline,
                    rescue=int(observed > baseline),
                    loss=int(observed < baseline),
                    recoverable=int(not baseline and data["y"].any()),
                    seconds=data["seconds"][idx],
                )
            )
        for i, speed in enumerate(SPEEDS):
            predictions.append(
                dict(
                    **tags,
                    speed=speed,
                    nominal=int(data["y"][0]),
                    actual=int(data["y"][i]),
                    gain=int(data["y"][i] - data["y"][0]),
                    predicted_ticks=cost[i],
                    tracking_slack_m=slack[i],
                    p_success=binary[j, i],
                    **{k: float(v[j, i]) for k, v in gains.items()},
                )
            )


def aggregate(choices):
    groups = defaultdict(list)
    for row in choices:
        groups[row["regime"], row["evaluation"], row["policy"]].append(row)
    summary = []
    for (regime, evaluation, policy), rows in groups.items():
        n = len(rows)
        ok = sum(r["success"] for r in rows)
        rescued, lost = (sum(r[key] for r in rows) for key in ("rescue", "loss"))
        delta = [r["success"] - r["nominal"] for r in rows]
        if regime.startswith("seed"):
            lookup = {(r["seed"], r["demo"]): r for r in rows}
            base = {k: dict(success=r["nominal"]) for k, r in lookup.items()}
            ci = crossed_success_interval(lookup, base, sorted({r["demo"] for r in rows}))
        elif evaluation != "loo":
            rng = np.random.default_rng(20261123)
            ci = 100 * np.quantile(rng.choice(delta, size=(10000, n)).mean(axis=1), [0.025, 0.975])
        else:
            ci = (None, None)
        summary.append(
            dict(
                regime=regime,
                evaluation=evaluation,
                policy=policy,
                trials=n,
                successes=ok,
                success_pct=100 * ok / n,
                rescues=rescued,
                losses=lost,
                net=rescued - lost,
                recoverable=sum(r["recoverable"] for r in rows),
                accelerated=sum(r["speed"] > 1 for r in rows),
                seconds_per_success=sum(r["seconds"] for r in rows) / ok if ok else None,
                delta_vs_nominal_pp=100 * np.mean(delta),
                low95_pp=ci[0],
                high95_pp=ci[1],
            )
        )
    return summary


def evaluate(protocol):
    scenes = load_scenes(protocol)
    train, extra = protocol["fit"], protocol["extra_train"]
    tests = protocol["repeat_test"] + protocol["new_test"]
    with ProcessPoolExecutor(max_workers=environment()) as pool:
        paths = list(pool.map(nominal_record, train))
    nominal = {}
    for d, path in zip(train, paths):
        with np.load(path) as record:
            nominal[d] = record["samples"], read(path.with_suffix(".json"))["success"]
    choices, predictions = [], []
    for d in train:
        fold_train = [other for other in train if other != d]
        fit_and_score(
            scenes,
            pooled_tracker(fold_train, nominal),
            fold_train,
            [d],
            "loo42",
            0,
            d,
            choices,
            predictions,
        )
    print("Completed 43 leave-one-scene-out folds", flush=True)
    pooled = pooled_tracker(train, nominal)
    for group, ids in [("pooled43", train), ("pooled63", train + extra)]:
        fit_and_score(scenes, pooled, ids, tests, group, 0, 0, choices, predictions)
    for budget in protocol["budgets"]:
        for seed in protocol["seeds"]:
            split = protocol["seed_splits"][str(seed)]
            ids = split["initial"] + split["additional"][:budget]
            history, limits, t = old.snapshot("joint8", seed, budget, PILOT / "fasal_horizons")
            model = Tracker("joint8", "eval", history, limits, t=t)
            model.width = confidence_multiplier(t, 0.05)
            fit_and_score(
                scenes, model, ids, tests, f"seed_plus{budget}", seed, 0, choices, predictions
            )
    summary = aggregate(choices)
    events = []
    for split in ("fit", "extra_train", "repeat_test", "new_test"):
        ids = protocol[split]
        y = np.stack([scenes[d]["y"] for d in ids])
        for i, s in enumerate(SPEEDS):
            events.append(
                dict(
                    split=split,
                    scenes=len(ids),
                    speed=s,
                    successes=int(y[:, i].sum()),
                    rescues=int(np.sum(y[:, i] > y[:, 0])),
                    losses=int(np.sum(y[:, i] < y[:, 0])),
                    recoverable_any=int(np.sum(y.max(axis=1) > y[:, 0])),
                )
            )
    for name, rows in [
        ("summary", summary),
        ("choices", choices),
        ("predictions", predictions),
        ("events", events),
    ]:
        write_table(OUT / f"{name}.csv", rows)
    from .drawer_gain_results import write_report

    write_report(summary, events)
    save(
        OUT / "complete.json",
        dict(
            scenes=len(scenes),
            new_full_approach_branches=4 * (len(extra) + len(protocol["new_test"])),
            new_nominal_references=sum(path.parent == OUT / "nominal" for path in paths),
            folds=43,
            model_fits=65,
            choices=len(choices),
            candidate_rows=len(predictions),
        ),
    )
    print("Paired-gain evaluation complete", flush=True)
