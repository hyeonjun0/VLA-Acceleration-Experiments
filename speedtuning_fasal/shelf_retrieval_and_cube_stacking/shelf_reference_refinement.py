"""Active reference coverage and a validation-locked shelf routing policy."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import time
import numpy as np
from rejection_retest import (
    PREVIOUS,
    OUTPUT as OLD,
    SHELF_SEEDS,
    FIXED,
    SCALES,
    RainbowSpeedPolicy,
    Shelf,
    episode,
    features,
    layouts,
    logrow,
    restore,
    save,
    screen,
    torch,
)
from speed_refinement import OUT as PARENT, KINDS, METHODS, metrics, physical_summary
from shelf_task import SPEEDS
from trajectory import PROFILES, predict_rollouts

OUT = PARENT / "shelf_reference"
SHARDS = 8
CANDIDATES = np.array(
    [FIXED, [0.4, 0.28, 0.4, 0.28], [0.4, 0.28, 0.28, 0.28], [0.4, 0.28, 0.28, 0.40]]
)
INDICES = [int(np.flatnonzero(np.all(PROFILES == p, axis=1))[0]) for p in CANDIDATES]
# 0 keeps previous policy. 1 uses the screened reference. Other candidates
# permit a quicker grasp only above an additional nonnegative slack threshold.
BUFFERS = [None, None, 0.0, 0.003, 0.006, 0.009, 0.012]
SIZES = {"validation": 48, "test": 96}


def train(seed):
    from shelf_task import HOLD_SECONDS

    folder = OUT / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "model.json").exists():
        return
    models = restore(OLD / "shelf" / f"seed_{seed}" / "refined_model.json")
    scene = Shelf()
    log = []
    for i in range(48):
        candidates = layouts(640000 + seed * 100 + i, 12)
        subset = INDICES if i % 4 == 3 else INDICES[:1]
        winner = None
        for c in candidates:
            paths = predict_rollouts(models, c, t=42 + i, scales=SCALES["fa_speed"])
            for j in subset:
                if paths.margins[j].min() < 0:
                    continue
                gain = paths.information_score[j]
                if winner is None or gain > winner[0]:
                    winner = (float(gain), c, paths.speeds[j], float(paths.margins[j].min()))
        if winner is None:
            log.append(dict(status="no_certified_trajectory"))
            continue
        gain, c, plan, slack = winner
        stages = []
        r = episode(
            scene,
            c,
            models,
            "extra_active",
            i,
            "planned",
            stages,
            None,
            planned_speeds=plan,
            update=True,
            observe_after_success=True,
        )
        log.append(
            dict(
                r,
                layout=c.tolist(),
                speeds=list(plan),
                selection_information=gain,
                selection_slack_m=slack,
                extra_observation_s=HOLD_SECONDS * r["success"],
            )
        )
    save(folder / "extra_active.json", log)
    save(folder / "model.json", [dict(x=m.x, y=m.y, gp=m.params) for m in models])


def proposals(c, models, old_models, q, kind):
    old, _ = screen(old_models, c, 40, kind, [0.28], 1, None, q)[0]
    paths = predict_rollouts(models, c, t=89, scales=SCALES[kind])
    slack = paths.margins.min(axis=1)
    # A fallback must pass the newly fitted model, too.
    eligible = np.flatnonzero((slack >= 0) & (paths.speeds[:, 1] <= 0.28))
    fallback = None
    if len(eligible):
        times = paths.nominal_motion_s
        near = eligible[times[eligible] <= times[eligible].min() + 0.1]
        scores = q[np.arange(4), np.searchsorted(SPEEDS, paths.speeds[near])].sum(axis=1)
        fallback = paths.speeds[near[np.lexsort((times[near], -scores))[0]]]
    ref = CANDIDATES[0] if slack[INDICES[0]] >= 0 else fallback
    choices = [old, ref]
    for buffer in BUFFERS[2:]:
        good = [j for j in INDICES[1:] if slack[j] >= buffer]
        if not good:
            choices.append(ref)
            continue
        # Empirical speed-time estimates from development favor a slower extraction
        # over maximum speed when both pass; use Q within the same extraction tier.
        tier = min(paths.speeds[j, 3] for j in good)
        good = [j for j in good if paths.speeds[j, 3] == tier]
        scores = q[np.arange(4), np.searchsorted(SPEEDS, paths.speeds[good])].sum(axis=1)
        choices.append(paths.speeds[good[int(np.argmax(scores))]])
    return choices


def worker(seed, split, shard):
    folder = OUT / f"seed_{seed}"
    dest = folder / f"{split}_{shard}.jsonl"
    done = (
        {json.loads(l)["case"] for l in dest.read_text().splitlines()} if dest.exists() else set()
    )
    models = restore(folder / "model.json")
    prev = restore(OLD / "shelf" / f"seed_{seed}" / "refined_model.json")
    pol = RainbowSpeedPolicy.load(PREVIOUS / f"seed_{seed}" / "rainbow.pt", device="cpu")
    scene = Shelf()
    coords = layouts((720000 if split == "validation" else 760000) + seed, SIZES[split])
    if split == "test":
        rules = json.loads((OUT / "selection.json").read_text())["chosen"]
    for i in range(shard, len(coords), SHARDS):
        if i in done:
            continue
        c = coords[i]
        with torch.inference_mode():
            q = pol.network(torch.from_numpy(np.stack([features(c, k) for k in range(4)]))).numpy()
        selected = {"fixed": FIXED, "speedtuning": SPEEDS[q.argmax(axis=1)]}
        for kind in KINDS:
            choices = proposals(c, models, prev, q, kind)
            selected["prior_" + kind] = choices[0]
            if split == "test":
                selected[kind] = choices[rules[kind]]
            else:
                selected.update({f"{kind}_{j}": p for j, p in enumerate(choices)})
        cache = {}
        results = {}
        for method, profile in selected.items():
            if profile is None:
                r = dict(
                    status="no_certified_trajectory",
                    success=0,
                    elapsed_s=0.0,
                    clean=0,
                    retained=0,
                    violated=0,
                )
            else:
                key = tuple(profile)
                if key not in cache:
                    phases = []
                    ep = episode(
                        scene, c, [], split, i, "planned", phases, None, planned_speeds=profile
                    )
                    cache[key] = physical_summary("shelf", dict(ep, phases=phases))
                r = cache[key]
            results[method] = dict(r, speeds=None if profile is None else list(profile))
        logrow(dest, dict(seed=seed, case=i, layout=list(c), methods=results))


def rows(split):
    out = []
    for seed in SHELF_SEEDS:
        items = [
            json.loads(l)
            for f in (OUT / f"seed_{seed}").glob(f"{split}_*.jsonl")
            for l in f.read_text().splitlines()
        ]
        assert sorted(r["case"] for r in items) == list(range(SIZES[split]))
        out.extend(sorted(items, key=lambda r: r["case"]))
    return out


def choose():
    data = rows("validation")
    chosen = {}
    scores = {}
    for kind in KINDS:
        candidates = []
        for j in range(len(BUFFERS)):
            name = f"{kind}_{j}"
            m = metrics([r["methods"][name] for r in data])
            scores[name] = m
            gaps = []
            bad = []
            for s in SHELF_SEEDS:
                rs = [r["methods"] for r in data if r["seed"] == s]
                gaps.append(
                    max(
                        sum(r[k]["success"] - r[name]["success"] for r in rs)
                        for k in ("fixed", "prior_" + kind, "speedtuning")
                    )
                )
                bad.append(
                    max(
                        sum(r[name]["violated"] - r[k]["violated"] for r in rs)
                        for k in ("fixed", "prior_" + kind, "speedtuning")
                    )
                )
            candidates.append(
                (
                    (
                        max(gaps),
                        sum(gaps),
                        max(bad),
                        m["sim_s_per_clean_success"] or float("inf"),
                        j,
                    ),
                    j,
                )
            )
        chosen[kind] = min(candidates)[1]
    save(OUT / "selection.json", dict(chosen=chosen, slack_buffers=BUFFERS, validation=scores))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save(
        OUT / "design.json",
        dict(
            extra_active_rounds=48,
            active_pool_size=12,
            validation_cases_per_seed=48,
            test_cases_per_seed=96,
            validation_seed_base=720000,
            test_seed_base=760000,
            slack_buffers_m=BUFFERS,
            order="worst per-seed success deficit vs fixed/prior/baseline, total deficit, worst excess violations, seconds per clean success",
        ),
    )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=24, mp_context=get_context("fork")) as pool:
        save(OUT / "status.json", dict(stage="active", updated=time.time()))
        for f in [pool.submit(train, s) for s in SHELF_SEEDS]:
            f.result()
        for split in SIZES:
            save(OUT / "status.json", dict(stage=split, updated=time.time()))
            for f in [pool.submit(worker, s, split, j) for s in SHELF_SEEDS for j in range(SHARDS)]:
                f.result()
            if split == "validation":
                choose()
    data = rows("test")
    result = {m: metrics([r["methods"][m] for r in data]) for m in METHODS}
    save(OUT / "summary.json", result)
    save(OUT / "status.json", dict(stage="finished", updated=time.time()))


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        save(OUT / "status.json", dict(stage="error", error=repr(e)))
        raise
