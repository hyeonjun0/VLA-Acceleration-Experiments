"""Fit small pose-conditioned speed schedules on paired completed development rollouts."""

import json
from pathlib import Path

import numpy as np
from sim_tasks import sample_insertion_pose
from evaluate_peg_speed_policies import pose_features
from analyze_paired_peg_trials import load

root = Path(__file__).resolve().parent
programs = {}
for path in ("shortlist.json", "refine2.json"):
    programs.update(json.loads((root / path).read_text()))
programs = {
    k: v
    for k, v in programs.items()
    if v.get("split_by_speed") and any(w[2] == "q" for w in v["windows"])
}
names = list(programs)
X = []
times = []
failed = []
bad = []
stops = []
for cohort, n in [("screen", 80), ("refine", 240)]:
    folder = root / cohort / "nominal"
    seeds = sorted(int(f.stem) for f in (folder / "phase").glob("*.json"))
    assert len(seeds) == n
    for seed in seeds:
        row = [load(folder, seed, key) for key in names]
        initial = [r["initial"] for r in row]
        assert len(set(initial)) == 1
        poses = sample_insertion_pose(np.random.RandomState(seed))
        X.append(pose_features(np.stack(poses)))
        times.append([r["sec"] for r in row])
        failed.append([1 - r["ok"] for r in row])
        bad.append([r["bad"] for r in row])
        stops.append([r["stop"] for r in row])
X = np.array(X)
res = {}
for weight, depth in ((5.0, 1), (8.0, 2), (5.0, 2)):
    cost = np.array(times) + weight * np.array(failed) + 10 * np.array(bad) + 15 * np.array(stops)

    def fit(idx, remaining):
        totals = cost[idx].sum(axis=0)
        leaf = {"leaf": names[int(np.argmin(totals))]}
        if remaining == 0:
            return leaf
        best = totals.min() - 2.5
        split = None
        for feature in range(X.shape[1]):
            vals = X[idx, feature]
            for t in np.quantile(vals, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]):
                left = idx[vals <= t]
                right = idx[vals > t]
                if min(len(left), len(right)) < 40:
                    continue
                loss = cost[left].sum(axis=0).min() + cost[right].sum(axis=0).min()
                if loss < best:
                    split = feature, float(t), left, right
                    best = loss
        if split is None:
            return leaf
        feat, t, left, right = split
        return dict(
            feature=feat,
            threshold=t,
            left=fit(left, remaining - 1),
            right=fit(right, remaining - 1),
        )

    tree = fit(np.arange(len(X)), depth)

    def leaves(node):
        if "leaf" in node:
            return {node["leaf"]}
        return leaves(node["left"]) | leaves(node["right"])

    res[f"pose_depth{depth}_w{weight:g}"] = dict(
        wide=True,
        wide_before=0,
        split_by_speed=True,
        tree=tree,
        programs={name: programs[name] for name in sorted(leaves(tree))},
    )
    print(weight, depth, tree)
(root / "pose_validation.json").write_text(json.dumps(res, indent=2))
