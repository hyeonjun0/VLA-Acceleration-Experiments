"""Check paired states, speed constraints, outcomes and paired bootstrap intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(folder, seed, arm):
    fn = folder / arm / f"{seed}.json"
    d = json.loads(fn.read_text())
    assert d["seed"] == seed and d["domain"] == folder.name and d["first_lift"]
    assert sum(t["ticks"] for t in d["trace"]) == d["ticks"]
    assert d["success"] == ("4" in d["events"])
    veto = intervened = changed = accelerated = 0
    if arm != "phase":
        for t in d["trace"]:
            candidates = t["candidates"]
            capped = [r for r in candidates if r <= t["cap"]]
            allowed = [r for r, b in zip(candidates, t["lower"]) if r <= t["cap"] and b >= 0.0]
            assert len(allowed) == t["allowed"] and t["rate"] == max(allowed)
            veto += t["rate"] < max(capped)
            intervened += t["rate"] < max(candidates)
            changed += t["rate"] != t["proposed"]
            accelerated += t["rate"] > t["proposed"]
    stop = d.get("rejected")
    if stop:
        assert all(v > stop["cap"] or b < 0 for v, b in zip(stop["candidates"], stop["lower"]))
    ticks = d["ticks"]
    return dict(
        seed=seed,
        initial=d["initial"],
        physical=d["physical"],
        policy=d["model_id"][0],
        ok=int(d["success"]),
        bad=int(d["violating_ticks"] > 0),
        bad_ticks=d["violating_ticks"],
        sec=ticks / 50,
        first=d["events"].get("4", ticks) / 50,
        stop=int(bool(stop)),
        veto=veto,
        changed=changed,
        accelerated=accelerated,
        decisions=len(d["trace"]),
        below_max=intervened,
        stage=max(map(int, d["events"])),
    )


def metrics(x):
    def col(k):
        return np.array([r[k] for r in x])

    ok = col("ok")
    bad = col("bad")
    sec = col("sec")
    first = col("first")
    return dict(
        n=len(x),
        success=int(ok.sum()),
        violation=int(bad.sum()),
        violation_ticks=int(col("bad_ticks").sum()),
        sec_per_success=sec.sum() / ok.sum() if ok.sum() else None,
        first_per_success=first.sum() / ok.sum() if ok.sum() else None,
        sec_per_attempt=sec.mean(),
        successful_no_violation=int(sum(ok * (1 - bad))),
        stops=int(col("stop").sum()),
        veto=int(col("veto").sum()),
        changed=int(col("changed").sum()),
        accelerated=int(col("accelerated").sum()),
        decisions=int(col("decisions").sum()),
    )


def compare(base, exp, bootstrap=0):
    out = metrics(exp)
    assert len(base) == len(exp)
    for a, b in zip(base, exp):
        assert all(a[k] == b[k] for k in ("initial", "physical", "policy", "seed"))
    a = np.array([[r[k] for k in ("ok", "bad", "sec", "first")] for r in base])
    b = np.array([[r[k] for k in ("ok", "bad", "sec", "first")] for r in exp])
    delta = b - a
    out.update(
        gain=int(sum(delta[:, 0] > 0)),
        loss=int(sum(delta[:, 0] < 0)),
        success_pp=100 * delta[:, 0].mean(),
        violation_pp=100 * delta[:, 1].mean(),
    )
    if bootstrap:

        def effects(x, y):
            return np.column_stack(
                (
                    100 * (y[:, 0] - x[:, 0]) / len(exp),
                    100 * (y[:, 1] - x[:, 1]) / len(exp),
                    y[:, 2] / y[:, 0] - x[:, 2] / x[:, 0],
                    y[:, 3] / y[:, 0] - x[:, 3] / x[:, 0],
                )
            )

        rng = np.random.default_rng(120122)
        chunks = []
        for _ in range(bootstrap // 250):
            idx = rng.integers(len(base), size=(250, len(base)))
            chunks.append(effects(a[idx].sum(axis=1), b[idx].sum(axis=1)))
        vals = np.concatenate(chunks)
        out["paired_ci95"] = dict(
            zip(
                ("success_pp", "violation_pp", "sec_per_success", "first_per_success"),
                np.percentile(vals, [2.5, 97.5], axis=0).T.tolist(),
            )
        )
        out["mean_deltas"] = effects(a.sum(axis=0)[None, :], b.sum(axis=0)[None, :])[0].tolist()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort")
    parser.add_argument("domain")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    folder = ROOT / args.cohort / args.domain
    names = sorted(int(p.stem) for p in (folder / "phase").glob("*.json"))[: args.n]
    assert len(names) == args.n and names == list(range(names[0], names[0] + args.n))
    base = [load(folder, s, "phase") for s in names]
    assert len({r["initial"] for r in base}) == len(base)
    summary = {"phase": metrics(base)}
    allrows = [{"arm": "phase", **r} for r in base]
    for arm in args.arms or sorted(p.name for p in folder.iterdir() if p.is_dir()):
        if arm == "phase":
            continue
        x = [load(folder, s, arm) for s in names]
        summary[arm] = compare(base, x, 10000 if args.bootstrap else 0)
        if args.save:
            allrows.extend({"arm": arm, **r} for r in x)
    for arm, row in summary.items():
        print(
            arm,
            row["success"],
            row["violation"],
            round(row["sec_per_success"], 3) if row["sec_per_success"] else None,
            round(row["first_per_success"], 3) if row["first_per_success"] else None,
            row["stops"],
            row["veto"],
        )
    if args.save:
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (folder / "paired.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
            writer.writeheader()
            writer.writerows(allrows)
