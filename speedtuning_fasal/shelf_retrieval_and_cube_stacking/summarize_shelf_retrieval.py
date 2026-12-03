"""Aggregate matched scene outcomes without assigning a completion time to failures."""

import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from shelf_speed_policy import DEFAULT_SCALES


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(out, baseline, *, scales=DEFAULT_SCALES):
    runs = read(out / "episodes.csv")
    phases = read(out / "phases.csv")
    traces = read(out / "traces.csv")
    methods = ["fixed", "one_step", "fa_sal"]
    labels = ["Fixed", "1-step", "FA-SAL"]
    colors = ["#526778", "#BD652C", "#087F74"]
    if any(r["method"] == "random_data" for r in runs):
        methods.append("random_data")
        labels.append("Random data")
        colors.append("#356BB0")
    if any(r["method"] == "fixed_profile" for r in runs):
        methods.insert(1, "fixed_profile")
        labels.insert(1, "Fixed profile")
        colors.insert(1, "#765CA7")
    sets = {
        m: {int(r["case"]): r for r in runs if r["split"] == "test" and r["method"] == m}
        for m in methods
    }
    result = {
        "fa_sal_query_unit": "four-phase speed trajectory",
        "fixed_speed_mps": baseline,
        "safety_scales": asdict(scales),
        "methods": {},
        "paired": {},
        "training": {},
    }
    for split in ("seed", "active", "random"):
        sample = [r for r in runs if r["split"] == split]
        executed = sum(float(r["elapsed_s"]) > 0 for r in sample)
        successes = sum(r["success"] == "1" for r in sample)
        result["training"][split] = dict(
            outcomes=dict(Counter(r["status"] for r in sample)),
            attempted_layouts=len(sample),
            executed_trajectories=executed,
            unexecuted=len(sample) - executed,
            successes=successes,
            unsuccessful_executions=executed - successes,
            success_rate_executed=successes / executed if executed else None,
            success_rate_per_opportunity=successes / len(sample) if sample else None,
            observed_phase_points=sum(r["split"] == split for r in phases),
            speed_counts=dict(Counter(r["speed"] for r in phases if r["split"] == split)),
        )
    for m in methods:
        sample = list(sets[m].values())
        ok = [r for r in sample if r["success"] == "1"]
        interval = binomtest(len(ok), len(sample)).proportion_ci()
        result["methods"][m] = dict(
            total=len(sample),
            task_successes=len(ok),
            success_rate=len(ok) / len(sample),
            unexecuted=sum(float(r["elapsed_s"]) == 0 for r in sample),
            status_counts=dict(Counter(r["status"] for r in sample)),
            success_ci95=list(interval),
            mean_success_s=np.mean([float(r["elapsed_s"]) for r in ok]) if ok else None,
        )
    milestones = []
    for method in methods:
        for case, episode in sets[method].items():
            crossing = next(
                (
                    float(t["time_s"])
                    for t in traces
                    if t["method"] == method
                    and int(t["case"]) == case
                    and t["stage_id"] == "3"
                    and float(t["can_far_x"]) < 0.40
                    and int(t["contacts"]) > 0
                    and float(t["can_z"]) > 1.072
                ),
                None,
            )
            milestones.append(
                dict(
                    method=method,
                    case=case,
                    first_full_exit_s=crossing,
                    safe_hold_complete_s=episode["elapsed_s"]
                    if episode["success"] == "1"
                    else None,
                    status=episode["status"],
                )
            )
        times = [
            m["first_full_exit_s"]
            for m in milestones
            if m["method"] == method and m["first_full_exit_s"] is not None
        ]
        result["methods"][method]["full_exits"] = len(times)
        result["methods"][method]["mean_first_full_exit_s"] = (
            float(np.mean(times)) if times else None
        )
    with (out / "milestones.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=milestones[0])
        w.writeheader()
        w.writerows(milestones)
    for other in [name for name in methods if name != "fa_sal"]:
        ids = [
            i
            for i, r in sets["fa_sal"].items()
            if r["success"] == "1" and sets[other][i]["success"] == "1"
        ]
        reference = [float(sets[other][i]["elapsed_s"]) for i in ids]
        fa = [float(sets["fa_sal"][i]["elapsed_s"]) for i in ids]
        pairs = [
            (r["success"] == "1", sets[other][i]["success"] == "1")
            for i, r in sets["fa_sal"].items()
        ]
        gains = pairs.count((True, False))
        losses = pairs.count((False, True))
        # Simultaneous one-sided exact bounds for the two discordant probabilities.
        n = len(pairs)
        lower_gain = (
            binomtest(gains, n, alternative="greater").proportion_ci(confidence_level=0.975).low
        )
        upper_loss = (
            binomtest(losses, n, alternative="less").proportion_ci(confidence_level=0.975).high
        )
        result["paired"][other] = dict(
            assigned_pairs=n,
            fa_only_success=gains,
            other_only_success=losses,
            success_rate_difference=(gains - losses) / n,
            success_difference_lower95=lower_gain - upper_loss,
            n=len(ids),
            ids=ids,
            ref_s=np.mean(reference) if ids else None,
            fa_s=np.mean(fa) if ids else None,
            reduction_pct=100 * (1 - np.mean(fa) / np.mean(reference)) if ids else None,
        )
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), layout="constrained")
    a, b, c, d = axes.flat
    for j, m in enumerate(methods):
        ok = result["methods"][m]["task_successes"]
        a.bar(j, ok, color=colors[j], width=0.55)
        a.text(j, ok + 0.35, f"{ok}/20", ha="center", fontsize=10)
        sample = sets[m]
        x = [i for i, r in sample.items() if r["success"] == "1"]
        b.scatter(
            x,
            [float(sample[i]["elapsed_s"]) for i in x],
            s=22,
            color=colors[j],
            alpha=0.80,
            label=labels[j],
        )
        # Case zero is fixed in advance, including episodes that end early.
        t = [r for r in traces if r["method"] == m and r["case"] == "0"]
        sec = [float(r["time_s"]) for r in t]
        c.plot(sec, [float(r["can_far_x"]) * 100 for r in t], color=colors[j], label=labels[j])
        d.plot(sec, [float(r["can_z"]) * 100 for r in t], color=colors[j])
    a.set(
        xticks=range(len(methods)),
        xticklabels=labels,
        ylim=(0, 22),
        ylabel="Number of layouts",
        title="Completed retrievals across 20 paired layouts",
    )
    b.set(
        xlabel="Held-out layout",
        ylabel="Completion time (s)",
        title="Time for successful retrievals",
    )
    b.legend(frameon=False, ncol=3, fontsize=8)
    c.axhline(40, ls="--", lw=1, color="black", label="Shelf opening")
    c.set(
        xlabel="Simulation time (s)",
        ylabel="Far edge of can, x (cm)",
        title="Layout 0 · can extraction",
    )
    c.legend(frameon=False, fontsize=8)
    d.set(
        xlabel="Simulation time (s)",
        ylabel="Height of can centre (cm)",
        title="Layout 0 · lift and hold",
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(out / "comparison.png", dpi=165)
    plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)
