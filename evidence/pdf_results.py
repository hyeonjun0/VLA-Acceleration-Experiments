"""Recompute PDF pages 26, 27 and 30 from paired trials in the companion archive."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def peg_results(root):
    runs = json.loads((root / "peg_fine_reference/results.json").read_text())
    print("p26  peg insertion | settled / 24 | median peak force (N)")
    for factor in (1.0, 0.25, 0.125):
        arm = [r for r in runs if r["factor"] == factor]
        if len(arm) != 24 or {r["scene"] for r in arm} != set(range(24)):
            raise ValueError("Expected the same 24 peg scenes at each speed")
        print(
            f"{1 / factor:g}x  {sum(r['settled_success'] for r in arm)}/24  "
            f"{median(r['force_peak_N'] for r in arm):.6f}"
        )


def contact_results(root):
    pairs = defaultdict(dict)
    for path in (root / "grasp_timing").glob("*/*/*/summary.json"):
        r = json.loads(path.read_text())
        pairs[r["task"], r["seed"]][r["method"]] = r
    if len(pairs) != 4 or any(r.keys() != {"B0", "B3"} for r in pairs.values()):
        raise ValueError("Expected four paired B0/B3 trials")
    print("p27  grasp timing | successes / 4")
    for arm in ("B0", "B3"):
        print(f"{arm}  {sum(r[arm]['success'] for r in pairs.values())}/4")
    for (task, seed), r in sorted(pairs.items()):
        if r["B0"]["success"] and r["B3"]["success"]:
            saved = 1 - r["B3"]["simulated_seconds"] / r["B0"]["simulated_seconds"]
            print(f"{task}/{seed}  {saved:.1%} shorter")

    trials = read_csv(root / "closed_loop_v9/per_seed_results.csv")
    print("p27  closed loop | successes | violating scenes | successes without a violation")
    scenes = {(r["task"], r["seed"]) for r in trials}
    for arm in ("linear", "v7", "v9"):
        rows = [r for r in trials if r["kind"] == arm]
        if len(scenes) != 18 or len(rows) != 18 or {(r["task"], r["seed"]) for r in rows} != scenes:
            raise ValueError("Expected 18 paired scenes per method")
        success = {i for i, r in enumerate(rows) if r["success"] == "True"}
        violating = {i for i, r in enumerate(rows) if int(r["common_rule_violation_ticks"]) > 0}
        print(f"{arm}  {len(success)}/18  {len(violating)}  {len(success - violating)}")


def placement_row(label, rows, count, success="success", seconds="seconds"):
    if len(rows) != count or len({r["episode"] for r in rows}) != count:
        raise ValueError(f"Incorrect or duplicate episode cohort for {label}")
    n_success = sum(int(r[success]) for r in rows)
    print(f"{label:32} {n_success}/{count}  {mean(float(r[seconds]) for r in rows):.5f}")


def placement_results(root):
    placement = root / "placement"
    setting = json.loads((root.parent / "robocasa_fasal/frozen/setting.json").read_text())
    summaries = read_csv(placement / "drawer/summary.csv")
    keys = {r["setting"] for r in summaries if all(float(r[k]) == v for k, v in setting.items())}
    if len(keys) != 1:
        raise ValueError("Cannot identify the frozen drawer model setting")
    drawer = [r for r in read_csv(placement / "drawer/paired.csv") if r["setting"] in keys]
    print("p30  5 cm placement | successes / attempts | mean seconds per attempt")
    # The sweep reference is an earlier GP setting. The PDF fixed column uses the 1x trials.
    carry = read_csv(placement / "drawer_carry/paired.csv")
    fixed = [r for r in carry if r["split"] == "target" and r["policy"] == "fixed_100"]
    placement_row("drawer fixed", fixed, 501)
    placement_row("drawer FA-SAL", drawer, 501)
    validation = [r for r in drawer if r["split"] == "validation"]
    held_out = {r["episode"] for r in validation}
    placement_row("drawer validation fixed", [r for r in fixed if r["episode"] in held_out], 263)
    placement_row("drawer validation FA-SAL", validation, 263)

    for arm in ("sail_105", "robopace_105", "sail_110", "robopace_110"):
        rows = [r for r in carry if r["split"] == "target" and r["policy"] == arm]
        placement_row(f"drawer carry {arm}", rows, 501)
    carry_125 = read_csv(placement / "drawer_carry_125/paired.csv")
    for arm in ("sail_asm", "robopace_distance"):
        placement_row(f"drawer carry {arm} 1.25", carry_125, 501, arm + "_ok", arm + "_sec")

    for folder, arms in (
        ("cabinet", ("fixed", "drawer_gp")),
        (
            "cabinet_carry",
            ("sail_105", "robopace_105", "sail_110", "robopace_110", "sail_125", "robopace_125"),
        ),
        ("cabinet_grasp", ("sail_125", "robopace_125")),
    ):
        trials = read_csv(placement / folder / "paired.csv")
        for arm in arms:
            placement_row(f"{folder} {arm}", [r for r in trials if r["arm"] == arm], 86)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_data", type=Path, help="Extracted report_data directory")
    folder = parser.parse_args().report_data
    peg_results(folder)
    contact_results(folder)
    placement_results(folder)
