"""Recalculate the headline metrics from an archived evidence directory."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(root, setting_path):
    """Print the metrics under the original denominators for each task."""
    speed_data = root / "speedtuning_fasal"
    if not speed_data.exists():
        speed_data = root / "meeting"  # Layout of the original evaluation archive.
    print("RoboCasa 5 cm placement | successes / attempts | simulated s / attempt")
    setting = json.loads(setting_path.read_text())
    for row in read_csv(root / "report/drawer_gp.csv"):
        if all(float(row[key]) == value for key, value in setting.items()):
            print(
                f"drawer {row['split']:12} {row['success']}/{row['n']}  {float(row['mean_seconds']):.5f}"
            )
    for row in read_csv(root / "report/cabinet_gp.csv"):
        print(
            f"cabinet {row['arm']:12} {row['success']}/{row['n']}  {float(row['mean_seconds']):.5f}"
        )

    print(
        "\nPeg insertion | successes / attempts | simulated s / success | violating scenes / ticks"
    )
    for domain in ("nominal", "ood"):
        rows = read_csv(speed_data / f"peg_{domain}.csv")
        arms = defaultdict(dict)
        for row in rows:
            seed = row["seed"]
            results = arms[row["arm"]]
            if seed in results:
                raise ValueError(f"Duplicate scene {seed}")
            results[seed] = row
        if (
            len(arms) != 2
            or "phase" not in arms
            or any(results.keys() != arms["phase"].keys() for results in arms.values())
        ):
            raise ValueError(f"Unpaired peg results in {domain}")
        for arm, results in arms.items():
            outcomes = results.values()
            success = sum(int(r["ok"]) for r in outcomes)
            seconds = sum(float(r["sec"]) for r in outcomes)
            bad = sum(int(r["bad"]) for r in outcomes)
            ticks = sum(int(r["bad_ticks"]) for r in outcomes)
            cost = f"{seconds / success:.3f}" if success else "n/a"
            print(f"{domain:8} {arm:16} {success}/{len(results)}  {cost}  {bad}/{ticks}")

    print("\nCube handoff | safe and retained / attempts | simulated s / safe retained transfer")
    by_method = defaultdict(list)
    for row in read_csv(speed_data / "cube_blocks.csv"):
        by_method[row["method"]].append(row)
    for arm, blocks in by_method.items():
        count = sum(int(r["safe_retained"]) for r in blocks)
        attempts = sum(int(r["attempts"]) for r in blocks)
        seconds = sum(int(r["ticks"]) for r in blocks) / 50
        cost = f"{seconds / count:.2f}" if count else "n/a"
        print(f"{arm:12} {count}/{attempts}  {cost}")

    print("\nShelf and stack | successes / attempts | simulated s / success | violating scenes")
    shelf = json.loads((speed_data / "shelf_reference.json").read_text())
    stack = json.loads((speed_data / "shelf_and_stack.json").read_text())["stack"]["metrics"]
    for task, metrics in (("shelf", shelf), ("stack", stack)):
        for arm in ("fixed", "speedtuning", "fa_speed", "fa_lowrisk"):
            r = metrics[arm]
            print(
                f"{task:8} {arm:14} {r['success']}/{r['n']}  {r['sim_s_per_success']:.3f}  {r['violations']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=ROOT,
        help="Input directory containing report/ and speedtuning_fasal/",
    )
    parser.add_argument("--setting", type=Path, help="Frozen RoboCasa drawer setting JSON")
    args = parser.parse_args()
    main(
        args.evidence_dir,
        args.setting or args.evidence_dir.parent / "robocasa_fasal/frozen/setting.json",
    )
