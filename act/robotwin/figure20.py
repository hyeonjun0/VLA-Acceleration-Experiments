"""Rebuild figure 20's per-task counts from the matched archived RoboTwin trials."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

COLUMNS = ("previous_30", "30", "10", "15", "16.7", "60")


def counts(folder):
    pairs = defaultdict(dict)
    for path in (folder / "previous_30.jsonl", folder / "current_k8.jsonl"):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if path.name == "previous_30.jsonl":
                    if row["control_hz"] != 30:
                        raise ValueError("Unexpected reference frequency")
                    condition = "previous_30"
                else:
                    if row["K_cmd"] != 8:
                        raise ValueError("Expected eight commands per chunk")
                    condition = f"{row['f_cmd']:g}"
                key = (row["task"], row["seed"])
                if condition in pairs[key] or condition not in COLUMNS:
                    raise ValueError(f"Unexpected or duplicate condition for {key}")
                pairs[key][condition] = row
    if len(pairs) != 150:
        raise ValueError(f"Expected 150 scene pairs, found {len(pairs)}")
    tasks = defaultdict(list)
    for (task, seed), rows in pairs.items():
        if rows.keys() != set(COLUMNS) or len({r["initial_hash"] for r in rows.values()}) != 1:
            raise ValueError(f"Unmatched conditions for {task}, seed {seed}")
        tasks[task].append(rows)
    result = {}
    for task, scenes in tasks.items():
        if len(scenes) != 3:
            raise ValueError(f"Expected three paired seeds for {task}")
        result[task] = {k: sum(scene[k]["success"] for scene in scenes) for k in COLUMNS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory with previous_30.jsonl and current_k8.jsonl"
    )
    parser.add_argument(
        "--all-tasks", action="store_true", help="Also show tasks with equal 15 and 30 Hz counts"
    )
    args = parser.parse_args()
    results = counts(args.folder)
    writer = csv.writer(sys.stdout)
    writer.writerow(["task", *COLUMNS])
    for task, row in sorted(
        results.items(), key=lambda item: (item[1]["30"] - item[1]["15"], item[0])
    ):
        if args.all_tasks or row["30"] != row["15"]:
            writer.writerow([task, *(row[k] for k in COLUMNS)])
    writer.writerow(["All 50 tasks", *(sum(row[k] for row in results.values()) for k in COLUMNS)])


if __name__ == "__main__":
    main()
