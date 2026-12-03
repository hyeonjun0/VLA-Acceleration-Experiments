"""Count safe transfers still held in the left hand at the end of the paired episode."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ARMS = ("baseline", "fast", "clean")
SEEDS = range(57101, 57106)
BLOCK_SIZE = 128


def score_block(path):
    by_scene = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method in ARMS:
                scene = by_scene[int(row["seed"])]
                if method in scene:
                    raise ValueError(f"Duplicate {method} in {path}")
                scene[method] = row
    if len(by_scene) != BLOCK_SIZE:
        raise ValueError(f"Incomplete block: {path}")
    counts = {arm: [0, 0] for arm in ARMS}
    for scene in by_scene.values():
        if (
            set(scene) != set(ARMS)
            or len(
                {(r["initial"], r["checkpoint"], r["mass"], r["friction"]) for r in scene.values()}
            )
            != 1
        ):
            raise ValueError(f"Unmatched scene: {path}")
        for arm, row in scene.items():
            counts[arm][0] += int(row["ticks"])
            counts[arm][1] += int(
                bool(int(row["clean"]) and int(row["retained"]) and not int(row["error"]))
            )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_root", type=Path, help="Parent of the pick_and_place directory")
    parser.add_argument(
        "--blocks",
        type=int,
        default=43,
        help="First 43 paired blocks per seed for the presentation",
    )
    parser.add_argument("--budget", type=int, default=20000)
    parser.add_argument("--domain", default="nominal")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["training_seed", "block", "method", "attempts", "ticks", "safe_retained"])
    for seed in SEEDS:
        for block in range(args.blocks):
            counts = score_block(
                args.paired_root
                / "pick_and_place"
                / str(seed)
                / str(args.budget)
                / args.domain
                / f"{block:04d}.csv"
            )
            for arm, (ticks, keep) in counts.items():
                writer.writerow([seed, block, arm, BLOCK_SIZE, ticks, keep])


if __name__ == "__main__":
    main()
