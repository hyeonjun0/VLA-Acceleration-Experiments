"""Train the native SpeedTuning actor with the study's task, speed grid and seed."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["peg", "cube"])
    parser.add_argument(
        "speedtuning", type=Path, help="Checkout of the pinned SpeedTuning revision"
    )
    parser.add_argument("--seed", type=int, help="Cube training seed (57101 through 57105)")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    if args.task == "peg":
        if args.seed not in (None, 120101):
            parser.error("The recorded peg training seed is 120101")
        folder = here / "bimanual_peg_insertion"
        output = folder / "insertion.pt"
        options = [
            "--config",
            "scripted-insertion",
            "--task",
            "insertion",
            "--seed",
            "120101",
            "--speed-values",
            "0.5,0.75,1,1.25,1.5,2",
            "--memory-size",
            "1000000",
        ]
    else:
        seed = args.seed if args.seed is not None else 57101
        if seed not in range(57101, 57106):
            parser.error("Cube training uses seeds 57101–57105")
        folder = here / "bimanual_cube_handoff" / "training" / "pick_and_place" / str(seed)
        output = folder / "model.pt"
        options = [
            "--config",
            "scripted-pick-and-place",
            "--task",
            "pick_and_place",
            "--seed",
            str(seed),
            "--speed-values",
            "1,1.5,2,2.5,3",
            "--memory-size",
            "110000",
            "--randomize-object-pose",
        ]
    if output.exists():
        parser.error(f"Completed checkpoint already exists: {output}")
    folder.mkdir(parents=True, exist_ok=True)
    trainer = args.speedtuning.resolve() / "scripts/train_speed_policy.py"
    subprocess.run(
        [
            sys.executable,
            str(trainer),
            *options,
            "--device",
            "cpu",
            "--decisions",
            "100000",
            "--checkpoint-interval",
            "10000",
            "--output",
            str(output),
            "--report",
            str(folder / "training.json"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
