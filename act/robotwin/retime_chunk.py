"""Emit actuator setpoints from one recorded 14-D joint/gripper action chunk."""

import argparse
import csv
import sys

import numpy as np

from timebase import Clocks, trajectory_value


def samples(actions, source_hz, command_hz, physics_hz, speed):
    if not np.isfinite(speed) or speed <= 0 or source_hz <= 0:
        raise ValueError("Speed and source frequency must be positive")
    if (
        actions.ndim != 2
        or actions.shape[0] == 0
        or actions.shape[1] != 14
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Expected a finite [H, 14] joint and gripper action chunk")
    points = actions.tolist()
    clock = Clocks(command_hz, physics_hz)
    # Emit only scheduled updates inside the recorded chunk. Each target is
    # held by the controller until the next update or the next chunk arrives.
    duration = (len(points) - 1) / (source_hz * speed)
    for tick in range(int(np.floor(duration * physics_hz)) + 1):
        _, update = clock.events(tick)
        if update:
            seconds = tick / physics_hz
            yield [tick, seconds, *trajectory_value(points, seconds * speed, source_hz)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunk", help="NumPy .npy file containing absolute joint/gripper goals")
    parser.add_argument("--command-hz", type=float, default=30)
    parser.add_argument("--source-hz", type=float, default=30)
    parser.add_argument("--physics-hz", type=int, default=250)
    parser.add_argument("--speed", type=float, default=1)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["physics_tick", "sim_seconds", *[f"goal_{i}" for i in range(14)]])
    writer.writerows(
        samples(
            np.load(args.chunk, allow_pickle=False),
            args.source_hz,
            args.command_hz,
            args.physics_hz,
            args.speed,
        )
    )
