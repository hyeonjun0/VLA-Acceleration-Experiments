"""Time-limited commands on the shelf task, including its original dwells and hold."""

from dataclasses import dataclass

import numpy as np

from shelf_scene import DT, FRONT, HAND_Y, LIFT, OFFSET, SHELF_Z, START
from shelf_task import HOLD_STEPS, hold_sample_margin, hold_window_margin, phase_result


@dataclass
class Segment:
    end_x: float
    end_z: float
    dwell_ticks: int


def segment(depth, stage):
    goals = [(depth - 0.070, 0.0, 0.0), (depth, 0.0, 0.85), (depth, LIFT, 0.15), (START, LIFT, 2.0)]
    x, z, seconds = goals[stage]
    return Segment(x, z, round(seconds / DT))


def motion_ticks(remaining, speed):
    # Snap floating-point residue at an exact tick boundary.
    return np.ceil(np.maximum(0.0, remaining / (speed * DT) - 1e-9)).astype(int)


class Phase:
    def __init__(self, scene, stage, hold_scale_m):
        self.scene = scene
        self.stage = stage
        self.goal = segment(scene.depth, stage)
        self.dwell = 0
        self.held = 0
        self.samples = []
        self.hold_scale_m = hold_scale_m
        self.ended = False
        self.status = "running"

    def remaining(self):
        return np.hypot(
            self.goal.end_x - self.scene.target_x, self.goal.end_z - self.scene.target_z
        )

    def state(self):
        s = self.scene
        if self.stage == 0:
            return float(s.d.xpos[s.palm, 0] + OFFSET[0] - s.target_x)
        return float(s.d.xpos[s.can, 1] - (HAND_Y + OFFSET[1]))

    def command(self, speed, ticks, record=None):
        """Execute at most ticks substeps, stopping at a phase boundary or task termination."""
        s = self.scene
        goal = self.goal
        dx, dz = goal.end_x - s.target_x, goal.end_z - s.target_z
        x0, z0 = s.target_x, s.target_z
        distance = np.hypot(dx, dz)
        travel = int(motion_ticks(distance, speed))
        count = min(ticks, travel + goal.dwell_ticks - self.dwell)
        if self.ended or count <= 0:
            raise ValueError("A command requires time remaining in the current phase")
        min_height = np.inf
        start = s.elapsed
        for tick in range(1, count + 1):
            if tick <= travel:
                fraction = min(1.0, tick * speed * DT / distance)
                s.target_x, s.target_z = x0 + dx * fraction, z0 + dz * fraction
                if tick == travel:
                    s.target_x, s.target_z = goal.end_x, goal.end_z
            else:
                self.dwell += 1
            close = self.stage >= 2 or (self.stage == 1 and self.dwell > round(0.20 / DT))
            s.step(s.reference(s.target_x, s.target_z), float(close))
            extent, contacts = s.metrics()
            center = s.d.xpos[s.can]
            min_height = min(
                min_height, center[2] - (SHELF_Z + (0.072 if self.stage == 3 else 0.0))
            )
            if self.stage == 3 and min_height >= 0:
                adr = s.m.joint("object_free_joint").dofadr[0]
                sample = hold_sample_margin(
                    center, extent, contacts, s.d.qvel[adr : adr + 6], self.hold_scale_m
                )
                self.samples.append(sample)
                self.held = self.held + 1 if sample >= 0 else 0
            if record is not None:
                record(s, self.stage, contacts)
            if min_height < 0 or self.held >= HOLD_STEPS:
                break
        self.ended = (
            min_height < 0
            or self.held >= HOLD_STEPS
            or (tick >= travel and self.dwell == goal.dwell_ticks)
        )
        margin = min_height
        if self.ended:
            hold = hold_window_margin(self.samples, self.hold_scale_m) if self.stage == 3 else None
            self.status, margin = phase_result(
                self.stage, min_height, center[2], contacts, hold, self.hold_scale_m
            )
        return s.elapsed - start, float(margin)
