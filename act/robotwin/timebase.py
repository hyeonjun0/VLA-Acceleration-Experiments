"""Separate a policy's trajectory clock from its setpoint-update clock.

Dataset metadata supplies a nominal 30 fps trajectory grid. That is a declared
timebase assumption, not proof of the original simulator's physical timing.
Physics remains 250 Hz and inference occurs every 1 simulated second.
"""

from fractions import Fraction
import math


class Clocks:
    def __init__(self, control_hz, physics_hz=250, replan_seconds=1):
        self.control_hz = Fraction(str(control_hz))
        self.physics_hz = Fraction(str(physics_hz))
        if not 0 < self.control_hz <= self.physics_hz:
            raise ValueError("Invalid update frequency")
        period = Fraction(str(replan_seconds)) * self.physics_hz
        if period.denominator != 1 or period < 1:
            raise ValueError("Replanning interval must be whole physics ticks")
        self.replan_ticks = int(period)
        self.update_index = 0
        self.next_update_tick = 0
        self.previous_tick = -1

    def events(self, tick):
        if tick != self.previous_tick + 1:
            raise ValueError("Process each physics tick once in increasing order")
        self.previous_tick = tick
        update = tick == self.next_update_tick
        if update:
            self.update_index += 1
            self.next_update_tick = math.floor(
                self.update_index * self.physics_hz / self.control_hz
            )
        return tick % self.replan_ticks == 0, update


def trajectory_value(actions, elapsed_seconds, source_hz=30):
    """Linearly sample the SAME 14-D trajectory at elapsed physical time.

    action[0] is t=0; action[i] is t=i/source_hz. All coordinates, including
    continuous gripper commands, use the same interpolation convention.
    The caller holds this sampled target until its next control update.
    Never extrapolate, speed up, or stretch a trajectory to fit a control rate.
    """
    if not actions or source_hz <= 0 or not math.isfinite(float(elapsed_seconds)):
        raise ValueError("Invalid trajectory or timebase")
    n = len(actions)
    if any(len(row) != 14 or not all(math.isfinite(float(v)) for v in row) for row in actions):
        raise ValueError("Expected finite 14-D actions")
    t = float(elapsed_seconds) * source_hz
    if t < 0 or t > n - 1 + 1e-9:
        raise ValueError("Requested time outside predicted trajectory")
    t = min(t, n - 1)
    left = math.floor(t)
    right = min(left + 1, n - 1)
    weight = t - left
    return [
        (1 - weight) * float(a) + weight * float(b) for a, b in zip(actions[left], actions[right])
    ]
