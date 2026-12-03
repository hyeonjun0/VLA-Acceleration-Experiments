"""Bounded early policy refresh; deadlines remain on the original command clock."""

import math
from causality import command_tick


def next_deadline(tick, K, hz):
    period = max(1, int(math.floor(tick * hz / (500 * K))) + 1)
    while command_tick(period * K, hz) <= tick:
        period += 1
    return command_tick(period * K, hz)


def refresh_allowed(tick, last_inference_tick, deadline, used_deadlines, hz):
    # One request per original K-command period, never a same-state retry loop.
    return (
        tick - last_inference_tick >= math.ceil(500 / hz)
        and deadline not in used_deadlines
        and tick < deadline
    )
