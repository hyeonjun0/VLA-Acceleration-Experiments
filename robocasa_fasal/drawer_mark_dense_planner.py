"""Compiled search for the original eight-command carry objective on a finer rate grid."""

import numpy as np
from numba import njit

from .drawer_pilot import CONTROL_MS


@njit(cache=True)
def rate_slope(coef, slip_scaled, velocity_scaled, lost, remaining):
    return (
        coef[6]
        + coef[8] * slip_scaled
        + coef[9] * velocity_scaled
        + coef[10] * lost
        + coef[11] * remaining
    )


@njit
def search(
    frame,
    tick,
    slip,
    velocity,
    boundary,
    length,
    lost,
    period,
    rates,
    f,
    g,
    depth,
    cost,
    path,
    best,
    best_cost,
):
    if cost > best_cost:
        return best_cost
    if depth == len(path) or frame == boundary:
        for j in range(depth, len(path)):
            path[j] = rates[0]
        if cost == best_cost:
            for j in range(len(path)):
                if path[j] > best[j]:
                    return best_cost
                if path[j] < best[j]:
                    break
        best[:] = path
        return cost
    if cost == best_cost:
        for j in range(depth):
            if path[j] > best[j]:
                return best_cost
            if path[j] < best[j]:
                break
    displacement = min(slip / 0.02, 4.0)
    drift = min(4.0, max(-4.0, velocity / 0.1))
    remaining = min(4.0, (boundary - frame) / 4000.0)
    progress = frame / (100.0 * length)
    g_slope = rate_slope(g, displacement, drift, lost, remaining)
    f_slope = rate_slope(f, displacement, drift, lost, remaining)
    f_offset = (
        f[0] + f[1] * displacement + f[2] * drift + f[3] * lost + f[4] * progress + f[5] * remaining
    )
    deadline = (tick * CONTROL_MS // period + 1) * period
    hold = (deadline + CONTROL_MS - 1) // CONTROL_MS - tick
    for i in range(len(rates) - 1, -1, -1):
        rate = rates[i]
        a = (rate - rates[0]) / 25.0
        # The shared state term cancels in logit(rate) minus logit(1x).
        if i and a * (g_slope + a * g[7]) < 0.0:
            continue
        duration = min(hold, (boundary - frame + rate - 1) // rate)
        advance = min(boundary - frame, rate * duration)
        next_cost = cost + rates[-1] * duration - advance
        if next_cost > best_cost:
            continue
        change = f_offset + a * (f_slope + a * f[7])
        next_slip = max(0.0, slip + duration * change)
        path[depth] = rate
        best_cost = search(
            frame + advance,
            tick + duration,
            next_slip,
            (next_slip - slip) / (0.05 * duration),
            boundary,
            length,
            lost,
            period,
            rates,
            f,
            g,
            depth + 1,
            next_cost,
            path,
            best,
            best_cost,
        )
    return best_cost


# The disk cache cannot reliably reload the compiled recursive search.
@njit
def exact_plan(
    frame, tick, slip, velocity, boundary, length, grasped, period, rates, f, g, horizon
):
    path = np.empty(horizon, dtype=np.int64)
    best = np.full(horizon, rates[0], dtype=np.int64)
    search(
        frame,
        tick,
        slip,
        velocity,
        boundary,
        length,
        1.0 - grasped,
        period,
        rates,
        f,
        g,
        0,
        0,
        path,
        best,
        np.iinfo(np.int64).max,
    )
    return best
