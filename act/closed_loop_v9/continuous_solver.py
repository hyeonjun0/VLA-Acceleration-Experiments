"""Continuous duration search with explicit nominal/warm-start feasible anchors."""

import math, time
from scipy.optimize import minimize_scalar


def optimize_duration(evaluate, h_min, h_max, previous=None, max_evaluations=24, tolerance=1e-4):
    if not 0 < h_min <= h_max:
        raise ValueError("Invalid continuous bounds")
    started = time.perf_counter()
    cache = {}
    trials = []
    solver_messages = []

    def sample(h):
        h = None if h is None else float(h)
        if h in cache:
            return cache[h]
        r = dict(evaluate(h), h=h)
        r["feasible"] = bool(math.isfinite(r["margin"]) and r["margin"] >= -1e-9)
        cache[h] = r
        trials.append(r)
        return r

    if sample(h_min)["feasible"]:
        termination = "fastest_bound_feasible"
    else:
        anchors = sorted(
            set(
                [h_min, h_max, min(h_max, max(h_min, 0.05))]
                + ([] if previous is None else [min(h_max, max(h_min, previous))])
            )
        )
        for h in anchors:
            sample(h)
        feasible = [r for r in trials if r["feasible"]]
        if feasible:
            # Refine a known feasible duration; never discard it on iteration limits.
            hi = min(r["h"] for r in feasible)
            lo = h_min
            for _ in range(max_evaluations):
                if hi - lo < tolerance:
                    break
                mid = (lo + hi) / 2
                if sample(mid)["feasible"]:
                    hi = mid
                else:
                    lo = mid
            termination = "feasible_anchor_refined"
        else:

            def objective(h):
                r = sample(h)
                v = max(0.0, -r["margin"]) if math.isfinite(r["margin"]) else 1e6
                return v  # First find feasibility; select fastest among verified candidates below.

            # Contact makes feasibility nonmonotone. Search both sides of native h.
            pivot = min(h_max, max(h_min, 0.05))
            intervals = [(h_min, pivot), (pivot, h_max)]
            for lo, hi in intervals:
                if hi - lo <= tolerance:
                    continue
                result = minimize_scalar(
                    objective,
                    bounds=(lo, hi),
                    method="bounded",
                    options={"xatol": tolerance, "maxiter": max(6, max_evaluations // 2)},
                )
                solver_messages.append(str(result.message))
            termination = "continuous_bracket_search"
    feasible = [r for r in trials if r["h"] is not None and r["feasible"]]
    # Binary contact availability creates flat infeasible plateaus and isolated
    # feasible intervals. Bounded scalar minimization alone can miss them.
    # Coverage points are search probes, not allowed duration quantization.
    if not feasible:
        coverage = [h_min + (h_max - h_min) * i / 32 for i in range(33)]
        for h in coverage:
            sample(h)
        feasible = [r for r in trials if r["h"] is not None and r["feasible"]]
        if feasible:
            hi = min(r["h"] for r in feasible)
            lo = max((r["h"] for r in trials if r["h"] is not None and r["h"] < hi), default=h_min)
            for _ in range(max_evaluations):
                if hi - lo < tolerance:
                    break
                mid = (lo + hi) / 2
                if sample(mid)["feasible"]:
                    hi = mid
                else:
                    lo = mid
            termination = "coverage_feasible_interval_refined"
            feasible = [r for r in trials if r["h"] is not None and r["feasible"]]
    selected = min(feasible, key=lambda r: r["h"]) if feasible else None
    if selected is None:
        held = sample(None)
        if held["feasible"]:
            selected = held
            termination = "verified_current_target_hold"
        else:
            termination = "no_feasible_schedule_found_in_search"
    return dict(
        h=None if selected is None else selected["h"],
        hold=selected is not None and selected["h"] is None,
        feasible=selected is not None,
        termination=termination,
        trials=trials,
        seconds=time.perf_counter() - started,
        solver_messages=solver_messages,
        scope="Continuous local search with feasible anchors; not a global infeasibility proof.",
    )
