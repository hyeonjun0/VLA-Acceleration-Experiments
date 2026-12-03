"""Finite current-chunk shooting; no future policy, episode path or success oracle."""

import time
import numpy as np
from continuous_solver import optimize_duration


def entry_acceleration_jump(decision):
    travel = [t for t in decision["trials"] if t["h"] is not None]
    if not travel or any(set(t.get("violations", {})) != {"joint_acceleration"} for t in travel):
        return False
    nominal = [a for a in decision["preview_audit"] if a["factor"] == 1.0 and a["h"] is not None]
    return len(nominal) == len(travel) and all(
        a["end_tick"] == decision["tick"] + 1 for a in nominal
    )


def entry_dynamic_jump(decision):
    first = {
        a["h"]
        for a in decision["preview_audit"]
        if a["factor"] == 1.0 and a["h"] is not None and a["end_tick"] == decision["tick"] + 1
    }
    return any(
        t["h"] in first and {"joint_acceleration", "joint_velocity"} & set(t.get("violations", {}))
        for t in decision["trials"]
        if t["h"] is not None
    )


def _plan_current_chunk(plant, speed, previous=None):
    started = time.perf_counter()
    root = plant.snapshot()
    original = plant.m.geom_friction.copy()
    ids = list(set(plant.sensor.hand_geoms + plant.sensor.target_geoms))
    remaining = root["live"]["deadline"] - root["live"]["tick"]
    horizon = min(100, remaining)  # at most 0.2 s, strictly before next inference
    cache = {}
    audits = []
    if horizon <= 0:
        raise ValueError("New policy chunk required")

    def evaluate(h):
        worst = float("inf")
        bad = {}
        nominal = None
        try:
            for factor in [1.0, 0.8, 1.2]:
                plant.restore(root)
                plant.m.geom_friction[:] = original
                plant.m.geom_friction[ids] = original[ids] * factor
                result = plant.window(h, horizon, record=False, interrupt=False, enforce=True)
                if factor == 1.0:
                    nominal = result["states"]
                audits.append(
                    dict(
                        h=h,
                        factor=factor,
                        chunk_id=result["chunk_id"],
                        max_source_index=result["max_source_index"],
                        available_length=len(root["live"]["chunk"]),
                        end_tick=result["end_tick"],
                        deadline=root["live"]["deadline"],
                    )
                )
                if (
                    result["chunk_id"] != root["live"]["chunk_id"]
                    or result["end_tick"] > root["live"]["deadline"]
                ):
                    raise RuntimeError("Preview escaped current chunk")
                worst = min(worst, result["margin"])
                for key, value in result["margins"].items():
                    bad[key] = min(bad.get(key, float("inf")), value)
                if len(result["states"]) != horizon and result["margin"] >= -1e-9:
                    worst = -1.0
                    bad["current_chunk_exhausted"] = -1.0
                if worst < -1e-9:
                    break
                # The committed action continues to the next causal replan.
                # An unexecuted mandatory hold can break a valid moving contact;
                # it is not a justified terminal condition for these tasks.
            cache[h] = nominal
            return dict(margin=worst, violations={k: float(v) for k, v in bad.items() if v < -1e-9})
        finally:
            plant.m.geom_friction[:] = original
            plant.restore(root)

    decision = optimize_duration(evaluate, 0.05 / speed, 0.2, previous, max_evaluations=8)
    decision.update(
        tick=root["live"]["tick"],
        chunk_id=root["live"]["chunk_id"],
        phase=root["live"]["phase"],
        deadline_tick=root["live"]["deadline"],
        prediction_ticks=horizon,
        mode=plant.contact_modes.mode,
        preview_audit=audits,
        seconds=time.perf_counter() - started,
        scope="Only current chunk; local finite-friction check; no artificial held-target tail and no recursive feasibility or full-task completion guarantee",
    )
    states = cache.get(decision["h"]) if decision["feasible"] else None
    return decision, states


def plan_current_chunk(plant, speed, previous=None):
    began = time.perf_counter()
    original = plant.snapshot()
    decision, states = _plan_current_chunk(plant, speed, previous)
    at_entry = (
        plant.live["phase"] <= 1e-10 and plant.live["si"] == -1 and not plant.live["entry_bridge"]
    )
    if at_entry and (not decision["feasible"] or decision["hold"]) and entry_dynamic_jump(decision):
        plant.enable_entry_bridge()
        bridged, predicted = _plan_current_chunk(plant, speed, previous)
        accepted = bridged["feasible"] and not bridged["hold"]
        note = dict(
            attempted=True,
            accepted=bool(accepted),
            source="previously applied controller target to current chunk action 0",
            unbridged_termination=decision["termination"],
            unbridged_trials=decision["trials"],
        )
        if accepted:
            bridged["boundary_bridge"] = note
            bridged["preview_audit"] = decision["preview_audit"] + bridged["preview_audit"]
            bridged["seconds"] = time.perf_counter() - began
            return bridged, predicted
        plant.restore(original)
        decision["boundary_bridge"] = note
        decision["preview_audit"] += bridged["preview_audit"]
        decision["seconds"] = time.perf_counter() - began
    return decision, states
