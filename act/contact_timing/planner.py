"""Integer receding-horizon beam search; explicit infeasibility, no unsafe fallback."""

from collections import Counter
import time
import numpy as np


def violations(rows, cal, transition, force, physical=True, operating_caps=True):
    bad = Counter()
    qrange = np.asarray(cal["joint_ranges"])
    for r in rows:
        if physical:
            if np.any(
                (r["arm_q"] < qrange[:, 0] - cal["position_tolerance"])
                | (r["arm_q"] > qrange[:, 1] + cal["position_tolerance"])
            ):
                bad["joint_position"] += 1
            if operating_caps and np.any(abs(r["arm_v"]) > cal["velocity_caps"]):
                bad["joint_velocity"] += 1
            if operating_caps and np.any(abs(r["arm_a"]) > cal["acceleration_caps"]):
                bad["joint_acceleration"] += 1
            if np.any(abs(r["actuator"]) > np.array(cal["torque_caps"]) + 1e-6):
                bad["actuator_torque"] += 1
            if operating_caps and r["speed"] > cal["v_free"]:
                bad["free_speed"] += 1
        if transition and not r["force_required"] and not r["release_phase"]:
            distance = max(
                0.0, r["distance"] - cal["approach_margin"] - r["speed"] * cal["latency_s"]
            )
            cap = min(
                cal["v_free"] if operating_caps else np.inf,
                np.sqrt(cal["v_touch"] ** 2 + 2 * cal["braking_accel"] * distance),
            )
            if r["speed"] > cap + 1e-6:
                bad["approach_or_touch_speed"] += 1
        if force:
            if r["force_required"]:
                if not np.all(r["finger_usable"] & r["pair_associated"]):
                    bad["force_unobservable_or_wrong_pair"] += 1
                if np.any(r["finger_lo"] < cal["fmin"]):
                    bad["force_lower"] += 1
                if np.any(r["finger_hi"] > cal["fmax"]):
                    bad["force_upper"] += 1
            if r["establish_age"] > cal["establish_timeout_ticks"]:
                bad["establishment_timeout"] += 1
    return bad


def protected(replay, index):
    if index == len(replay.actions) - 1:
        return True
    return index > 0 and any(
        not np.array_equal(replay.actions[index][k], replay.actions[index - 1][k])
        for k in ["action.gripper_close", "action.control_mode"]
    )


def beam_search(
    replay,
    index,
    transition=True,
    force=True,
    horizon=2,
    width=2,
    scenarios=(0.8, 1.0, 1.2),
    physical=True,
    operating_caps=True,
):
    began = time.perf_counter()
    root = replay.snapshot()
    rejects = Counter()
    expanded = 0
    # Do not inspect targets beyond the currently available original 16-step chunk.
    horizon = min(horizon, len(replay.actions) - index, 16 - index % 16)
    nodes = [dict(state=root, holds=[], cost=0)]
    original = replay.original_friction
    try:
        for depth in range(horizon):
            children = []
            j = index + depth
            options = [25, 38, 50] if protected(replay, j) else [13, 25, 38, 50]
            for node in nodes:
                for hold in options:
                    replay.restore(node["state"])
                    replay.m.geom_friction[:] = original
                    rows = replay.command(j, hold, predict=True)
                    bad = violations(rows, replay.cal, transition, force, physical, operating_caps)
                    expanded += 1
                    if bad:
                        rejects.update(bad)
                        continue
                    children.append(
                        dict(
                            state=replay.snapshot(),
                            holds=node["holds"] + [hold],
                            cost=node["cost"] + hold,
                        )
                    )
            nodes = sorted(children, key=lambda x: (x["cost"], x["holds"]))[:width]
            if not nodes:
                break
        chosen = None
        # The retained nominal paths must also satisfy the declared finite friction scenarios.
        for node in nodes:
            feasible = True
            for factor in scenarios:
                if factor == 1.0:
                    continue
                replay.restore(root)
                replay.m.geom_friction[:] = original
                ids = list(set(replay.hand_geoms + replay.target_geoms))
                replay.m.geom_friction[ids] = original[ids] * factor
                for depth, hold in enumerate(node["holds"]):
                    rows = replay.command(index + depth, hold, predict=True)
                    expanded += 1
                    bad = violations(rows, replay.cal, transition, force, physical, operating_caps)
                    if bad:
                        rejects.update({"scenario_" + k: v for k, v in bad.items()})
                        feasible = False
                        break
                if not feasible:
                    break
            if feasible:
                chosen = node
                break
        return dict(
            hold=chosen["holds"][0] if chosen else None,
            planned_holds=chosen["holds"] if chosen else [],
            rejected_tick_reasons=dict(rejects),
            expanded=expanded,
            planning_seconds=time.perf_counter() - began,
            status="feasible_sampled_scenarios" if chosen else "infeasible_in_search",
        )
    finally:
        replay.m.geom_friction[:] = original
        replay.restore(root)
