# =============================================================================
# Module: robust_scheduling.drawer_broad_screen
# Purpose: Preserve the finite force family while checking known failure axes first
# =============================================================================
import copy
import numpy as np

from audit import write_json
from collect import gate
from drawer_load_aware_retiming import (
    initial_problem,
    extend,
    bounds_for,
    scenario_catalog,
    scenario_tick,
)


def scenario_order():
    """
    Prioritize vertical-force counterexamples without changing the force family.

    Parameters:
        None.
    Returns:
        A permutation containing each of the same 65 catalog identities exactly once.
    """
    first = [15, 45, 0]
    return first + [index for index in range(65) if index not in first]


def verify_fast(seed, durations, cal, method, out):
    """
    Independently replay a plan and screen all 65 fixed-coordinate force histories.

    Parameters:
        seed: Drawer reset identity.
        durations: Selected positive integer command holds.
        cal: Frozen calibration.
        method: Force-set model.
        out: Unique leaf evidence directory.
    Returns:
        Native task result and finite-scenario pass or counterexample.
    """
    model, prediction, info, commands, native, node = initial_problem(seed, [])
    evidence = []
    # Reconstruct oracle observations from independent native execution.
    for control, duration in zip(commands, durations):
        candidates, failure, _ = extend(
            model, prediction, info, node, control, [int(duration)], cal, method, [], evidence
        )
        if failure or len(candidates) != 1:
            raise RuntimeError("Independent native/force replay disagreed: %s" % failure)
        node = candidates[0]
    success = bool(gate("drawer", model, node["data"], np.array([0.45, 0.03]))[0])
    arrays = {key: np.asarray([row[key] for row in evidence]) for key in evidence[0]}
    arrays["durations"] = np.asarray(durations)
    np.savez_compressed(out / "trace.npz", **arrays)
    result = dict(
        seed=seed,
        method=method,
        seconds=node["cost"] * 0.002,
        physical_success=success,
        actual_wrench_coverage=1.0,
        mode_seconds=(np.asarray(node["mode_counts"]) * 0.002).tolist(),
        final_opening_m=float(node["data"].qpos[model.joint("drawer_slide").qposadr[0]]),
    )
    # Counterexamples return catalog identifiers for constraint generation in the next search.
    _, prediction, info, _, _, root = initial_problem(seed, [0])
    boxes = np.asarray([bounds_for(cal, method, mode) for mode in arrays["mode"]])
    catalog = scenario_catalog()
    order = scenario_order()
    result["scenario_order"] = order
    for tested, scenario_id in enumerate(order, 1):
        spec = catalog[scenario_id]
        state = copy.copy(root["scenarios"][0])
        for tick, control in enumerate(arrays["control"]):
            failure = scenario_tick(
                prediction, state, info, control, boxes[tick], int(arrays["mode"][tick]), spec, cal
            )
            if failure:
                result.update(
                    pass_screen=False,
                    scenario_id=scenario_id,
                    tick=tick,
                    mode=int(arrays["mode"][tick]),
                    scenarios_tested=tested,
                    **failure,
                )
                write_json(out / "verification.json", result)
                return result
    result.update(pass_screen=success, scenarios_tested=65)
    write_json(out / "verification.json", result)
    return result
