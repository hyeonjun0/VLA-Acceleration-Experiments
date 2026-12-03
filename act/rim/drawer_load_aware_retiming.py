# =============================================================================
# Module: robust_scheduling.drawer_load_aware_retiming
# Purpose: Search drawer holds with contact-load bounds and propagated force constraints
# =============================================================================
import argparse
import copy
import hashlib
import itertools
import json
import time
from collections import Counter

import mujoco
import numpy as np

from audit import reset, source, write_json
from drawer_oracle_retiming import BASE, layout, mode_codes, oracle, state_metrics
from collect import gate

SCALE = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
METHODS = ("global", "contact_binary", "load_split", "load_level")
MODE_NAMES = ("N", "L", "H", "R")


def calibrate_load():
    """
    Freeze the low-load threshold using calibration sensors only.

    Parameters:
        None.
    Returns:
        Original calibration extended with a sensor-derived load threshold.
    """
    cal = json.loads((BASE / "drawer_oracle_retiming1/calibration.json").read_text())
    data = np.load(BASE / "eef_wrench_sets1/drawer_seed30009.npz")
    _, modes = mode_codes(
        data["body_external"], data["wrench"], cal["threshold_N_equivalent_per_2ms"]
    )
    # The percentile rule is fixed before reading either evaluation trajectory.
    magnitude = np.linalg.norm(data["estimated_wrench"] * SCALE, axis=1)
    threshold = 1.2 * float(np.quantile(magnitude[modes == 1], 0.95))
    broad = np.asarray(cal["bounds"]["global_box"])
    cap = threshold / SCALE
    low = np.array([np.maximum(broad[0], -cap), np.minimum(broad[1], cap)])
    cal.update(
        load_threshold_N_equivalent=threshold,
        load_scale=SCALE.tolist(),
        load_threshold_rule="1.2 times calibration stable sensor-norm 95th percentile",
        load_threshold_samples=int(np.sum(modes == 1)),
    )
    cal["bounds"]["low_load"] = low.tolist()
    cal["bounds"]["high_load"] = broad.tolist()
    cal["load_selection"] = (
        "Privileged current nominal wrench norm selects L/H; fixed across scenarios. "
        "H and R retain the original global fallback. L is its intersection with "
        "component projections of the oracle low-load ball, not a force guarantee."
    )
    return cal


def classify(signature, wrench, tick, signature_prev, wrench_prev, last_event, cal):
    """
    Update causal contact-event memory and the nominal load class.

    Parameters:
        signature: Current external body pairs.
        wrench: Current nominal hand-frame wrench.
        tick: Absolute candidate physics tick.
        signature_prev: Previous external body pairs.
        wrench_prev: Previous nominal wrench.
        last_event: Most recent contact change or large force increment.
        cal: Frozen calibration.
    Returns:
        Four-state mode and updated event tick.
    """
    # Transition memory has priority over the sustained load-level split.
    jump = np.linalg.norm((wrench - wrench_prev) * SCALE)
    if signature != signature_prev or jump > cal["threshold_N_equivalent_per_2ms"]:
        last_event = tick
    if not signature:
        return 0, last_event
    if tick - last_event < cal["window_ticks"]:
        return 3, last_event
    high_flag = np.linalg.norm(wrench * SCALE) > cal["load_threshold_N_equivalent"]
    return (2 if high_flag else 1), last_event


def bounds_for(cal, method, mode):
    """
    Select fixed wrench sets for a nominal candidate mode.

    Parameters:
        cal: Frozen numerical calibration.
        method: Global, previous stable split, or new load-level split.
        mode: N/L/H/R integer code.
    Returns:
        Two by six lower and upper component bounds.
    """
    if method == "global":
        return np.asarray(cal["bounds"]["global_box"])
    if mode == 0:
        return np.zeros((2, 6))
    if method == "load_split" and mode in (1, 2):
        return np.asarray(cal["bounds"]["load_split"])
    if method == "load_level" and mode == 1:
        return np.asarray(cal["bounds"]["low_load"])
    return np.asarray(cal["bounds"]["global_box"])


def scenario_catalog():
    """
    Enumerate the unchanged finite disturbance family.

    Parameters:
        None.
    Returns:
        Thirteen wrench coordinates crossed with five finger directions.
    """
    axes = np.vstack([np.zeros((1, 6)), np.eye(6), -np.eye(6)])
    fingers = np.vstack([np.zeros((1, 2)), list(itertools.product((-1.0, 1.0), repeat=2))])
    return [(axis, finger) for axis in axes for finger in fingers]


def scenario_tick(model, state, info, control, box, mode, spec, cal):
    """
    Advance one contact-free branch with a single Jacobian-transpose disturbance.

    Parameters:
        model: Contact-disabled independent model.
        state: Mutable scenario integration state.
        info: Robot indices and hand origin.
        control: Frozen absolute command.
        box: Selected wrench bounds.
        mode: Nominal oracle mode.
        spec: Fixed normalized wrench and finger coordinates.
        cal: Original joint and finger limits.
    Returns:
        Violation details or None; state advances only after a valid pre-step check.
    """
    # Clear applied forces before computing the current hand Jacobian.
    state.ctrl[:] = control
    state.qfrc_applied[:] = 0
    mujoco.mj_forward(model, state)
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros_like(jac_pos)
    mujoco.mj_jacBody(model, state, jac_pos, jac_rot, info["hand"])
    rotation = state.xmat[info["hand"]].reshape(3, 3)
    jacobian = np.vstack(
        [rotation.T @ jac_pos[:, info["dofs"]], rotation.T @ jac_rot[:, info["dofs"]]]
    )
    # Neither the optimizer nor the native contact solver chooses this external force.
    axis, finger = spec
    force = box.mean(axis=0) + (box[1] - box[0]) * 0.5 * axis
    state.qfrc_applied[info["dofs"]] = jacobian.T @ force
    if mode:
        state.qfrc_applied[info["fingers"]] = finger * cal["finger_bound"]
    mujoco.mj_forward(model, state)
    flags, velocity, acceleration = state_metrics(model, state, info, cal["limits"])
    if any(flags.values()):
        return dict(
            stage="pre", flags=flags, velocity_ratio=velocity, acceleration_ratio=acceleration
        )
    # Preserve native integration and inspect the endpoint under the last applied force.
    mujoco.mj_step(model, state)
    mujoco.mj_forward(model, state)
    flags, velocity, acceleration = state_metrics(model, state, info, cal["limits"])
    if any(warning.number for warning in state.warning) or not np.isfinite(state.qpos).all():
        raise RuntimeError("Scenario physics warning or nonfinite state")
    if any(flags.values()):
        return dict(
            stage="post", flags=flags, velocity_ratio=velocity, acceleration_ratio=acceleration
        )
    return None


def copy_node(node):
    """
    Isolate every mutable integration state at a beam fork.

    Parameters:
        node: Native state, scenario states and detector history.
    Returns:
        Independent node preserving solver warm starts and prefix history.
    """
    result = dict(node)
    result["data"] = copy.copy(node["data"])
    # Equivalent histories share work within one node, never between distinct beam nodes.
    copies = {id(state): copy.copy(state) for state in node["scenarios"]}
    result["scenarios"] = [copies[id(state)] for state in node["scenarios"]]
    result["wrench_prev"] = node["wrench_prev"].copy()
    result["durations"] = list(node["durations"])
    result["mode_counts"] = list(node["mode_counts"])
    return result


def initial_problem(seed, active_ids):
    """
    Reset native physics once and copy it into independent disturbance states.

    Parameters:
        seed: Archived evaluation identity.
        active_ids: Scenario identifiers carried inside search.
    Returns:
        Native model, contact-free model, layout, commands, native holds and root node.
    """
    *_, commands, archived, scene = source("drawer", seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    initial = reset("drawer", model, seed)
    prediction = copy.copy(model)
    prediction.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    # Copy the settled contact-enabled state; do not perform a second free-space settling.
    info = layout(model)
    native = np.diff(np.r_[np.rint(commands[:, 0] / 0.002).astype(int), 9000])
    node = dict(
        data=initial,
        scenarios=[copy.copy(initial)] * len(active_ids),
        durations=[],
        cost=0,
        tracking=0.0,
        signature_prev=(),
        wrench_prev=np.zeros(6),
        last_event=-1000000,
        mode_counts=[0, 0, 0, 0],
    )
    return model, prediction, info, commands[:, -8:], native, node


def extend(model, prediction, info, node, control, holds, cal, method, active_ids, evidence=None):
    """
    Propagate shared hold prefixes while enforcing all active disturbance constraints.

    Parameters:
        model: Native contact-enabled model.
        prediction: Independent contact-disabled model.
        info: Robot layout.
        node: Prefix with independently propagated native and scenario states.
        control: Next frozen absolute target.
        holds: Positive admissible integer durations.
        cal: Frozen calibration.
        method: Force-set model.
        active_ids: Scenario catalog indices enforced inside the search.
        evidence: Optional list receiving authoritative per-tick nominal observations.
    Returns:
        Feasible duration branches, first rejected prefix detail and executed step count.
    """
    branch = copy_node(node)
    catalog = scenario_catalog()
    candidates = []
    branch["data"].ctrl[:] = control
    # A longer hold shares every earlier integration tick with its shorter alternatives.
    for local_tick in range(1, max(holds) + 1):
        tick = node["cost"] + local_tick - 1
        state = branch["data"]
        mujoco.mj_forward(model, state)
        flags, vr, ar = state_metrics(model, state, info, cal["limits"])
        if any(flags.values()):
            return (
                candidates,
                dict(
                    reason="physical",
                    tick=tick,
                    flags=flags,
                    velocity_ratio=vr,
                    acceleration_ratio=ar,
                ),
                local_tick - 1,
            )
        signature, wrench, unexpected = oracle(model, state, info)
        if unexpected:
            raise RuntimeError("Unexpected non-EEF external contact")
        # Classify this candidate, never another trajectory's absolute timestamps.
        mode, event = classify(
            signature,
            wrench,
            tick,
            branch["signature_prev"],
            branch["wrench_prev"],
            branch["last_event"],
            cal,
        )
        box = bounds_for(cal, method, mode)
        if np.any(wrench < box[0] - 1e-7) or np.any(wrench > box[1] + 1e-7):
            return (
                candidates,
                dict(
                    reason="force_coverage",
                    tick=tick,
                    mode=mode,
                    wrench=wrench.tolist(),
                    box=box.tolist(),
                ),
                local_tick - 1,
            )
        if evidence is not None:
            evidence.append(
                dict(
                    control=control.copy(),
                    wrench=wrench.copy(),
                    mode=mode,
                    opening=float(state.qpos[model.joint("drawer_slide").qposadr[0]]),
                )
            )
        # R constraints are checked here, before any branch can enter the next beam.
        groups = {}
        for idx_scenario, scenario_id in enumerate(active_ids):
            axis, finger = catalog[scenario_id]
            force = box.mean(axis=0) + (box[1] - box[0]) * 0.5 * axis
            key = (
                id(branch["scenarios"][idx_scenario]),
                tuple(force),
                tuple(finger) if mode else (),
            )
            groups.setdefault(key, []).append((idx_scenario, scenario_id))
        # Only exactly identical histories and applied forces share a simulation.
        states_next = list(branch["scenarios"])
        for members in groups.values():
            idx_scenario, scenario_id = members[0]
            state_scenario = copy.copy(branch["scenarios"][idx_scenario])
            failure = scenario_tick(
                prediction, state_scenario, info, control, box, mode, catalog[scenario_id], cal
            )
            if failure:
                return (
                    candidates,
                    dict(
                        reason="scenario", tick=tick, mode=mode, scenario_id=scenario_id, **failure
                    ),
                    local_tick - 1,
                )
            for idx_member, _ in members:
                states_next[idx_member] = state_scenario
        branch["scenarios"] = states_next
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        flags, vr, ar = state_metrics(model, state, info, cal["limits"])
        if any(flags.values()):
            return (
                candidates,
                dict(
                    reason="physical_endpoint",
                    tick=tick + 1,
                    flags=flags,
                    velocity_ratio=vr,
                    acceleration_ratio=ar,
                ),
                local_tick,
            )
        # Retained nodes carry the complete detector and scenario histories.
        if any(warning.number for warning in state.warning) or not np.isfinite(state.qpos).all():
            raise RuntimeError("Native physics warning or nonfinite state")
        branch.update(signature_prev=signature, wrench_prev=wrench.copy(), last_event=event)
        branch["mode_counts"][mode] += 1
        if local_tick in holds:
            candidate = copy_node(branch)
            candidate.update(
                cost=tick + 1,
                durations=node["durations"] + [local_tick],
                tracking=float(np.linalg.norm(state.qpos[info["arm"]] - control[:7])),
            )
            candidate["velocity_utilization"] = max(
                float(np.max(np.abs(item.qvel[info["dofs"]]) / cal["limits"]["velocity"]))
                for item in [state] + branch["scenarios"]
            )
            candidates.append(candidate)
    return candidates, None, max(holds)


def keep_beam(candidates, width, ranking="time_tracking"):
    """
    Preserve both fast schedules and distinct low tracking error states.

    Parameters:
        candidates: Feasible prefix nodes.
        width: Maximum retained branch count.
        ranking: Time/tracking or time/tracking/velocity-margin diversity.
    Returns:
        Selected nodes, with deterministic tie breaking.
    """
    by_time = sorted(
        range(len(candidates)),
        key=lambda idx: (candidates[idx]["cost"], candidates[idx]["tracking"]),
    )
    by_tracking = sorted(
        range(len(candidates)),
        key=lambda idx: (candidates[idx]["tracking"], candidates[idx]["cost"]),
    )
    # Margin diversity is a separately reported search-budget sensitivity.
    chosen = by_time[: width // 2]
    if ranking == "time_tracking_margin":
        by_margin = sorted(
            range(len(candidates)),
            key=lambda idx: (candidates[idx]["velocity_utilization"], candidates[idx]["cost"]),
        )
        chosen = list(
            dict.fromkeys(
                by_time[: width // 3] + by_tracking[: width // 3] + by_margin[: width // 3]
            )
        )
    for idx in by_tracking + by_time:
        if idx not in chosen:
            chosen.append(idx)
        if len(chosen) >= width:
            break
    return [candidates[idx] for idx in chosen]


def search(seed, cal, method, active_ids, width, out, ranking="time_tracking"):
    """
    Search all target durations with disturbance feasibility inside every expansion.

    Parameters:
        seed: Paired drawer identity.
        cal: Frozen calibration.
        method: Force model.
        active_ids: Scenarios carried through every prefix.
        width: Beam width.
        out: Round-specific evidence directory.
        ranking: Deterministic beam diversity rule.
    Returns:
        Full-task feasible leaves and bounded-search statistics.
    """
    started = time.perf_counter()
    model, prediction, info, commands, native, root = initial_problem(seed, active_ids)
    nodes = [root]
    rejected = Counter()
    witnesses = {}
    expansions = steps = 0
    completed = 0
    # Match the previous per-target candidate family and keep event/final minimum holds.
    for idx_command, control in enumerate(commands):
        previous = root["data"].ctrl if idx_command == 0 else commands[idx_command - 1]
        required = idx_command == len(commands) - 1 or control[7] != previous[7]
        holds = sorted(set([8, 16, 24, int(native[idx_command]), 48, 66, 100, 150]))
        if required:
            holds = [hold for hold in holds if hold >= native[idx_command]]
        candidates = []
        frontier = dict(
            command=idx_command,
            parents=[
                dict(
                    durations=node["durations"], cost=node["cost"], mode_counts=node["mode_counts"]
                )
                for node in nodes
            ],
            failures=[],
        )
        for node in nodes:
            additions, failure, count = extend(
                model, prediction, info, node, control, holds, cal, method, active_ids
            )
            expansions += len(holds)
            steps += count
            candidates.extend(additions)
            if failure:
                frontier["failures"].append(
                    dict(parent_durations=node["durations"], holds=holds, **failure)
                )
                key = failure["reason"]
                rejected[key] += 1
                witnesses.setdefault(key, dict(command=idx_command, **failure))
        nodes = keep_beam(candidates, width, ranking)
        frontier["retained"] = [
            dict(durations=node["durations"], cost=node["cost"], mode_counts=node["mode_counts"])
            for node in nodes
        ]
        write_json(out / "frontier.json", frontier)
        completed = idx_command + 1
        # Save every target so an interrupted network session loses no progress evidence.
        progress = dict(
            seed=seed,
            method=method,
            targets_completed=completed,
            total_targets=len(commands),
            retained=len(nodes),
            active_ids=active_ids,
            hold_alternatives=expansions,
            shared_prefix_ticks=steps,
            rejection_prefixes=dict(rejected),
            first_witnesses=witnesses,
            wall_seconds=time.perf_counter() - started,
        )
        write_json(out / "progress.json", progress)
        if idx_command % 20 == 0 or not nodes:
            print(
                "search",
                seed,
                method,
                completed,
                len(nodes),
                round(progress["wall_seconds"], 2),
                flush=True,
            )
        if not nodes:
            break
    # Native object success is checked at the end of all 270 commands only.
    leaves = []
    if completed == len(commands):
        leaves = [
            node for node in nodes if gate("drawer", model, node["data"], np.array([0.45, 0.03]))[0]
        ]
    progress.update(
        task_feasible_leaves=len(leaves), global_optimum=False, global_infeasibility_proof=False
    )
    write_json(out / "search.json", progress)
    return sorted(leaves, key=lambda node: node["cost"]), progress


def verify(seed, durations, cal, method, out):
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
    for scenario_id, spec in enumerate(scenario_catalog()):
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
                    scenarios_tested=scenario_id + 1,
                    **failure,
                )
                write_json(out / "verification.json", result)
                return result
    result.update(pass_screen=success, scenarios_tested=65)
    write_json(out / "verification.json", result)
    return result


def run_case(seed, cal, method, width, max_rounds, out, ranking="time_tracking"):
    """
    Add independent finite-scenario counterexamples to subsequent searches.

    Parameters:
        seed: Drawer evaluation identity.
        cal: Frozen calibration.
        method: Force-set model.
        width: Common beam budget.
        max_rounds: Common bounded constraint-generation budget.
        out: Method-specific fresh directory.
        ranking: Common deterministic beam diversity rule.
    Returns:
        Verified selection or explicit bounded-search failure with diagnostics.
    """
    started = time.perf_counter()
    # Start with center and both signs of the largest calibrated force-equivalent width.
    broad = np.asarray(cal["bounds"]["global_box"])
    dominant = int(np.argmax((broad[1] - broad[0]) * SCALE))
    active_ids = [0, (1 + dominant) * 5, (7 + dominant) * 5]
    rounds = []
    selected = None
    for idx_round in range(max_rounds):
        folder = out / ("round%d" % (idx_round + 1))
        folder.mkdir()
        leaves, stats = search(seed, cal, method, active_ids, width, folder, ranking)
        checks = []
        additional = set()
        # Check leaves by execution time; the first passing one is the best retained leaf.
        for idx_leaf, leaf in enumerate(leaves):
            leaf_out = folder / ("leaf%d" % idx_leaf)
            leaf_out.mkdir()
            check = verify(seed, leaf["durations"], cal, method, leaf_out)
            checks.append(check)
            write_json(folder / "leaf_checks.json", checks)
            if check["pass_screen"]:
                selected = dict(
                    check, durations=leaf["durations"], evidence=str(leaf_out.relative_to(out))
                )
                break
            additional.add(check["scenario_id"])
        rounds.append(dict(search=stats, checks=checks))
        if selected or not leaves or not additional:
            break
        if additional.issubset(active_ids):
            raise RuntimeError("Search accepted a scenario rejected by independent replay")
        active_ids = sorted(set(active_ids) | additional)
    result = dict(
        seed=seed,
        method=method,
        selected=selected,
        rounds=rounds,
        wall_seconds=time.perf_counter() - started,
        status="qualified" if selected else "no_qualified_candidate_in_bounded_search",
    )
    write_json(out / "result.json", result)
    return result


def main():
    """
    Run paired load-aware retiming without changing historical experiment outputs.

    Parameters:
        Command line: Fresh semantic name, beam width and bounded search rounds.
    Returns:
        None; writes calibration, protocol, progress and complete measured results.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--ranking", choices=["time_tracking", "time_tracking_margin"], default="time_tracking"
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    out = BASE / args.name
    out.mkdir(exist_ok=False)
    cal = calibrate_load()
    write_json(out / "calibration.json", cal)
    # The same search budget and scenario family apply to all methods and seeds.
    protocol = dict(
        seeds=[30019, 30029],
        calibration_seed=30009,
        methods=args.methods,
        beam_width=args.width,
        constraint_generation_rounds=args.rounds,
        initial_scenarios="center and +/- largest calibrated force-equivalent width axis",
        validation_scenarios=65,
        exact_duplicate_history_sharing=True,
        holds=[8, 16, 24, "native33/34", 48, 66, 100, 150],
        native_event_and_final_minimum=True,
        all_270_targets=True,
        skip=False,
        integration="native clipped affine PD, implicitfast, 2ms physics",
        objective="minimize total positive integer hold count",
        selection=args.ranking,
        mode_names=list(MODE_NAMES),
        high_and_transient="original global fallback",
        oracle="candidate-specific current contact and load level; fixed across force branches",
        transition_constraints="propagated inside search, including R, before beam selection",
        scenario_coefficients="time-fixed normalized axes; not arbitrary time-varying forces",
        limits="unchanged calibration-only experimental limits; not hardware ratings",
        limitations=[
            "empirical force assumptions",
            "privileged simulator load labels",
            "finite scenarios, not certified reachability",
            "native object gate only, no robust object guarantee",
            "reused historical evaluation identities",
            "bounded beam may miss feasible schedules",
            "actual hardware servo timing unverified",
        ],
        source_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
    )
    write_json(out / "protocol.json", protocol)
    rows = []
    for seed in (30019, 30029):
        for method in args.methods:
            folder = out / ("seed%d_%s" % (seed, method))
            folder.mkdir()
            rows.append(run_case(seed, cal, method, args.width, args.rounds, folder, args.ranking))
            write_json(out / "results.json", rows)
    write_json(out / "status.json", dict(status="completed", cases=len(rows)))
    print("COMPLETED", args.name, flush=True)


if __name__ == "__main__":
    main()
