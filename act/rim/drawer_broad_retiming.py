# =============================================================================
# Module: robust_scheduling.drawer_broad_retiming
# Purpose: Broaden drawer scenes, duration families and lookahead beam exploration
# =============================================================================
import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from audit import source
from drawer_oracle_retiming import physical, duration_ticks, oracle, state_metrics
from drawer_load_aware_retiming import (
    BASE,
    SCALE,
    METHODS,
    classify,
    bounds_for,
    initial_problem,
    extend,
)
from drawer_broad_screen import verify_fast as verify
from collect import gate


def save(path, value):
    """
    Atomically replace a semantic progress file.

    Parameters:
        path: Final JSON path.
        value: JSON-compatible evidence.
    Returns:
        None; writes a deterministic temporary sibling and replaces the destination.
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def profiles():
    """
    Enumerate a predeclared uniform and oracle-mode hold-scale family.

    Parameters:
        None.
    Returns:
        Thirty-six unique N/L/H/R profiles with the native profile first.
    """
    uniform = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0, 2.5, 3.0)
    values = {tuple([value] * 4) for value in uniform}
    values.update(itertools.product((0.5, 1.0, 1.5), (0.5, 1.0), (1.0, 2.0), (1.0, 2.0)))
    return sorted(values, key=lambda item: (item != (1.0, 1.0, 1.0, 1.0), sum(item), item))


def convert_trace(trace, cal):
    """
    Reclassify a canonical native trace by its actual candidate load level.

    Parameters:
        trace: Previous N/S/R native measurement.
        cal: Frozen threshold calibration.
    Returns:
        Native controls, wrench and four-state modes in the new evidence schema.
    """
    high = np.linalg.norm(trace["wrench"] * SCALE, axis=1) > cal["load_threshold_N_equivalent"]
    mode = np.where(trace["load"] == 0, 0, np.where(trace["load"] == 2, 3, np.where(high, 2, 1)))
    return dict(
        control=trace["control"],
        wrench=trace["wrench"],
        mode=mode,
        durations=trace["durations"],
        opening=trace["opening"],
    )


def coverage(trace, cal, method):
    """
    Check nominal force membership without refitting any evaluation bounds.

    Parameters:
        trace: Candidate-specific nominal mode and wrench trace.
        cal: Frozen numerical calibration.
        method: Force-set selector.
    Returns:
        Inclusion fraction, first failure and four-mode occupancy.
    """
    boxes = np.asarray([bounds_for(cal, method, int(mode)) for mode in trace["mode"]])
    inside = np.all(
        (trace["wrench"] >= boxes[:, 0] - 1e-7) & (trace["wrench"] <= boxes[:, 1] + 1e-7), axis=1
    )
    bad = np.flatnonzero(~inside)
    result = dict(
        coverage=float(inside.mean()),
        outside_ticks=int(len(bad)),
        mode_ticks=np.bincount(trace["mode"], minlength=4).tolist(),
    )
    if len(bad):
        tick = int(bad[0])
        result["first_failure"] = dict(
            tick=tick,
            mode=int(trace["mode"][tick]),
            wrench=trace["wrench"][tick].tolist(),
            box=boxes[tick].tolist(),
        )
    return result


def run_profile(seed, scales, cal):
    """
    Propagate one oracle hold policy and reject native limit failures immediately.

    Parameters:
        seed: Frozen archived drawer identity.
        scales: N/L/H/R duration multipliers.
        cal: Unchanged limits and oracle thresholds.
    Returns:
        Native feasibility result and completed nominal trace, if one exists.
    """
    started = time.perf_counter()
    model, _, info, commands, native, root = initial_problem(seed, [])
    state = root["data"]
    signature_prev = ()
    wrench_prev = np.zeros(6)
    event = -1000000
    tick = 0
    evidence = []
    durations = []
    max_v = max_a = 0.0
    # Only time changes; controls are already decoded absolute references.
    for idx, control in enumerate(commands):
        previous = root["data"].ctrl.copy() if idx == 0 else commands[idx - 1]
        required = idx == len(commands) - 1 or control[7] != previous[7]
        state.ctrl[:] = control
        hold = None
        local_tick = 0
        while hold is None or local_tick < hold:
            mujoco.mj_forward(model, state)
            flags, vr, ar = state_metrics(model, state, info, cal["limits"])
            max_v, max_a = max(max_v, vr), max(max_a, ar)
            if any(flags.values()):
                return dict(
                    seed=seed,
                    scales=list(scales),
                    completed=False,
                    physical_success=False,
                    physical_limits_pass=False,
                    commands_completed=idx,
                    tick=tick,
                    flags=flags,
                    max_velocity_ratio=max_v,
                    max_acceleration_ratio=max_a,
                    wall_seconds=time.perf_counter() - started,
                ), None
            signature, wrench, unexpected = oracle(model, state, info)
            if unexpected:
                return dict(
                    seed=seed,
                    scales=list(scales),
                    completed=False,
                    physical_success=False,
                    physical_limits_pass=False,
                    reason="unexpected_non_eef_contact",
                    tick=tick,
                    wall_seconds=time.perf_counter() - started,
                ), None
            # The entry mode fixes this hold; a later mode change never changes its target.
            mode, event = classify(signature, wrench, tick, signature_prev, wrench_prev, event, cal)
            if hold is None:
                hold = duration_ticks(int(native[idx]), scales[mode], required)
                durations.append(hold)
            evidence.append(
                (
                    control.copy(),
                    wrench.copy(),
                    mode,
                    float(state.qpos[model.joint("drawer_slide").qposadr[0]]),
                )
            )
            signature_prev, wrench_prev = signature, wrench.copy()
            mujoco.mj_step(model, state)
            tick += 1
            local_tick += 1
            mujoco.mj_forward(model, state)
            flags, vr, ar = state_metrics(model, state, info, cal["limits"])
            max_v, max_a = max(max_v, vr), max(max_a, ar)
            if any(flags.values()):
                return dict(
                    seed=seed,
                    scales=list(scales),
                    completed=False,
                    physical_success=False,
                    physical_limits_pass=False,
                    commands_completed=idx,
                    tick=tick,
                    stage="post",
                    flags=flags,
                    max_velocity_ratio=max_v,
                    max_acceleration_ratio=max_a,
                    wall_seconds=time.perf_counter() - started,
                ), None
            if (
                any(warning.number for warning in state.warning)
                or not np.isfinite(state.qpos).all()
            ):
                raise RuntimeError("Native profile physics warning")
    # End-of-episode limits and the original final-instant task gate are both required.
    mujoco.mj_forward(model, state)
    flags, vr, ar = state_metrics(model, state, info, cal["limits"])
    good, _ = gate("drawer", model, state, np.array([0.45, 0.03]))
    result = dict(
        seed=seed,
        scales=list(scales),
        completed=True,
        seconds=tick * 0.002,
        commands_completed=len(commands),
        physical_success=bool(good),
        physical_limits_pass=not any(flags.values()),
        flags=flags,
        max_velocity_ratio=max(max_v, vr),
        max_acceleration_ratio=max(max_a, ar),
        final_opening_m=float(state.qpos[model.joint("drawer_slide").qposadr[0]]),
        wall_seconds=time.perf_counter() - started,
    )
    trace = dict(
        control=np.asarray([item[0] for item in evidence]),
        wrench=np.asarray([item[1] for item in evidence]),
        mode=np.asarray([item[2] for item in evidence]),
        opening=np.asarray([item[3] for item in evidence]),
        durations=np.asarray(durations),
    )
    return result, trace


def broad_seed(seed, cal, out):
    """
    Compare every profile and force model on one unfiltered archived identity.

    Parameters:
        seed: Evaluation identity selected by archive order, not success.
        cal: Frozen calibration from the previous study.
        out: Scene-specific evidence directory.
    Returns:
        All candidate results and the fastest qualified plan per force model.
    """
    if (out / "native.json").exists():
        baseline = json.loads((out / "native.json").read_text())
    else:
        baseline, original = physical(seed, (1.0, 1.0, 1.0), cal)
        native_trace = convert_trace(original, cal)
        baseline["force_coverage"] = {
            method: coverage(native_trace, cal, method) for method in METHODS
        }
        save(out / "native.json", baseline)
        np.savez_compressed(out / "native.npz", **native_trace)
    if baseline["commands"] != 270 or abs(baseline["seconds"] - 18.0) > 1e-9:
        raise RuntimeError("Unexpected archived command horizon")
    if baseline["native_replay_q_error"] > 1e-10:
        raise RuntimeError("Archived native replay does not match")
    rows = (
        json.loads((out / "candidates.json").read_text())
        if (out / "candidates.json").exists()
        else []
    )
    selected = {method: None for method in METHODS}
    # Reuse only atomically completed candidates; screen order cannot change pass/fail.
    for idx, row in enumerate(rows):
        assert row["profile"] == idx and row["scales"] == list(profiles()[idx])
        for method, checked in row["checks"].items():
            if checked["pass_screen"]:
                previous = selected[method]
                if previous is None or checked["seconds"] < previous["seconds"]:
                    data = np.load(out / ("profile%d" % idx) / "physical.npz")
                    selected[method] = dict(
                        checked, profile=idx, durations=data["durations"].tolist()
                    )
    # Native rejection short-circuits all uncertainty models without hiding skipped force checks.
    for idx, scales in enumerate(profiles()):
        if idx < len(rows):
            continue
        actual, trace = run_profile(seed, scales, cal)
        checks = {}
        eligible = actual["physical_success"] and actual["physical_limits_pass"]
        if eligible:
            folder = out / ("profile%d" % idx)
            if folder.exists():
                attempt = 1
                while (out / ("interrupted_profile%d_attempt%d" % (idx, attempt))).exists():
                    attempt += 1
                folder.rename(out / ("interrupted_profile%d_attempt%d" % (idx, attempt)))
            folder.mkdir()
            np.savez_compressed(folder / "physical.npz", **trace)
            for method in METHODS:
                membership = coverage(trace, cal, method)
                if membership["outside_ticks"]:
                    checks[method] = dict(pass_screen=False, reason="force_coverage", **membership)
                    continue
                destination = folder / method
                destination.mkdir()
                checked = verify(seed, trace["durations"], cal, method, destination)
                checks[method] = checked
                if checked["pass_screen"]:
                    previous = selected[method]
                    if previous is None or checked["seconds"] < previous["seconds"]:
                        selected[method] = dict(
                            checked, profile=idx, durations=trace["durations"].tolist()
                        )
        rows.append(
            dict(
                profile=idx,
                scales=list(scales),
                actual=actual,
                uncertainty_evaluated=bool(eligible),
                checks=checks,
            )
        )
        save(
            out / "progress.json",
            dict(
                seed=seed,
                profiles_completed=idx + 1,
                total_profiles=len(profiles()),
                physical_feasible=sum(
                    item["actual"]["physical_success"] and item["actual"]["physical_limits_pass"]
                    for item in rows
                ),
            ),
        )
        save(out / "candidates.json", rows)
    result = dict(seed=seed, native=baseline, selected=selected, candidates=rows)
    save(out / "result.json", result)
    print(
        "BROAD",
        seed,
        "physical",
        sum(item["uncertainty_evaluated"] for item in rows),
        "qualified",
        {method: bool(value) for method, value in selected.items()},
        flush=True,
    )
    return result


def diverse_indices(cost, tracking, utilization, features, width):
    """
    Retain objective extremes and geometrically distinct joint-state prefixes.

    Parameters:
        cost: Elapsed tick counts.
        tracking: Native joint tracking errors.
        utilization: Worst scenario velocity utilization.
        features: Fixed-scaled joint error and velocity features.
        width: Maximum retained candidates.
    Returns:
        Deterministic indices; state diversity is a beam heuristic, not a certificate.
    """
    count = len(cost)
    if count <= width:
        return list(range(count))
    rankings = [
        np.lexsort((tracking, cost)),
        np.lexsort((cost, tracking)),
        np.lexsort((cost, utilization)),
    ]
    chosen = []
    quota = max(1, width // 6)
    # Reserve objective/tracking/margin extremes, then spend the remainder on state diversity.
    for ordering in rankings:
        for idx in ordering[:quota]:
            if int(idx) not in chosen:
                chosen.append(int(idx))
    distance = np.full(count, np.inf)
    for idx in chosen:
        distance = np.minimum(distance, np.sum((features - features[idx]) ** 2, axis=1))
    while len(chosen) < width:
        distance[chosen] = -np.inf
        idx = int(np.argmax(distance))
        chosen.append(idx)
        distance = np.minimum(distance, np.sum((features - features[idx]) ** 2, axis=1))
    return chosen


def dense_holds(native, required):
    """
    Broaden short and long holds while retaining event and final minimums.

    Parameters:
        native: Original hold count.
        required: Gripper event or final target indicator.
    Returns:
        Sorted positive integer hold choices.
    """
    holds = sorted(
        set(
            [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, int(native), 40, 48, 56, 66, 80, 100, 120, 150, 200]
        )
    )
    return [hold for hold in holds if not required or hold >= native]


def deep_search(seed, cal, method, active, width, out):
    """
    Search dense holds with safe one-step lookahead and joint-state diversity.

    Parameters:
        seed: Previously difficult scene identity.
        cal: Frozen force and joint calibration.
        method: Paired force-set model.
        active: Scenario identifiers enforced within every prefix.
        width: Common expanded beam width.
        out: Unique round directory.
    Returns:
        Full native-task leaves and progress diagnostics.
    """
    started = time.perf_counter()
    model, prediction, info, commands, native, root = initial_problem(seed, active)
    nodes = [root]
    total_steps = alternatives = lookahead_steps = 0
    for idx, control in enumerate(commands):
        previous = root["data"].ctrl if idx == 0 else commands[idx - 1]
        required = idx == len(commands) - 1 or control[7] != previous[7]
        holds = dense_holds(native[idx], required)
        candidates = []
        frontier = dict(command=idx, parents=[], failures=[], lookahead_failures=[])
        # Every retained branch contains separately propagated uncertainty states.
        for node in nodes:
            frontier["parents"].append(dict(durations=node["durations"], cost=node["cost"]))
            additions, failure, ticks = extend(
                model, prediction, info, node, control, holds, cal, method, active
            )
            total_steps += ticks
            alternatives += len(holds)
            if failure:
                frontier["failures"].append(
                    dict(parent_durations=node["durations"], holds=holds, **failure)
                )
            for candidate in additions:
                if idx + 1 < len(commands):
                    preview, failed, ticks = extend(
                        model,
                        prediction,
                        info,
                        candidate,
                        commands[idx + 1],
                        [1],
                        cal,
                        method,
                        active,
                    )
                    lookahead_steps += ticks
                    if failed:
                        frontier["lookahead_failures"].append(
                            dict(parent_durations=candidate["durations"], holds=[1], **failed)
                        )
                        continue
                candidates.append(candidate)
        # Preview integrates only a copy; the retained node never consumes the next command.
        if candidates:
            features = np.asarray(
                [
                    np.r_[
                        (node["data"].qpos[info["arm"]] - control[:7]) / 0.01,
                        node["data"].qvel[info["dofs"]] / np.asarray(cal["limits"]["velocity"]),
                    ]
                    for node in candidates
                ]
            )
            keep = diverse_indices(
                np.array([node["cost"] for node in candidates]),
                np.array([node["tracking"] for node in candidates]),
                np.array([node["velocity_utilization"] for node in candidates]),
                features,
                width,
            )
            nodes = [candidates[index] for index in keep]
        else:
            nodes = []
        frontier["retained"] = [
            dict(durations=node["durations"], cost=node["cost"], mode_counts=node["mode_counts"])
            for node in nodes
        ]
        save(out / "frontier.json", frontier)
        progress = dict(
            seed=seed,
            method=method,
            targets_completed=idx + 1,
            total_targets=len(commands),
            retained=len(nodes),
            beam_width=width,
            active_ids=active,
            hold_alternatives=alternatives,
            shared_prefix_ticks=total_steps,
            lookahead_ticks=lookahead_steps,
            last_prefix_failures=len(frontier["failures"]),
            last_lookahead_failures=len(frontier["lookahead_failures"]),
            wall_seconds=time.perf_counter() - started,
        )
        save(out / "progress.json", progress)
        if idx % 20 == 0 or not nodes:
            print(
                "DEEP",
                seed,
                method,
                idx + 1,
                len(nodes),
                round(progress["wall_seconds"], 1),
                flush=True,
            )
        if not nodes:
            break
    leaves = []
    if progress["targets_completed"] == len(commands):
        leaves = [
            node for node in nodes if gate("drawer", model, node["data"], np.array([0.45, 0.03]))[0]
        ]
    progress.update(task_feasible_leaves=len(leaves), global_infeasibility_proof=False)
    save(out / "search.json", progress)
    return sorted(leaves, key=lambda node: node["cost"]), progress


def deep_case(seed, cal, method, out):
    """
    Add validation counterexamples to a common expanded search budget.

    Parameters:
        seed: Difficult paired scene.
        cal: Frozen calibration.
        method: Contact-only or low/high-load selector.
        out: Case output directory.
    Returns:
        Verified selection or explicitly bounded failure.
    """
    active = [0, 15, 45]
    rounds = []
    selected = None
    for idx in range(3):
        folder = out / ("round%d" % (idx + 1))
        folder.mkdir()
        leaves, stats = deep_search(seed, cal, method, active, 48, folder)
        checks = []
        additional = set()
        for idx_leaf, leaf in enumerate(leaves):
            destination = folder / ("leaf%d" % idx_leaf)
            destination.mkdir()
            check = verify(seed, leaf["durations"], cal, method, destination)
            checks.append(check)
            save(folder / "checks.json", checks)
            if check["pass_screen"]:
                selected = dict(check, durations=leaf["durations"])
                break
            additional.add(check["scenario_id"])
        rounds.append(dict(search=stats, checks=checks))
        if selected or not leaves or not additional:
            break
        if additional.issubset(active):
            raise RuntimeError("In-search scenario failed independent verification")
        active = sorted(set(active) | additional)
    result = dict(
        seed=seed,
        method=method,
        selected=selected,
        rounds=rounds,
        status="qualified" if selected else "bounded_search_failed",
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Freeze the broader protocol before running all archived evaluation identities.

    Parameters:
        Command line: Fresh semantic output name.
    Returns:
        None; writes all baseline, profile, deep-search and source evidence.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    out = BASE / args.name
    out.mkdir(exist_ok=False)
    cal_path = BASE / "drawer_load_aware_retiming3/calibration.json"
    cal = json.loads(cal_path.read_text())
    save(out / "calibration.json", cal)
    # Select by ordered identity only, retaining historical policy failures.
    archive = BASE.parent / "contact_tasks/drawer/evaluations"
    seeds = sorted(
        int(path.parent.name.rsplit("_", 1)[1])
        for path in archive.glob("freq_final1_obs15_ctrl15_k4_seed_*/result.json")
    )
    seeds = [seed for seed in seeds if seed != 30009]
    if len(seeds) != 24:
        raise RuntimeError("The frozen archive inventory changed")
    protocol = dict(
        seeds=seeds,
        calibration_seed=30009,
        calibration_sha256=hashlib.sha256(cal_path.read_bytes()).hexdigest(),
        profiles=[list(item) for item in profiles()],
        force_methods=list(METHODS),
        profile_candidates=len(seeds) * len(profiles()),
        selection="all ordered completed identities except calibration",
        deep_seeds=[30019, 30029],
        deep_methods=["contact_binary", "load_level"],
        deep_width=48,
        deep_holds=dense_holds(33, False),
        deep_ranking="time/tracking/margin extremes plus farthest joint-state diversity",
        lookahead="one mandatory positive physics tick of the next command, evaluated on a copy",
        final_scenarios=65,
        max_constraint_generation_rounds=3,
        unchanged=[
            "absolute commands",
            "native controller and 2ms physics",
            "joint limits",
            "force envelopes",
            "event/final minimum holds",
            "final drawer gate",
        ],
        limitations=[
            "oracle nominal contact/load labels",
            "finite scenarios, not certified reachability",
            "historical archived scenes, not fresh policy rollouts",
            "bounded profile family and beam search",
            "hardware timing unvalidated",
        ],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save(out / "protocol.json", protocol)
    rows = []
    for seed in seeds:
        folder = out / ("seed%d" % seed)
        folder.mkdir()
        rows.append(broad_seed(seed, cal, folder))
        save(out / "broad_results.json", rows)
        save(
            out / "status.json",
            dict(
                status="running", phase="broad", completed_scenes=len(rows), total_scenes=len(seeds)
            ),
        )
    deep = []
    for seed in (30019, 30029):
        for method in ("contact_binary", "load_level"):
            folder = out / ("deep_seed%d_%s" % (seed, method))
            folder.mkdir()
            deep.append(deep_case(seed, cal, method, folder))
            save(out / "deep_results.json", deep)
            save(
                out / "status.json",
                dict(status="running", phase="deep", completed_cases=len(deep), total_cases=4),
            )
    save(
        out / "status.json",
        dict(
            status="completed",
            scenes=len(rows),
            profiles=len(seeds) * len(profiles()),
            deep_cases=len(deep),
        ),
    )
    print("COMPLETED", args.name, flush=True)


if __name__ == "__main__":
    main()
