# =============================================================================
# Module: robust_scheduling.contact_advantage
# Purpose: Isolate contact-aware duration allocation from total execution time
# =============================================================================
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import mujoco
import numpy as np
from audit import source, reset
from drawer_load_aware_retiming import BASE
from drawer_oracle_retiming import layout
from drawer_broad_retiming import save
from drawer_runthrough import measure, durations
from multitask_retiming import native_holds, task_metrics, advance_stability

OUT = BASE / "contact_advantage_matched1"
METHODS = [
    "contact_reference",
    "uniform_matched",
    "shuffle101",
    "shuffle202",
    "shuffle303",
    "contact_fastbudget",
]


def allocate(weights, lower, budget):
    """
    Allocate an exact integer tick budget with positive and protected command holds.

    Parameters:
        weights: Positive per-target relative duration weights, without outcome labels.
        lower: Integer minimum holds, including native gripper/final requirements.
        budget: Exact total command ticks, shared between compared methods.
    Returns:
        Integer durations using bounded proportional allocation and largest remainders.
    """
    weights = np.asarray(weights, dtype=float)
    lower = np.asarray(lower, dtype=int)
    if np.any(weights <= 0) or np.any(lower < 1) or budget < int(lower.sum()):
        raise ValueError("Infeasible positive-duration allocation")
    if budget == int(lower.sum()):
        return lower.copy()
    lo = 0.0
    hi = float(budget / weights.min())
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.maximum(lower, mid * weights).sum() <= budget:
            lo = mid
        else:
            hi = mid
    real = np.maximum(lower, lo * weights)
    held = np.floor(real).astype(int)
    remainder = int(budget - held.sum())
    order = np.argsort(-(real - held), kind="stable")
    if not 0 <= remainder <= len(held):
        raise RuntimeError("Integer allocation residual is invalid")
    held[order[:remainder]] += 1
    if held.sum() != budget or np.any(held < lower):
        raise RuntimeError("Exact budget or mandatory hold contract failed")
    return held


def run(job):
    """
    Physically evaluate one fixed allocation without rejecting empirical violations.

    Parameters:
        job: Task, scene, method, frozen task calibration and output directory.
    Returns:
        Original task outcomes at matched endpoints and timing/violation diagnostics.
    """
    task, seed, method, cal, destination = job
    started = time.perf_counter()
    folder = Path(destination) / ("%s_seed%d_%s" % (task, seed, method))
    folder.mkdir()
    old = BASE / "multitask_retiming_grid1"
    case = "%s_seed%d_profile5" % (task, seed)
    reference = dict(np.load(old / case / "physical.npz"))
    previous = json.loads((old / case / "result.json").read_text())
    fast_profile = 2 if task == "lift" else 1
    fast = dict(
        np.load(old / ("%s_seed%d_profile%d" % (task, seed, fast_profile)) / "physical.npz")
    )
    _, _, meta, commands, _, scene = source(task, seed)
    model = mujoco.MjModel.from_xml_path(str(scene))
    state = reset(task, model, seed)
    info = layout(model)
    initial = np.r_[state.qpos, state.qvel, state.act, state.ctrl, state.qacc_warmstart]
    initial_hash = hashlib.sha256(initial.tobytes()).hexdigest()
    height = float(state.body("blue_block").xpos[2])
    seconds = float(
        meta["simulated_seconds"] if "simulated_seconds" in meta else meta["seconds_budget"]
    )
    native = native_holds(commands, seconds, 0.002)
    targets = commands[:, -8:]
    required = targets[:, 7] != np.r_[state.ctrl[7], targets[:-1, 7]]
    required[-1] = True
    lower = np.where(required, native, 1)
    original = reference["durations"].astype(int)
    budget = int(original.sum()) if method != "contact_fastbudget" else int(fast["durations"].sum())
    if method == "uniform_matched":
        holds = allocate(native, lower, budget)
    elif method == "contact_fastbudget":
        holds = allocate(original, lower, budget)
    else:
        holds = original.copy()
        if method.startswith("shuffle"):
            rng = np.random.default_rng(
                np.random.SeedSequence([1 if task == "lift" else 2, seed, int(method[7:])])
            )
            holds[~required] = rng.permutation(holds[~required])
    if holds.sum() != budget or np.any(holds < lower):
        raise RuntimeError("Duration contract violation")
    controls = np.repeat(targets, holds, axis=0)
    if method == "contact_reference" and not np.array_equal(controls, reference["control"]):
        raise RuntimeError("Saved contact schedule targets changed")
    # Every schedule starts from the same scene; only how ticks are allocated to targets changes.
    observations = []
    metrics = []
    stable = 0
    ever = False
    first = None
    primary = None
    replay_error = 0.0
    for tick in range(budget + 500):
        state.ctrl[:] = controls[min(tick, budget - 1)]
        mujoco.mj_forward(model, state)
        before = measure(model, state, info, cal)
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        if (
            any(w.number for w in state.warning)
            or not np.isfinite(np.r_[state.qpos, state.qvel]).all()
        ):
            raise RuntimeError("Numerical failure in matched-budget trial")
        metrics.append(np.maximum(before, measure(model, state, info, cal)))
        observation = task_metrics(task, model, state, height)
        observations.append(observation)
        stable, passed = advance_stability(task, observation[0], stable)
        ever = ever or passed
        success = ever if task == "lift" else passed
        if passed and first is None:
            first = (tick + 1) * 0.002
        if tick + 1 == budget:
            primary = bool(success)
        if method == "contact_reference":
            expected = (
                reference["task_metrics"][tick]
                if tick < budget
                else reference["extra_hold"][tick - budget]
            )
            replay_error = max(replay_error, float(np.max(np.abs(observation - expected))))
    if method == "contact_reference" and (
        replay_error > 1e-10
        or primary != previous["physical_success"]
        or bool(success) != previous["extra_hold"]["1.0"]["success"]
    ):
        raise RuntimeError("Reference schedule no longer reproduces previous outcomes")
    metrics = np.asarray(metrics)
    observations = np.asarray(observations)
    # Lift compares identical extra1s; push compares identical primary endpoints. Both raw scores are retained.
    evaluated = metrics if task == "lift" else metrics[:budget]
    masks = dict(
        position=evaluated[:, 0] > 1e-8,
        velocity=evaluated[:, 1] > 1 + 1e-8,
        acceleration=evaluated[:, 2] > 1 + 1e-8,
        motor=evaluated[:, 3] > 1e-8,
    )
    np.savez_compressed(
        folder / "physical.npz",
        durations=holds,
        required=required,
        lower=lower,
        task_metrics=observations,
        metrics=metrics,
        initial_state=initial,
    )
    result = dict(
        task=task,
        seed=seed,
        method=method,
        prefix_ticks=budget,
        prefix_seconds=budget * 0.002,
        primary_success=primary,
        extra_one_success=bool(success),
        success=bool(success) if task == "lift" else primary,
        total_seconds=budget * 0.002 + (1.0 if task == "lift" else 0.0),
        first_success_seconds=first,
        final_task_metrics=(
            observations[-1] if task == "lift" else observations[budget - 1]
        ).tolist(),
        initial_sha256=initial_hash,
        reference_replay_error=replay_error if method == "contact_reference" else None,
        reference_budget_ticks=int(original.sum()),
        fast_budget_ticks=int(fast["durations"].sum()),
        protected_commands=int(required.sum()),
        commands=len(holds),
        max_velocity_ratio=float(evaluated[:, 1].max()),
        max_acceleration_ratio=float(evaluated[:, 2].max()),
        violations={k: durations(v, 0.002) for k, v in masks.items()},
        source_sha256=hashlib.sha256((old / case / "physical.npz").read_bytes()).hexdigest(),
        wall_seconds=time.perf_counter() - started,
    )
    save(folder / "result.json", result)
    return result


def main():
    """
    Freeze288 allocation ablations before inspecting their outcomes.

    Parameters:
        None;24 historical scenes per task, six allocation methods and12 CPU workers.
    Returns:
        None; stores the fixed comparison protocol and all completed physical results.
    """
    OUT.mkdir(exist_ok=False)
    original = json.loads((BASE / "multitask_retiming_grid1/protocol.json").read_text())
    jobs = []
    for task, start in [("lift", 3009), ("push", 30009)]:
        for index in range(1, 25):
            for method in METHODS:
                jobs.append(
                    (task, start + index * 10, method, original["calibration"][task], str(OUT))
                )
    save(
        OUT / "protocol.json",
        dict(
            identities=[dict(task=j[0], seed=j[1], method=j[2]) for j in jobs],
            dt=0.002,
            primary="Exact per-scene command budget from existing contact profile5; uniform allocation and3 fixed shuffles",
            fast="Recorded contact pattern compressed to uniform0.375 lift /0.25 push exact per-scene budget",
            endpoints="Lift fixed extra1s for both methods, original500-tick success; push unchanged primary final gate",
            shuffles="Permute unprotected command durations; retain protected values and exact total budget",
            limits="Experimental violations are recorded without aborting",
            allocation="Bounded proportional integer allocation, positive ticks, native gripper/final minima",
            limitations=[
                "Historical explored24 scenes; exploratory paired ablation, not new held-out policy rollouts",
                "Recorded oracle contact-pattern replay; compressed/shuffled patterns do not recompute online contact timing",
                "No task outcomes used in duration allocation; contact budgets themselves are privileged recorded information",
                "No force-bound certification or hardware safety/timing claim",
            ],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    rows = []
    failures = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        pending = {pool.submit(run, job): job[:3] for job in jobs}
        for future in as_completed(pending):
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append(dict(identity=pending[future], error=repr(error)))
            save(
                OUT / "status.json",
                dict(
                    status="running",
                    completed=len(rows),
                    total=len(jobs),
                    failures=failures,
                    wall_seconds=time.perf_counter() - started,
                ),
            )
    save(OUT / "results.json", sorted(rows, key=lambda r: (r["task"], r["seed"], r["method"])))
    save(
        OUT / "status.json",
        dict(
            status="completed",
            completed=len(rows),
            total=len(jobs),
            failures=failures,
            wall_seconds=time.perf_counter() - started,
        ),
    )


if __name__ == "__main__":
    main()
