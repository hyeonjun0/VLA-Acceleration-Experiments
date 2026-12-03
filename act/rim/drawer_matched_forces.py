# =============================================================================
# Module: robust_scheduling.drawer_matched_forces
# Purpose: Isolate drawer contact allocation from total execution time and peak load
# =============================================================================
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import mujoco
import numpy as np
from contact_advantage import allocate
from drawer_load_aware_retiming import BASE, initial_problem, classify, bounds_for
from drawer_oracle_retiming import oracle
from drawer_uniform_forces import external_loads
from drawer_runthrough import measure, durations
from drawer_broad_retiming import save
from collect import gate

OUT = BASE / "drawer_matched_forces2"
METHODS = ("contact_reference", "uniform_matched", "shuffle101", "shuffle202", "shuffle303")


def run(job):
    """
    Replay one exact-duration schedule and measure realized contact loads and task outcomes.

    Parameters:
        job: Historical seed, allocation method and frozen calibration dictionary.
    Returns:
        Task, force and violation statistics at the identical500ms terminal endpoint.
    """
    seed, method, cal = job
    destination = OUT / ("seed%d_%s" % (seed, method))
    destination.mkdir()
    model, _, info, commands, native, root = initial_problem(seed, [])
    data = root["data"]
    initial = np.r_[data.qpos, data.qvel, data.act, data.ctrl, data.qacc_warmstart]
    old = dict(
        np.load(BASE / "drawer_runthrough_grid1" / ("seed%d_profile5" % seed) / "physical.npz")
    )
    reference = dict(
        np.load(BASE / "drawer_uniform_forces1" / ("seed%d_profile5" % seed) / "forces.npz")
    )
    required = commands[:, 7] != np.r_[data.ctrl[7], commands[:-1, 7]]
    required[-1] = True
    native = np.asarray(native, dtype=int)
    lower = np.where(required, native, 1)
    original = old["durations"].astype(int)
    budget = int(original.sum())
    # Allocate before simulating; no task outcomes or new force observations tune these candidates.
    holds = allocate(native, lower, budget) if method == "uniform_matched" else original.copy()
    if method.startswith("shuffle"):
        rng = np.random.default_rng(np.random.SeedSequence([3, seed, int(method[7:])]))
        holds[~required] = rng.permutation(holds[~required])
    if holds.sum() != budget or np.any(holds < lower):
        raise RuntimeError("Exact timing or mandatory hold violation")
    controls = np.repeat(commands, holds, axis=0)
    command_index = np.repeat(np.arange(len(commands)), holds)
    if method == "contact_reference" and not np.array_equal(controls, old["control"]):
        raise RuntimeError("Reference controls changed")
    keys = ("wrench", "tau", "normal", "gross", "mode", "box", "task", "limits")
    arrays = {key: [] for key in keys}
    signature_prev, wrench_prev, event = (), np.zeros(6), -1000000
    replay_error = 0.0
    unexpected_total = 0
    # Observe a full1s terminal probe; primary peaks and scores use only the fixed500ms endpoint.
    for tick in range(budget + 501):
        data.ctrl[:] = controls[min(tick, budget - 1)]
        mujoco.mj_forward(model, data)
        signature, wrench, unexpected = oracle(model, data, info)
        mode, event = classify(signature, wrench, tick, signature_prev, wrench_prev, event, cal)
        tau, normal, gross, _ = external_loads(model, data, info, tick)
        good, touching = gate("drawer", model, data, np.array([0.45, 0.03]))
        joint = model.joint("drawer_slide")
        task = [
            good,
            float(data.qpos[joint.qposadr[0]]),
            float(data.qvel[joint.dofadr[0]]),
            "left_finger" in touching,
            "right_finger" in touching,
        ]
        values = (
            wrench,
            tau,
            normal,
            gross,
            mode,
            bounds_for(cal, "load_level", mode),
            task,
            measure(model, data, info, cal),
        )
        for key, value in zip(keys, values):
            arrays[key].append(value)
        unexpected_total += unexpected
        if method == "contact_reference" and tick < len(reference["wrench_hand"]):
            replay_error = max(
                replay_error,
                float(np.max(np.abs(wrench - reference["wrench_hand"][tick]))),
                float(np.max(np.abs(tau - reference["tau_contact"][tick]))),
                abs(task[1] - reference["opening"][tick]),
                float(bool(task[0]) != bool(reference["success"][tick])),
            )
        signature_prev, wrench_prev = signature, wrench.copy()
        if tick < budget + 500:
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if (
                any(w.number for w in data.warning)
                or not np.isfinite(np.r_[data.qpos, data.qvel]).all()
            ):
                raise RuntimeError("Native numerical warning")
    if method == "contact_reference" and replay_error != 0:
        raise RuntimeError("Reference force or task trajectory mismatch")
    trace = {key: np.asarray(value) for key, value in arrays.items()}
    trace.update(
        time=np.arange(budget + 501) * 0.002,
        holds=holds,
        native_holds=native,
        lower=lower,
        required=required,
        initial_state=initial,
        command_index=command_index,
    )
    np.savez_compressed(destination / "physical.npz", **trace)
    # Count load peaks including the final instant; count durations only on elapsed intervals.
    end = budget + 250
    w = trace["wrench"][: end + 1]
    force_norm = np.linalg.norm(w[:, :3], axis=1)
    torque_norm = np.linalg.norm(trace["tau"][: end + 1], axis=1)
    box = trace["box"][: end + 1]
    mask = np.any((w < box[:, 0] - 1e-7) | (w > box[:, 1] + 1e-7), axis=1)
    peak_index = int(force_norm.argmax())
    metrics = trace["limits"][: end + 1]
    result = dict(
        seed=seed,
        method=method,
        prefix_ticks=budget,
        total_seconds=end * 0.002,
        initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
        protected_commands=int(required.sum()),
        prefix_success=bool(trace["task"][budget, 0]),
        success=bool(trace["task"][end, 0]),
        endpoint_success={
            str(ms): bool(trace["task"][budget + ms // 2, 0]) for ms in (0, 100, 200, 500, 1000)
        },
        final_task=trace["task"][end].tolist(),
        final100ms_all_success=bool(trace["task"][end - 49 : end + 1, 0].all()),
        force_peak_N=float(force_norm.max()),
        force_p99_N=float(np.quantile(force_norm[:-1], 0.99)),
        moment_peak_Nm=float(np.linalg.norm(w[:, 3:], axis=1).max()),
        tau_norm_peak_Nm=float(torque_norm.max()),
        tau_component_absmax_Nm=np.abs(trace["tau"][: end + 1]).max(axis=0).tolist(),
        gross_peak_N=float(trace["gross"][: end + 1].max()),
        normal_peaks_N=trace["normal"][: end + 1].max(axis=0).tolist(),
        force_norm_integral_Ns=float(force_norm[:-1].sum() * 0.002),
        force_over100N=durations(force_norm[:-1] > 100.0, 0.002),
        box_outside=durations(mask[:-1], 0.002),
        box_coverage=1 - float(mask[:-1].mean()),
        peak_time=peak_index * 0.002,
        peak_mode=int(trace["mode"][peak_index]),
        peak_command_index=int(command_index[min(peak_index, budget - 1)]),
        peak_command_hold=int(holds[command_index[min(peak_index, budget - 1)]]),
        max_velocity_ratio=float(metrics[:, 1].max()),
        max_acceleration_ratio=float(metrics[:, 2].max()),
        reference_replay_error=replay_error if method == "contact_reference" else None,
        unexpected_contacts=unexpected_total,
    )
    save(destination / "result.json", result)
    return result


def main():
    """
    Freeze and evaluate all24 drawer scenes with exact per-scene contact timing budgets.

    Parameters:
        None; five predeclared allocations and unchanged empirical calibration.
    Returns:
        None; writes120 physical runs, provenance, paired checks and completion status.
    """
    OUT.mkdir(exist_ok=False)
    cal = json.loads((BASE / "drawer_broad_retiming1/calibration.json").read_text())
    save(
        OUT / "protocol.json",
        dict(
            seeds=list(range(30019, 30250, 10)),
            methods=list(METHODS),
            budget="Exact sum of saved profile5 contact holds in each scene; both methods add250 ticks",
            primary="Native final gate at additional500ms; peaks cover the same complete physical duration",
            probe="Additional1000ms recorded, but all primary results stop at500ms",
            uniform="Native holds times common scale with protected lower bounds; largest-remainder rounding",
            shuffles="Three fixed seed permutations of unprotected contact holds; protected values unchanged",
            scope="Historical explored scenes, offline oracle-budget allocation ablation, not a deployable budget predictor",
            limits="Violations allowed; no force certification, new-policy or hardware safety claim",
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            allocator_sha256=hashlib.sha256(
                (Path(__file__).parent / "contact_advantage.py").read_bytes()
            ).hexdigest(),
        ),
    )
    started = time.monotonic()
    jobs = [(seed, method, cal) for seed in range(30019, 30250, 10) for method in METHODS]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(run, job) for job in jobs]
        for future in as_completed(pending):
            rows.append(future.result())
            save(OUT / "status.json", dict(status="running", completed=len(rows), total=len(jobs)))
    # Verify time and reset equality separately for every scene rather than comparing median budgets.
    for seed in range(30019, 30250, 10):
        group = [r for r in rows if r["seed"] == seed]
        if len({(r["prefix_ticks"], r["initial_sha256"]) for r in group}) != 1:
            raise RuntimeError("Matched budget or initial state disagreement")
    rows.sort(key=lambda row: (row["seed"], row["method"]))
    save(OUT / "results.json", rows)
    save(
        OUT / "status.json",
        dict(status="completed", runs=len(rows), wall_seconds=time.monotonic() - started),
    )
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        print(
            method,
            "success",
            sum(r["success"] for r in group),
            "force median/max",
            np.median([r["force_peak_N"] for r in group]),
            max(r["force_peak_N"] for r in group),
            "torque median",
            np.median([r["tau_norm_peak_Nm"] for r in group]),
            flush=True,
        )


if __name__ == "__main__":
    main()
