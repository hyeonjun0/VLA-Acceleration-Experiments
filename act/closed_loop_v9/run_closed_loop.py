"""Actual GR00T inference from executed observations; bounded causal chunk control."""

from pathlib import Path
import sys, json, time, hashlib, os, traceback, argparse, copy
import numpy as np
from chunk_plant import ChunkPlant
from chunk_planner import plan_current_chunk
from causality import command_tick, guarded_open
from common import load_policy, infer, atomic
from refresh_schedule import next_deadline, refresh_allowed

ROOT = Path(__file__).resolve().parent


def digest_observation(obs):
    hasher = hashlib.sha256()
    for key, value in sorted(obs.items()):
        hasher.update(key.encode())
        array = np.asarray(value)
        hasher.update(str(array.shape).encode())
        hasher.update(str(array.dtype).encode())
        hasher.update(array.tobytes() if array.dtype.kind not in "OUS" else str(value).encode())
    return hasher.hexdigest()


def run(args, policy=None):
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw_chunks").mkdir()
    meta = json.loads((ROOT / "protocol.json").read_text())
    gates_path = ROOT / "paired_initial_gates.json"
    if gates_path.is_file():
        meta.update(json.loads(gates_path.read_text())[f"{args.task}/{args.seed}"])
    meta.update(getattr(args, "initial_gate", {}))
    start = time.perf_counter()
    plant = None
    result = dict(
        status="running",
        success=False,
        task=args.task,
        seed=args.seed,
        method=args.method,
        hz=args.hz,
        K_command_intervals=args.K,
        H=16,
        max_speed=args.speed,
        revision="causal_current_chunk_v9_endpoint_aligned_native_envelope",
        mode="live_GR00T_closed_loop",
        source_reference_hz=20,
        physics_hz=500,
        periodic_replan_s=0.1,
        contact_triggered_replanning=True,
        preview_horizon_s=0.2,
        early_policy_refresh_on_infeasible=args.method == "adaptive",
        refresh_max_per_period=1,
        future_policy_calls_in_preview=0,
        full_episode_reference_used=False,
        inference_latency_mode="pause_sim",
        planning_latency_mode="pause_sim",
        resource=dict(
            pid=os.getpid(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            cuda=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
    )
    result["code_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in meta["core_sha256"]
    }
    atomic(out / "status.json", result)
    plans = []
    inferences = []
    last_h = None
    branch_error = 0.0
    stop = "official_time_budget"
    trigger = "initial_chunk"
    refresh_requested = False
    refresh_events = []
    used_refresh_deadlines = set()
    last_inference_tick = 0
    try:
        scene = ROOT / "scenes" / args.task / f"seed_{args.seed}"
        cal = json.loads((ROOT / "calibrations" / f"{args.task}.json").read_text())
        if policy is None:
            policy = load_policy()
        # Match the comparison cohort: initialize the model before resetting
        # environment/random state and sampling the initial observation.
        plant = ChunkPlant(scene, args.task, args.seed, args.hz, cal)
        atomic(out / "calibration.json", cal)
        atomic(out / "visual_material_repairs.json", plant.visual_material_repairs)
        atomic(
            out / "geometry.json",
            dict(
                site_id=plant.sensor.site,
                target_geom_ids=plant.sensor.target_geoms,
                hand_geom_ids=plant.sensor.hand_geoms,
                nmocap=plant.m.nmocap,
            ),
        )
        max_ticks = round(meta["tasks"][args.task]["official_horizon"] * 0.05 / 0.002)
        calls = 0
        last_chunk = 0
        next_periodic = 0
        last_progress = 0
        while plant.live["tick"] < max_ticks:
            c = plant.live
            if (
                refresh_requested
                or c["chunk"] is None
                or c["tick"] >= c["deadline"]
                or c["phase"] >= len(c["chunk"]) + int(c["entry_bridge"])
            ):
                inference_reason = (
                    "current_chunk_infeasible"
                    if refresh_requested
                    else ("initial" if calls == 0 else "scheduled")
                )
                obs = plant.observe()
                obs_tick = c["tick"]
                obs_hash = digest_observation(obs)
                if calls == 0 and meta.get("initial_observation_sha256"):
                    if obs_hash != meta["initial_observation_sha256"]:
                        raise RuntimeError(
                            "Initial observation differs from paired controls: " + obs_hash
                        )
                policy_obs = copy.deepcopy(obs)
                values, latency = infer(policy, policy_obs, args.seed, calls)
                policy_input_mutated = digest_observation(policy_obs) != obs_hash
                if calls == 0 and meta.get("initial_chunk_content_sha256"):
                    if digest_observation(values) != meta["initial_chunk_content_sha256"]:
                        raise RuntimeError(
                            "Initial live policy output differs from paired controls"
                        )
                chunk = [
                    {key: np.asarray(value)[i] for key, value in values.items()} for i in range(16)
                ]
                np.savez_compressed(out / "raw_chunks" / f"chunk_{calls:04d}.npz", **values)
                deadline = min(max_ticks, next_deadline(c["tick"], args.K, args.hz))
                if deadline <= c["tick"]:
                    raise RuntimeError("Inference schedule lagged behind current state")
                plant.put_live_chunk(chunk, calls, deadline)
                (out / "observations").mkdir(exist_ok=True)
                np.savez_compressed(out / "observations" / f"observation_{calls:04d}.npz", **obs)
                inferences.append(
                    dict(
                        call=calls,
                        reason=inference_reason,
                        policy_input_mutated=policy_input_mutated,
                        tick=obs_tick,
                        observation_tick=obs_tick,
                        observation_age_s=0.0,
                        observation_sha256=obs_hash,
                        wall_seconds=latency,
                        chunk_deadline_tick=deadline,
                        observation_field_sha256={
                            key: digest_observation({key: value}) for key, value in obs.items()
                        },
                        chunk_content_sha256=digest_observation(values),
                    )
                )
                calls += 1
                last_h = None
                trigger = "early_policy_refresh" if refresh_requested else "new_chunk"
                next_periodic = c["tick"]
                last_inference_tick = obs_tick
                refresh_requested = False
                atomic(out / "inferences.json", inferences)
                atomic(out / "camera_audit.json", plant.camera_audit)
            c = plant.live
            if args.method == "adaptive":
                decision, expected = plan_current_chunk(plant, args.speed, last_h)
                decision["trigger"] = trigger
                plans.append(decision)
                atomic(out / "plans.json", plans)
                atomic(out / "latest_decision.json", decision)
                if not decision["feasible"]:
                    if refresh_allowed(
                        c["tick"],
                        last_inference_tick,
                        c["deadline"],
                        used_refresh_deadlines,
                        args.hz,
                    ):
                        used_refresh_deadlines.add(c["deadline"])
                        refresh_requested = True
                        refresh_events.append(
                            dict(
                                tick=c["tick"],
                                old_chunk_id=c["chunk_id"],
                                age_ticks=c["tick"] - last_inference_tick,
                                unchanged_deadline=c["deadline"],
                                reason="no_feasible_tested_current_chunk_schedule",
                                rejected_constraints=sorted(
                                    {k for t in decision["trials"] for k in t.get("violations", {})}
                                ),
                            )
                        )
                        atomic(out / "refresh_events.json", refresh_events)
                        continue  # Actual state has not advanced. Fresh sensing precedes the policy call.
                    stop = (
                        "no_feasible_current_chunk_schedule_after_bounded_refresh"
                        if c["deadline"] in used_refresh_deadlines
                        else "no_feasible_current_chunk_schedule"
                    )
                    break
                h = decision["h"]
                last_h = h if h is not None else last_h
                take = min(50, c["deadline"] - c["tick"], max_ticks - c["tick"])
                before_tick = c["tick"]
                before_phase = c["phase"]
                actual = plant.window(h, take, record=True, interrupt=True, enforce=True)
                states = np.array(actual["states"])
                if len(states):
                    error = float(np.max(abs(states - np.array(expected[: len(states)]))))
                    branch_error = max(branch_error, error)
                    if error > 1e-8:
                        raise RuntimeError("Predicted/actual state mismatch: " + str(error))
                decision.update(
                    executed_ticks=len(states),
                    end_tick=plant.live["tick"],
                    execution_stop=actual["stop"],
                    branch_error=branch_error,
                )
                if actual["margin"] < -1e-9:
                    stop = "executed_constraint_violation"
                    break
                trigger = "contact_event" if actual["event"] else "periodic"
                if plant.live["phase"] > before_phase + 1e-10:
                    last_progress = plant.live["tick"]
                if plant.live["tick"] == before_tick:
                    raise RuntimeError("No physics executed")
                if plant.live["tick"] - last_progress >= 500:
                    stop = "stalled_no_progress_1s"
                    break
            else:
                h = 0.05 / args.speed
                plant.window(
                    h,
                    min(c["deadline"] - c["tick"], max_ticks - c["tick"]),
                    record=True,
                    interrupt=False,
                    enforce=False,
                )
            if plant.live["success"]:
                stop = "success"
                break
            atomic(out / "plans.json", plans)
            heartbeat = dict(
                status="running",
                simulated_seconds=plant.live["tick"] * 0.002,
                inference_count=calls,
                decision_count=len(plans),
                chunk_id=plant.live["chunk_id"],
                phase=plant.live["phase"],
                mode=plant.contact_modes.mode,
                executed_violation_ticks=sum(bool(r["constraint_violation"]) for r in plant.rows),
                branch_error=branch_error,
                hold_decisions=sum(bool(d.get("hold")) for d in plans),
                wall_seconds=time.perf_counter() - start,
            )
            atomic(out / "heartbeat.json", heartbeat)
            print("PROGRESS", json.dumps(heartbeat), flush=True)
            if (
                args.max_inferences
                and calls >= args.max_inferences
                and plant.live["tick"] >= plant.live["deadline"]
            ):
                stop = "diagnostic_inference_limit"
                break
        result.update(
            status="completed",
            success=plant.live["success"],
            stop_reason=stop,
            simulated_seconds=plant.live["tick"] * 0.002,
            inference_count=len(inferences),
            decision_count=len(plans),
            inference_seconds=sum(i["wall_seconds"] for i in inferences),
            planning_seconds=sum(p["seconds"] for p in plans),
            branch_error=branch_error,
            hold_decisions=sum(bool(d.get("hold")) for d in plans),
            entry_bridge_count=sum(
                bool(d.get("boundary_bridge", {}).get("accepted")) for d in plans
            ),
            backup_fallback_count=0,
            early_policy_refresh_count=len(refresh_events),
            early_policy_refresh_events=refresh_events,
            contact_events=plant.mode_events,
            visual_material_repairs=plant.visual_material_repairs,
            frame_roundoff_tolerance=dict(max_gray_level=1, max_channel_fraction=0.001),
            constraints_enforced=args.method == "adaptive",
            initial=plant.initial,
            scene=plant.scene,
            numerical_warnings=[int(w.number) for w in plant.d.warning if w.number],
        )
    except Exception:
        result.update(status="technical_error", error=traceback.format_exc())
    finally:
        atomic(out / "inferences.json", inferences)
        atomic(out / "plans.json", plans)
        atomic(out / "refresh_events.json", refresh_events)
        if plant:
            atomic(out / "commands.json", plant.commands)
            atomic(out / "camera_audit.json", getattr(plant, "camera_audit", []))
            if hasattr(plant, "camera_failure"):
                atomic(out / "camera_failure.json", plant.camera_failure)
            if plant.rows:
                np.savez_compressed(
                    out / "signals.npz",
                    **{
                        k: np.array([r[k] for r in plant.rows])
                        for k in plant.rows[0]
                        if k != "profile"
                    },
                )
                np.savez_compressed(
                    out / "trace.npz", qpos=np.array(plant.qpos), qvel=np.array(plant.qvel)
                )
                result["executed_violation_ticks"] = sum(
                    bool(r["constraint_violation"]) for r in plant.rows
                )
            plant.close()
        from render_cleanup import cleanup_events

        result["renderer_cleanup_events"] = cleanup_events.copy()
        result["wall_seconds"] = time.perf_counter() - start
        atomic(out / "status.json", result)
        atomic(out / "heartbeat.json", result)
        print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="OpenCabinet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hz", type=int, default=30)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--speed", type=float, default=1.5)
    p.add_argument("--method", choices=["linear", "adaptive"], default="adaptive")
    p.add_argument("--output", required=True)
    p.add_argument("--max-inferences", type=int, default=0)
    a = p.parse_args()
    sys.addaudithook(guarded_open)
    r = run(a)
    raise SystemExit(1 if r["status"] == "technical_error" else 0)
