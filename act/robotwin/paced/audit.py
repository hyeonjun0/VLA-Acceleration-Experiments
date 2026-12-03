"""Independent clock/causality checks over the saved event trace."""

from collections import defaultdict
from fractions import Fraction
import json
import math


def audit(path, cfg, physics_ticks):
    with open(path) as stream:
        return audit_rows([json.loads(line) for line in stream], cfg, physics_ticks)


def audit_rows(rows, cfg, physics_ticks):
    errors = []
    clocks = defaultdict(list)
    requests = {}
    ready = {}
    adopted = {}
    physics = []
    delivered = {}
    obs = None
    latency, ages, errors_q = [], [], []
    holds = 0
    budget_mode = cfg.inference_trigger == "command_budget"
    active_id = None
    generated = {}
    delivered_commands = {}
    applied_commands = {}
    per_chunk = defaultdict(list)
    closed_segments = []
    last_actuator = None
    for r in rows:
        ev, t = r["event"], r["tick"]
        if ev.startswith("clock_"):
            clocks[ev[6:]].append(t)
        elif ev in ("camera_delivered", "state_delivered"):
            kind = ev.split("_")[0]
            delivered[kind] = r["capture_tick"]
            if not r["capture_tick"] <= r["release_tick"] == t:
                errors.append("sensor_not_causal")
        elif ev == "observation_published":
            obs = (r["camera_tick"], r["state_tick"])
            if obs != (delivered.get("camera"), delivered.get("state")):
                errors.append("observation_uses_unavailable_sensor")
        elif ev == "inference_requested":
            if budget_mode and active_id is not None:
                errors.append("inference_before_execution_budget_closed")
            if requests and t < max(v["release_tick"] for v in requests.values()):
                errors.append("overlapping_inference")
            requests[r["request_id"]] = r
            latency.append(r["measured_wall_s"])
            ages.append(r["camera_age_s"])
            if obs is None or obs[1] != r["origin_tick"] or obs[0] > t or obs[1] > t:
                errors.append("inference_observation_mismatch")
            expected_ready = t + math.ceil(Fraction(str(r["latency_s"])) * cfg.physics_hz)
            if r["release_tick"] != expected_ready:
                errors.append("inference_latency_mismatch")
        elif ev == "inference_ready":
            if r["request_id"] not in requests or requests[r["request_id"]]["release_tick"] != t:
                errors.append("premature_or_late_inference")
            ready[r["request_id"]] = t
        elif ev == "chunk_adopted":
            if r["request_id"] not in ready or ready[r["request_id"]] > t:
                errors.append("premature_adoption")
            adopted[r["request_id"]] = t
            if budget_mode and active_id is not None:
                errors.append("chunk_replaced_before_execution_budget_closed")
            active_id = r["request_id"]
        elif ev == "command_generated":
            rid = r["request_id"]
            cid = r["command_id"]
            if cid in generated:
                errors.append("duplicate_command_id")
            generated[cid] = r
            per_chunk[rid].append(cid)
            if r["execution_command_index"] != len(per_chunk[rid]):
                errors.append("execution_command_index_mismatch")
            if budget_mode and (rid != active_id or len(per_chunk[rid]) > cfg.execution_commands):
                errors.append("execution_budget_exceeded_or_inactive")
            if rid not in adopted or adopted[rid] > t:
                errors.append("command_before_adoption")
            else:
                expected_u = (
                    (t - requests[rid]["origin_tick"]) / cfg.physics_hz * cfg.speed * cfg.source_hz
                )
                if abs(expected_u - r["source_index"]) > 1e-8:
                    errors.append("trajectory_restarted_after_delay")
            errors_q.append(r["roundtrip_error"])
        elif ev == "command_delivered":
            delivered_commands[r["command_id"]] = t
            if t != r["generated_tick"] + math.ceil(
                Fraction(str(cfg.command_latency_s)) * cfg.physics_hz
            ):
                errors.append("command_transport_mismatch")
        elif ev == "actuator_applied":
            last_actuator = r
        elif ev == "command_first_applied":
            cid = r["command_id"]
            if (
                cid not in generated
                or cid in applied_commands
                or delivered_commands.get(cid, math.inf) > t
            ):
                errors.append("invalid_first_command_application")
            elif (
                last_actuator is None
                or last_actuator["tick"] != t
                or last_actuator["q"] != generated[cid]["q"]
            ):
                errors.append("applied_command_target_mismatch")
            if budget_mode and generated.get(cid, {}).get("tick") != t:
                errors.append("budget_command_not_applied_on_generation_tick")
            applied_commands[cid] = t
        elif ev == "execution_segment_closed":
            rid = r["request_id"]
            ids = per_chunk[rid]
            actual = sum(cid in applied_commands for cid in ids)
            if (
                rid != active_id
                or r["generated_commands"] != len(ids)
                or r["applied_commands"] != actual
            ):
                errors.append("execution_segment_count_mismatch")
            if r["requested_commands"] != cfg.execution_commands:
                errors.append("execution_segment_requested_budget_mismatch")
            if r["reason"] == "budget_exhausted":
                if actual != cfg.execution_commands:
                    errors.append("execution_segment_wrong_budget")
                if not ids or t <= generated[ids[-1]]["tick"] or t not in clocks["command"]:
                    errors.append("execution_segment_closed_before_last_interval")
            if r["reason"] not in ("budget_exhausted", "chunk_expired", "success", "episode_end"):
                errors.append("unknown_execution_segment_close_reason")
            closed_segments.append(r)
            active_id = None
        elif ev == "physics":
            physics.append(t)
        elif ev == "command_hold_no_valid_chunk":
            holds += 1
    if physics != list(range(1, physics_ticks + 1)):
        errors.append("physics_gap")
    if budget_mode and (set(generated) != set(applied_commands) or active_id is not None):
        errors.append("unapplied_command_or_unclosed_segment")
    for key, hz in cfg.rates.items():
        phase = Fraction(str(cfg.phases_s.get(key, 0)))
        freq = Fraction(str(hz))
        expected = []
        k = 0
        while True:
            tick = math.ceil((phase + k / freq) * cfg.physics_hz)
            if tick >= physics_ticks:
                break
            expected.append(tick)
            k += 1
        if clocks[key] != expected:
            errors.append("clock_mismatch:" + key)
    max_roundtrip = max(errors_q, default=0)
    if max_roundtrip > 1e-12:
        errors.append("delta_roundtrip_mismatch")
    max_quantization = max(
        (r["quantization_s"] for r in rows if r["event"].startswith("clock_")), default=0
    )
    if max_quantization >= 1 / cfg.physics_hz + 1e-12:
        errors.append("clock_quantization_outside_one_tick")
    return {
        "passed": not errors,
        "errors": sorted(set(errors)),
        "physics_ticks": len(physics),
        "clock_event_counts": {k: len(v) for k, v in clocks.items()},
        "inference_requests": len(requests),
        "chunks_adopted": len(adopted),
        "command_count": len(errors_q),
        "hold_events": holds,
        "max_quantization_s": max_quantization,
        "max_delta_roundtrip_error": max_roundtrip,
        "max_camera_age_at_inference_s": max(ages, default=None),
        "inference_wall_mean_s": sum(latency) / len(latency) if latency else None,
        "inference_wall_max_s": max(latency, default=None),
        "inference_trigger": cfg.inference_trigger,
        "observed_inference_hz": len(requests) * cfg.physics_hz / physics_ticks,
        "distinct_applied_commands": len(applied_commands),
        "closed_execution_segments": len(closed_segments),
        "full_budget_segments": sum(r["reason"] == "budget_exhausted" for r in closed_segments),
        "expired_segments": sum(r["reason"] == "chunk_expired" for r in closed_segments),
        "per_segment_actual_k": [r["applied_commands"] for r in closed_segments],
    }
