"""Causal source-clock decoding; same-anchor lookahead, corrected at each source knot.

Unlike frozen replay this is feedback execution, not an oracle fixed geometric path.
20 Hz/s=1 must reproduce the native decoder before this revision is admitted.
"""

from pathlib import Path
import json, random, time, traceback, copy, math
import numpy as np
import gymnasium as gym, robocasa
from common import (
    atomic,
    goals,
    plain,
    restore_initial,
    matched_environment,
    infer,
    limits,
    STATE_FIELDS,
    REV,
)
from timing import action_vector, sample_goals, command_ticks
from replay import DirectGoals, bits


class CausalDecoder:
    def __init__(self, n, wrapper, hook):
        self.n = n
        self.wrapper = wrapper
        self.hook = hook

    def decode(self, action, next_action):
        # Called after step1 at each source knot, so achieved anchors are current.
        self.hook.original(action_vector(self.wrapper, action))
        current = goals(self.n)
        saved = {
            name: {k: copy.deepcopy(getattr(c, k)) for k in STATE_FIELDS if hasattr(c, k)}
            for name, c in self.hook.cc.part_controllers.items()
        }
        grippers = {
            k: copy.deepcopy(g.current_action)
            for k, g in self.hook.cc.grippers.items()
            if hasattr(g, "current_action")
        }
        self.hook.original(action_vector(self.wrapper, next_action))
        forecast = goals(self.n)
        for name, fields in saved.items():
            for k, v in fields.items():
                setattr(self.hook.cc.part_controllers[name], k, v)
        for k, v in grippers.items():
            self.hook.cc.grippers[k].current_action = v
        return current, forecast


def episode(policy, source, output, hz, K, speed, validate=False):
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw_chunks").mkdir()
    ref = json.loads((source / "summary.json").read_text())
    seed = ref["seed"]
    random.seed(seed)
    np.random.seed(seed)
    source_actions = json.loads((source / "actions.json").read_text()) if validate else None
    wall = time.perf_counter()
    env = hook = None
    result = dict(
        task=ref["task"],
        seed=seed,
        f_cmd=hz,
        K=K,
        speed=speed,
        policy_backend="gpu_bfloat16_flash",
        scope="native_decoder_validation" if validate else "closed_loop_causal_retiming",
        implementation_revision=REV + "_causal_anchor_v1",
        inference_latency_mode="pause_sim",
        f_src=20,
        f_phys=500,
        event_clock_hz=500,
        observation_hz=20,
        resource_cohort="parallel4_one_per_gpu_cpu4",
        method="B0" if speed == 1 else "B1_causal",
        fallback_chunks=0,
        geometric_path_preservation="not_claimed_feedback_anchor_corrections",
        source=str(source),
    )
    atomic(output / "status.json", dict(result, status="running"))
    try:
        env = matched_environment(ref["task"], seed, source)
        w = env.unwrapped
        n = w.env
        d = n.sim.data._data
        result.update(w._scene_match)
        result.update(restore_initial(n, source))
        obs = w.get_observation(n._get_observations(force_update=True))
        obs_tick = 0
        dt = 0.002
        budget = ref["official_horizon"] * 0.05
        end_tick = round((len(source_actions) * 0.05 if validate else budget) / dt)
        cmdticks = set(command_ticks(hz, 500, end_tick))
        hook = DirectGoals(n)
        decoder = CausalDecoder(n, w, hook)
        commands = []
        events = []
        resolutions = []
        inferences = []
        qpos = []
        qvel = []
        times = []
        states = []
        check_times = []
        successes = []
        chunk = None
        epoch = 0.0
        si = -1
        current = None
        forecast = None
        held = None
        vec = None
        last_bits = None
        first = None
        calls = 0
        start = float(d.time)
        for tick in range(end_tick):
            due = tick in cmdticks
            new_chunk = False
            if due and (validate and chunk is None or not validate and len(commands) % K == 0):
                if validate:
                    chunk = source_actions
                    epoch = 0.0
                else:
                    values, latency = infer(policy, obs, seed, calls)
                    np.savez_compressed(output / "raw_chunks" / f"chunk_{calls:04d}.npz", **values)
                    chunk = [{k: np.asarray(v)[i] for k, v in values.items()} for i in range(16)]
                    epoch = len(commands) / hz
                    inferences.append(
                        dict(
                            call=calls,
                            tick=tick,
                            observation_tick=obs_tick,
                            observation_age_s=(tick - obs_tick) * dt,
                            wall_seconds=latency,
                        )
                    )
                    calls += 1
                si = -1
                new_chunk = True
            progress = (tick * dt - epoch) * speed * 20
            target_index = min(int(math.floor(progress + 1e-9)), len(chunk) - 1)
            if n.lite_physics:
                n.sim.step1()
            else:
                n.sim.forward()
            source_due = target_index != si
            if source_due:
                assert target_index == si + 1, "Unexpected source-index skip"
                si = target_index
                # Desired-mode anchors must be the last source goal, not an intermediate sample.
                if current is not None and not new_chunk:
                    for part, fields in current.items():
                        for k, v in fields.items():
                            setattr(hook.cc.part_controllers[part], k, np.asarray(v).copy())
                current, forecast = decoder.decode(chunk[si], chunk[min(si + 1, len(chunk) - 1)])
                b = bits(chunk[si])
                ideal = epoch + si / (20 * speed)
                if b != last_bits:
                    events.append(
                        dict(
                            tick=tick,
                            chunk=max(0, calls - 1),
                            source_index=si,
                            bits=b,
                            ideal_time=ideal,
                            delay=tick * dt - ideal,
                        )
                    )
                last_bits = b
                hook.mode = b[1]
                resolutions.append(
                    dict(tick=tick, chunk=max(0, calls - 1), source_index=si, goals=plain(current))
                )
            if due:
                fraction = max(0.0, min(progress - si, 1.0)) if si < len(chunk) - 1 else 0.0
                held, _, _ = sample_goals([current, forecast], fraction, 1, speed)
                vec = action_vector(w, chunk[si])
                commands.append(
                    dict(
                        tick=tick,
                        ideal_time=(len(commands) / hz),
                        chunk=max(0, calls - 1),
                        source_index=si,
                        weight=fraction,
                        goals=plain(held),
                    )
                )
            # Gripper motor ramp follows the source clock; no repeated normalized delta.
            for part, fields in current.items():
                if "gripper" in part:
                    held[part] = {k: np.asarray(v).copy() for k, v in fields.items()}
            hook.current = held
            # Restore held continuous goals after source decoding if no command is due.
            hook.set_goal(vec)
            n._pre_action(vec.copy(), policy_step=due or source_due)
            if n.lite_physics:
                n.sim.step2()
            else:
                n.sim.step()
            n._update_observables()
            now = float(d.time) - start
            qpos.append(d.qpos.copy())
            qvel.append(d.qvel.copy())
            times.append(now)
            if (tick + 1) % 25 == 0 or tick + 1 == end_tick:
                n.timestep += 1
                n.cur_time = float(d.time)
                n._post_action(vec)
                success = bool(n._check_success())
                states.append(np.r_[d.qpos.copy(), d.qvel.copy()])
                check_times.append(now)
                successes.append(success)
                if success and first is None:
                    first = now
                # Reuse the observation cache sampled by the environment at fixed 20 Hz.
                obs = w.get_observation(n._get_observations())
                obs_tick = tick + 1
                if (tick + 1) % 500 == 0:
                    atomic(
                        output / "status.json",
                        dict(
                            result,
                            status="running",
                            simulated_seconds=now,
                            inference_count=calls,
                            wall_seconds=time.perf_counter() - wall,
                        ),
                    )
                if success and not validate:
                    break
        parity = None
        if validate:
            expected = np.load(source / "trace.npz")["states"]
            assert expected.shape == np.asarray(states).shape
            parity = float(np.max(np.abs(expected - states)))
        checks = dict(
            finite=bool(np.isfinite(states).all()),
            native_parity=parity is None or parity <= 1e-8,
            source_knots_not_skipped=True,
            event_timing=all(-1e-9 <= e["delay"] <= dt + 1e-8 for e in events),
            observation_age=all(0 <= i["observation_age_s"] <= 0.05 + dt for i in inferences),
        )
        result.update(
            status="completed",
            audit_passed=all(checks.values()),
            checks=checks,
            success=any(successes),
            first_success_sim_s=first,
            simulated_seconds=float(d.time) - start,
            native_max_state_difference=parity,
            command_count=len(commands),
            inference_count=calls,
            event_count=len(events),
            constraints=limits(n, qpos, qvel, times),
        )
        np.savez_compressed(
            output / "trace.npz",
            states=states,
            time=check_times,
            success=successes,
            qpos=qpos,
            qvel=qvel,
            physics_time=times,
        )
        atomic(output / "commands.json", commands)
        atomic(output / "events.json", events)
        atomic(output / "source_resolutions.json", resolutions)
        atomic(output / "inferences.json", inferences)
    except Exception:
        result.update(status="technical_error", audit_passed=False, error=traceback.format_exc())
    finally:
        if hook:
            hook.close()
        if env:
            env.close()
    result["wall_seconds"] = time.perf_counter() - wall
    atomic(output / "status.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--hz", type=int, default=20)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--speed", type=float, default=1)
    a = p.parse_args()
    from common import load_policy

    r = episode(
        None if a.validate else load_policy(), a.source, a.output, a.hz, a.K, a.speed, a.validate
    )
    raise SystemExit(0 if r.get("audit_passed") else 1)
