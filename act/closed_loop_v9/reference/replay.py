from pathlib import Path
import argparse, json, random, time, traceback, math
import numpy as np
import gymnasium as gym, robocasa
from common import REV, atomic, restore_initial, matched_environment, physics_step, limits, plain
from timing import command_ticks, sample_goals, action_vector

EVENT_KEYS = ["action.gripper_close", "action.control_mode"]


def bits(action):
    return tuple(bool(np.asarray(action[k]).reshape(-1)[0] >= 0.5) for k in EVENT_KEYS)


def event_schedule(actions, source_hz, speed, physics_hz):
    events = {}
    previous = None
    for i, a in enumerate(actions):
        b = bits(a)
        if b != previous:
            tick = math.ceil(i / source_hz / speed * physics_hz - 1e-10)
            if tick in events:
                raise ValueError("Infeasible discrete event collision")
            events[tick] = dict(index=i, bits=b, ideal_time=i / source_hz / speed)
        previous = b
    return events


class DirectGoals:
    """Apply already-decoded goals without mutating base velocity or reapplying deltas."""

    def __init__(self, n):
        self.cc = n.robots[0].composite_controller
        self.original = self.cc.set_goal
        self.current = None
        self.mode = False
        for c in self.cc.part_controllers.values():
            for k in ["interpolator", "interpolator_pos", "interpolator_ori"]:
                assert getattr(c, k, None) is None, "Unsupported internal interpolator"
        self.cc.set_goal = self.set_goal

    def set_goal(self, action):
        for name, fields in self.current.items():
            c = self.cc.part_controllers[name]
            if hasattr(c, "set_goal_update_mode"):
                c.set_goal_update_mode("desired" if self.mode else "achieved")
            for k, v in fields.items():
                setattr(c, k, np.asarray(v).copy())

    def close(self):
        self.cc.set_goal = self.original


def replay(source, output, hz, speed, sanity=False):
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((source / "summary.json").read_text())
    actions = json.loads((source / "actions.json").read_text())
    goals = json.loads((source / "controller_goals.json").read_text())
    seed = summary["seed"]
    random.seed(seed)
    np.random.seed(seed)
    env = hook = None
    start_wall = time.perf_counter()
    result = dict(
        task=summary["task"],
        seed=seed,
        f_cmd=hz,
        speed=speed,
        scope="frozen_resolved_goals",
        sanity=sanity,
        source=str(source),
        implementation_revision=REV,
        policy_backend=summary["backend"],
        fallback_chunks=0,
        inference_latency_mode="no_inference_in_replay",
        event_clock_hz=500,
        K=None,
        resource_cohort="parallel4_one_per_gpu_cpu4",
    )
    atomic(output / "status.json", dict(result, status="running"))
    try:
        env = matched_environment(summary["task"], seed, source)
        w = env.unwrapped
        n = w.env
        data = n.sim.data._data
        result.update(w._scene_match)
        result.update(restore_initial(n, source))
        for name, o in n._observables.items():
            if name.endswith("_image"):
                o.set_enabled(False)
        dt = float(n.sim.model._model.opt.timestep)
        ph = round(1 / dt)
        sh = 1 / summary["control_timestep"]
        native_ticks = round(ph / sh)
        duration = len(actions) / sh / speed
        budget = summary["official_horizon"] / sh
        end_tick = round((duration if sanity else budget) / dt)
        last_deadline = math.ceil((len(actions) - 1) / sh / speed * hz - 1e-10) / hz
        command_end = min(
            end_tick,
            max(math.ceil(duration / dt - 1e-10), math.ceil(last_deadline / dt - 1e-10) + 1),
        )
        cmdticks = set(command_ticks(hz, ph, command_end))
        schedule = event_schedule(actions, sh, speed, ph)
        hook = DirectGoals(n)
        current = None
        current_bits = None
        event_goal = None
        last_event_index = -1
        vec = None
        command_log = []
        event_log = []
        states = []
        times = []
        successes = []
        qpos = []
        qvel = []
        physical_times = []
        start = float(data.time)
        first = None
        for tick in range(end_tick):
            command_due = tick in cmdticks
            event_due = tick in schedule
            if command_due:
                ideal_time = len(command_log) / hz
                current, index, weight = sample_goals(goals, ideal_time * speed, sh, speed)
                vec = action_vector(w, actions[index])
                command_log.append(
                    dict(tick=tick, ideal_time=ideal_time, source_index=index, weight=weight)
                )
            if event_due:
                event = schedule[tick]
                idx = event["index"]
                last_event_index = idx
                current_bits = event["bits"]
                event_goal = {k: fields for k, fields in goals[idx].items() if "gripper" in k}
                event_log.append(
                    dict(
                        tick=tick,
                        source_index=idx,
                        bits=current_bits,
                        ideal_time=event["ideal_time"],
                        delay=tick * dt - event["ideal_time"],
                    )
                )
            if command_due or event_due:
                # An off-grid event modifies only gripper/mode, preserving continuous targets.
                if event_due or last_event_index > index:
                    for part, fields in event_goal.items():
                        current[part] = {k: np.asarray(v).copy() for k, v in fields.items()}
                hook.current = current
                hook.mode = current_bits[1]
            physics_step(n, vec.copy(), command_due or event_due)
            now = float(data.time) - start
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
            physical_times.append(now)
            if (tick + 1) % native_ticks == 0 or tick + 1 == end_tick:
                n.timestep += 1
                n.cur_time = float(data.time)
                n._post_action(vec)
                success = bool(n._check_success())
                if success and first is None:
                    first = now
                states.append(np.r_[data.qpos.copy(), data.qvel.copy()])
                times.append(now)
                successes.append(success)
                if success and not sanity:
                    break
        expected = [list(e["bits"]) for t, e in schedule.items() if t <= tick]
        actual = [list(e["bits"]) for e in event_log]
        parity = None
        if sanity and hz == sh and speed == 1:
            reference = np.load(source / "trace.npz")["states"]
            assert reference.shape == np.asarray(states).shape
            parity = float(np.max(np.abs(reference - states)))
        elapsed = float(data.time) - start
        checks = dict(
            initial_state_equal=True,
            scene_equal=True,
            finite=bool(np.isfinite(states).all()),
            event_sequence_preserved=expected == actual,
            event_timing_ok=all(-1e-9 <= e["delay"] <= dt + 1e-9 for e in event_log),
            duration_ok=abs(elapsed - duration) <= dt + 1e-8
            if sanity
            else elapsed <= budget + dt + 1e-8,
            native_parity_ok=parity is None or parity <= 1e-8,
        )
        result.update(
            status="completed",
            audit_passed=all(checks.values()),
            checks=checks,
            success=any(successes),
            first_success_sim_s=first,
            simulated_seconds=elapsed,
            reference_prefix_duration_s=duration,
            time_budget_s=budget,
            native_max_state_difference=parity,
            command_count=len(command_log),
            event_count=len(event_log),
            off_grid_events=sum(e["tick"] not in cmdticks for e in event_log),
            expected_event_states=expected,
            applied_event_states=actual,
            constraints=limits(n, qpos, qvel, physical_times),
            tracking_tolerance_certified=False,
        )
        np.savez_compressed(
            output / "trace.npz",
            states=states,
            time=times,
            success=successes,
            qpos=qpos,
            qvel=qvel,
            physics_time=physical_times,
        )
        atomic(output / "commands.json", command_log)
        atomic(output / "events.json", event_log)
    except Exception:
        result.update(status="technical_error", audit_passed=False, error=traceback.format_exc())
    finally:
        if hook:
            hook.close()
        if env:
            env.close()
    result["wall_seconds"] = time.perf_counter() - start_wall
    atomic(output / "status.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hz", type=int, default=20)
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--sanity", action="store_true")
    a = p.parse_args()
    r = replay(a.source, a.output, a.hz, a.speed, a.sanity)
    raise SystemExit(0 if r.get("audit_passed") else 1)
