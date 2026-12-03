# =============================================================================
# Module: robust_scheduling.robocasa_retiming
# Purpose: Replay resolved native targets with positive integer physics durations
# =============================================================================
import argparse
import json
import random
import difflib
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
import robocasa
from robocasa_baseline import BASE, save_json, controller_goals


from robocasa_timing import (
    duration_ticks,
    GoalReplay,
    canonical_scene_xml,
    balanced_holds,
    protected_uniform_holds,
)
from robocasa_contact import ContactTrace


def discard_replay_observation(raw):
    """
    Omit unused observations only for camera-free frozen-goal diagnostics.

    Parameters:
        raw: Native observation dictionary; no policy consumes it in replay.
    Returns:
        Empty dictionary.
    """
    return {}


def replay(
    source,
    output,
    factor,
    contact_aware=False,
    matched_ticks=None,
    protect_events=False,
    record_video=True,
    terminal_max_s=0.0,
):
    """
    Execute one archived command sequence from a verified identical reset.

    Parameters:
        source: One completed native baseline episode.
        output: Fresh replay destination.
        factor: Positive duration multiplier.
        contact_aware: Oracle contact-gated timing pilot, not force-constrained optimization.
        matched_ticks: Optional total time budget for a uniform-duration control comparison.
        protect_events: Match native gripper/mode-transition and final-command holds.
        record_video: Render policy views; disabling changes only unused replay observations.
        terminal_max_s: Common additional hold budget, checked at native20Hz task updates.
    Returns:
        Measured timing, success and native-replay state error.
    """
    metadata = json.loads((source / "summary.json").read_text())
    actions = json.loads((source / "actions.json").read_text())
    goals = json.loads((source / "controller_goals.json").read_text())
    reference = np.load(source / "trace.npz")["states"]
    output.mkdir(parents=True, exist_ok=False)
    random.seed(metadata["seed"])
    np.random.seed(metadata["seed"])
    env = gym.make(
        "robocasa/" + metadata["task"], split="target", seed=metadata["seed"], enable_render=True
    )
    writer, adapter, contact_trace = None, None, None
    try:
        obs, _ = env.reset(seed=metadata["seed"])
        native = env.unwrapped.env
        model, data = native.sim.model._model, native.sim.data._data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        initial = np.empty(mujoco.mj_stateSize(model, spec))
        mujoco.mj_getState(model, data, initial, spec)
        expected = np.load(source / "initial_state.npy")
        # Fail closed rather than quietly comparing different sampled scenes.
        if not np.array_equal(initial, expected):
            raise ValueError("Initial integration state differs from baseline")
        if canonical_scene_xml(native.sim.model.get_xml()) != canonical_scene_xml(
            (source / "scene.xml").read_text()
        ):
            (output / "scene_difference.txt").write_text(
                "\n".join(
                    difflib.unified_diff(
                        (source / "scene.xml").read_text().splitlines(),
                        native.sim.model.get_xml().splitlines(),
                    )
                )
            )
            raise ValueError("Initial scene XML differs from baseline; see scene_difference.txt")
        native_ticks = int(native.control_timestep / native.model_timestep)
        ticks = duration_ticks(native_ticks, factor)
        native.control_timestep = ticks * native.model_timestep
        adapter = GoalReplay(native)
        contact_trace = ContactTrace(native)
        if record_video:
            writer = imageio.get_writer(output / "replay.mp4", fps=20, codec="libx264", quality=7)
        else:
            # Policy inference is absent in frozen replay; camera work can be omitted.
            for name, observable in native._observables.items():
                if name.endswith("_image"):
                    observable.set_enabled(False)
            env = env.unwrapped
            env.get_observation = discard_replay_observation
        states, successes, times, holds = [], [], [], []
        start = float(data.time)
        next_video_time = 0.0
        matched = balanced_holds(len(actions), matched_ticks) if matched_ticks is not None else None
        if protect_events:
            protected = {len(actions) - 1}
            for index in range(1, len(actions)):
                if any(
                    actions[index][key] != actions[index - 1][key]
                    for key in ("action.gripper_close", "action.control_mode")
                ):
                    protected.add(index)
            matched = protected_uniform_holds(len(actions), matched_ticks, protected, native_ticks)
        for index, action in enumerate(actions):
            adapter.current = goals[index]
            hold_ticks = matched[index] if matched is not None else ticks
            # The pilot protects detected loading and discrete gripper/mode events.
            if contact_aware:
                recent_load = max(
                    (row[1] for row in contact_trace.rows[-native_ticks:]), default=0.0
                )
                event = index == len(actions) - 1
                if index:
                    event |= any(
                        action[key] != actions[index - 1][key]
                        for key in ("action.gripper_close", "action.control_mode")
                    )
                if recent_load > 0.5 or event:
                    hold_ticks = native_ticks
            native.control_timestep = float(
                np.nextafter(hold_ticks * native.model_timestep, np.inf)
            )
            if int(native.control_timestep / native.model_timestep) != hold_ticks:
                raise ValueError("Physics duration rounding mismatch")
            holds.append(hold_ticks)
            obs, _, _, _, info = env.step({key: np.asarray(value) for key, value in action.items()})
            states.append(np.r_[data.qpos.copy(), data.qvel.copy()])
            successes.append(bool(info["success"]))
            times.append(float(data.time) - start)
            # Frame sampling follows simulation time, not accelerated command count.
            if writer is not None and times[-1] + 1e-9 >= next_video_time:
                frame = np.concatenate(
                    [
                        obs["video." + name]
                        for name in [
                            "robot0_agentview_left",
                            "robot0_agentview_right",
                            "robot0_eye_in_hand",
                        ]
                    ],
                    axis=1,
                )
                writer.append_data(frame)
                next_video_time += 0.05
            if index % 32 == 0:
                print(metadata["task"], factor, index, successes[-1], flush=True)
        prefix_duration = times[-1]
        prefix_success = any(successes)
        terminal_steps = 0
        adapter.hold_existing_goal = True
        native.control_timestep = metadata["control_timestep"]
        # Preserve20Hz environment/task-state updates; never reapply a relative command.
        for _ in range(int(round(terminal_max_s / native.control_timestep))):
            if any(successes):
                break
            obs, _, _, _, info = env.step(
                {key: np.asarray(value) for key, value in actions[-1].items()}
            )
            terminal_steps += 1
            states.append(np.r_[data.qpos.copy(), data.qvel.copy()])
            successes.append(bool(info["success"]))
            times.append(float(data.time) - start)
            if writer is not None:
                frame = np.concatenate(
                    [
                        obs["video." + name]
                        for name in [
                            "robot0_agentview_left",
                            "robot0_agentview_right",
                            "robot0_eye_in_hand",
                        ]
                    ],
                    axis=1,
                )
                writer.append_data(frame)
        summary = dict(
            task=metadata["task"],
            seed=metadata["seed"],
            mode="frozen_resolved_goals",
            prefix_success=prefix_success,
            prefix_duration_s=prefix_duration,
            terminal_hold_steps=terminal_steps,
            terminal_hold_s=times[-1] - prefix_duration,
            terminal_max_s=terminal_max_s,
            video_recorded=record_video,
            requested_duration_factor=factor,
            native_ticks=native_ticks,
            ticks=ticks,
            protected_events=protect_events,
            matched_total_ticks=matched_ticks,
            contact_aware=contact_aware,
            contact_torque_threshold_Nm=0.5 if contact_aware else None,
            holds=holds,
            simulated_seconds=times[-1],
            success=any(successes),
            final_success=successes[-1],
            first_success_seconds=next((t for t, s in zip(times, successes) if s), None),
            initial_state_equal=True,
            initial_xml_semantically_equal=True,
            initial_xml_byte_equal=native.sim.model.get_xml() == (source / "scene.xml").read_text(),
            max_state_difference=float(
                np.max(np.abs(np.asarray(states[: len(reference)]) - reference))
            ),
            native_success=metadata["success"],
            native_seconds=metadata["simulated_seconds"],
            caveat="Open-loop frozen native goals; not closed-loop model re-evaluation.",
        )
        summary["peak_arm_contact_torque_Nm"] = max(row[1] for row in contact_trace.rows)
        summary["peak_individual_arm_contact_force_N"] = max(row[2] for row in contact_trace.rows)
        np.save(output / "contact_trace.npy", contact_trace.rows)
        save_json(output / "summary.json", summary)
        np.savez_compressed(output / "trace.npz", states=states, success=successes, time=times)
        print("RESULT", json.dumps(summary), flush=True)
        return summary
    finally:
        # Restore instance hooks before releasing upstream rendering resources.
        if contact_trace is not None:
            contact_trace.close()
        if adapter is not None:
            adapter.close()
        if writer is not None:
            writer.close()
        env.close()


def main():
    """
    Run one explicit replay; accelerated runs require a native parity record.

    Parameters:
        None; command-line options name source, output and duration factor.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--factor", type=float, default=1.0)
    parser.add_argument("--parity")
    parser.add_argument("--contact-aware", action="store_true")
    parser.add_argument("--match")
    parser.add_argument("--protect-events", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--terminal-max", type=float, default=0.0)
    args = parser.parse_args()
    if args.factor != 1.0 or args.match or args.contact_aware:
        if not args.parity:
            raise ValueError("Accelerated replay requires --parity")
        parity = json.loads((BASE / args.parity / "summary.json").read_text())
        source_metadata = json.loads((BASE / args.source / "summary.json").read_text())
        if (parity["task"], parity["seed"]) != (source_metadata["task"], source_metadata["seed"]):
            raise ValueError("Parity record belongs to a different scene")
        if abs(parity["native_seconds"] - source_metadata["simulated_seconds"]) > 1e-8:
            raise ValueError("Parity record belongs to a different command prefix")
        if parity["ticks"] != parity["native_ticks"] or parity["max_state_difference"] > 1e-8:
            raise ValueError("Native parity has not passed")
    matched_ticks = None
    if args.match:
        matched_ticks = sum(json.loads((BASE / args.match / "summary.json").read_text())["holds"])
    replay(
        BASE / args.source,
        BASE / args.name,
        args.factor,
        args.contact_aware,
        matched_ticks,
        args.protect_events,
        not args.no_video,
        args.terminal_max,
    )


if __name__ == "__main__":
    main()
