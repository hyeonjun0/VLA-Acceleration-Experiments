"""Matched one-command approach interventions on the native RoboCasa drawer clock."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .phase_safety import (
    APPROACH,
    EXTRACT,
    CARRY,
    CONTROL_MS,
    Monitor,
    PhaseEpisode,
    plan_control_ticks,
)

TASK = "PickPlaceDrawerToCounter"
PERIOD = 60
OUT = Path(__file__).resolve().parent / "results" / "drawer_approach_pilot"
SPEEDS = (1.0, 1.05, 1.10, 1.25)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")))
    temp.replace(path)


def vector(monitor):
    data = monitor.env.sim.data
    return (data.body_xpos[monitor.body] - data.site_xpos[monitor.site]).copy()


def replay(
    adapter,
    demo,
    controller=None,
    pulse=None,
    carry=False,
    trace=False,
    after_tick=None,
    carry_controller=None,
    carry_action=None,
    *,
    phase_controller=None,
    task=TASK,
):
    if phase_controller is not None and (
        controller is not None or carry_controller is not None or carry or pulse
    ):
        raise ValueError("Choose a single dispatch mode for speed selection")
    path = adapter.reset(demo)
    env = adapter.env
    monitor = Monitor(env, task)
    length = len(path.actions)
    closes = np.flatnonzero(path.actions[:, 6] > 0)
    close = int(closes[0]) if len(closes) else length
    tick = pos = 0
    xyz = vector(monitor)
    velocity = np.zeros(3)
    sites, trajectory = {}, []
    seen_close = False
    close_xyz = None
    success = False
    applied = []
    accelerated = [0] * 4
    if controller is not None:
        controller.reset(env, monitor, demo, close, length)
    if carry_controller is not None:
        carry_controller.reset(env, monitor, demo, close, length)
    if phase_controller is not None:
        phase_controller.reset(env, monitor, demo, close, length)
    while pos < length and not success:
        end = path.endpoint(pos)
        closing = bool(path.actions[int(pos), 6] > 0)
        phase = monitor.stage(closing)
        if closing and not seen_close:
            seen_close = True
            close_xyz = xyz.tolist()
        active_controller = None
        if phase_controller is not None:
            # Include finger closure before first recorded grasp in grasp/extraction.
            if phase == APPROACH and pos >= close:
                phase = EXTRACT
            active_controller = phase_controller
        elif phase == APPROACH and pos < close:
            active_controller = controller
        elif phase == CARRY:
            active_controller = carry_controller
        command_ms = getattr(active_controller, "command_ms", PERIOD)
        ticks = plan_control_ticks(
            tick, command_ms, getattr(active_controller or controller, "horizon", 4)
        )
        obs = dict(
            pos=pos,
            tick=tick,
            phase=phase,
            close=close,
            end=end,
            length=length,
            path_ends=path.ends,
            xyz=xyz.copy(),
            velocity=velocity.copy(),
            ticks=ticks,
            closing=closing,
        )
        # The pulse must have room before a discrete edge for 1.25x to differ physically.
        site = None
        if phase == APPROACH and not seen_close and end - pos >= ticks[0] * 1.25:
            if "far" not in sites and pos >= close * 0.5 and close - pos > 8:
                site = "far"
            elif "near" not in sites and 1.25 * ticks[0] <= close - pos <= 5:
                site = "near"
        if site:
            state = np.ascontiguousarray(env.sim.get_state().flatten())
            sites[site] = dict(
                pos=pos,
                tick=tick,
                xyz=xyz.tolist(),
                velocity=velocity.tolist(),
                sha256=hashlib.sha256(state.tobytes()).hexdigest(),
            )
        speed = 1.25 if carry and phase == CARRY else 1.0
        if pulse is not None and site == pulse:
            speed = 1.25
            applied.append(site)
        if active_controller is not None:
            speed = active_controller.select(obs)
        if speed > 1:
            accelerated[phase] += 1
        monitor.command_started(closing)
        for _ in range(ticks[0]):
            next_pos = min(end, (round(pos * 100) + round(speed * 100)) / 100)
            command = path.action(pos, next_pos)
            if carry_action is not None and phase == CARRY:
                command = carry_action(path, pos, next_pos, command)
            env.step(command)
            tick += 1
            pos = next_pos
            monitor.sense()
            if after_tick is not None:
                after_tick(monitor, obs, tick, pos)
            new_xyz = vector(monitor)
            velocity = (new_xyz - xyz) / (CONTROL_MS / 1000)
            xyz = new_xyz
            success = bool(env._check_success())
            next_phase = monitor.stage(closing)
            if phase_controller is not None and next_phase == APPROACH and pos >= close:
                next_phase = EXTRACT
            if success or pos >= end or next_phase != phase:
                break
        if active_controller is not None:
            active_controller.observe(obs, speed, xyz, pos, tick)
        if trace:
            trajectory.append([pos, *xyz])
    return dict(
        demo=int(demo),
        success=success,
        grasped=monitor.grip_origin is not None,
        seconds=tick * CONTROL_MS / 1000,
        exited=bool(monitor.exited),
        first_close_xyz=close_xyz,
        sites=sites,
        applied=applied,
        accelerated=accelerated,
        trajectory=trajectory,
    )


def diagnose(demo):
    output = OUT / "diagnosis" / f"demo_{demo}.json"
    if output.exists():
        return
    results = {}
    for rule in ("fixed", "far", "near"):
        adapter = PhaseEpisode(TASK, 1)
        try:
            r = replay(adapter, demo, pulse=None if rule == "fixed" else rule)
        finally:
            adapter.close()
        results[rule] = r
        if rule != "fixed":
            base = results["fixed"]["sites"].get(rule)
            branch = r["sites"].get(rule)
            if base is not None or branch is not None:
                assert base == branch and r["applied"] == [rule], (demo, rule)
            else:
                assert not r["applied"]
    save(output, results)


def environment():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        ARROW_NUM_THREADS="1",
        MUJOCO_GL="glfw",
    )
    cores = sorted(os.sched_getaffinity(0))[:10]
    os.sched_setaffinity(0, cores)
    return len(cores)


if __name__ == "__main__":
    workers = environment()
    demos = PhaseEpisode(TASK, 1).test[:20].tolist()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(diagnose, demos))
