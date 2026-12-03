"""Budgeted drawer-frame object translations and matched full-approach replays."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
from itertools import product
import time

import numpy as np

from .drawer_ablation import adapter
from .drawer_event_g import EventBranch
from .drawer_gain_report import load_scenes
from .drawer_paired_gain import OUT as PREVIOUS
from .drawer_pilot import OUT as PILOT, TASK, SPEEDS, environment, replay, save
from .drawer_report import read
from .phase_safety import SourceRegion


OUT = PILOT / "object_offset_150min"
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def design():
    previous = read(PREVIOUS / "design.json")
    scenes = load_scenes(previous)
    train = sorted(previous["fit"] + previous["extra_train"])
    groups = defaultdict(list)
    for d in train:
        groups[tuple(scenes[d]["y"][:2])].append(d)
    rng = np.random.default_rng(20261123)
    pilot = []
    for label, count in [((0, 1), 2), ((1, 0), 4), ((1, 1), 3), ((0, 0), 3)]:
        pilot.extend(map(int, rng.choice(groups[label], count, replace=False)))
    rest = list(map(int, rng.permutation(sorted(set(train) - set(pilot)))))
    return dict(
        task=TASK,
        train=train,
        pilot=pilot,
        remaining=rest,
        test=previous["repeat_test"] + previous["new_test"],
        speeds=list(SPEEDS),
        carry=1.25,
        decision="Speed constant from approach start to first close",
        initial="12 training parents x four drawer-frame 5 mm translations x speeds 1.00 and 1.05",
        adaptive="If at least half of valid pilot pairs fail at both speeds, prioritize 2.5 mm; otherwise if no more than 10% of valid pairs are discordant prioritize 10 mm; otherwise expand 5 mm to remaining parents first. Complete all four speeds with no outcome filtering.",
        controls="All parents receive the same settling at zero displacement. Compare recoveries with both original and zero-displacement outcomes.",
        evaluation="Equal total weight per original parent, held-out parent and all its variants kept together. Fixed earlier 40 evaluation scenes. Candidate selection and ridge penalty from paired_gain_m8.",
        geometry="Shift target free joint in drawer-local xy. Settle only that object in copied physics with other joints held at original pose. Transfer settled object back before episode clock. Save pose, stability checks, and matched solver-state hash.",
    )


def path_for(d, dx, dy, index):
    return OUT / "branches" / f"d{d}" / f"x{dx}_y{dy}" / f"speed{index}.json"


def settle(env, dx, dy):
    import mujoco

    m, data = env.sim.model._model, env.sim.data._data
    body = env.obj_body_id["obj"]
    j = m.body_jntadr[body]
    if m.body_jntnum[body] != 1 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Target must have one free joint")
    q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    region = SourceRegion(env, TASK).geom
    rotation = data.geom_xmat[region].reshape(3, 3).copy()
    center = data.geom_xpos[region].copy()
    before = data.xpos[body].copy()
    target = before + rotation @ (np.array([dx, dy, 0.0]) / 1000)
    scratch = mujoco.MjData(m)
    state_kind = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, state_kind))
    mujoco.mj_getState(m, data, state, state_kind)
    mujoco.mj_setState(m, scratch, state, state_kind)
    scratch.qpos[q : q + 3] += target - before
    scratch.qvel[v : v + 6] = 0
    # Freeze the other coordinates on every relaxation step; the executed episode
    # keeps their original positions, velocities, time and controller state.
    others_q = np.r_[0:q, q + 7 : m.nq]
    others_v = np.r_[0:v, v + 6 : m.nv]
    steady = 0
    for step in range(250):
        scratch.qpos[others_q] = data.qpos[others_q]
        scratch.qvel[others_v] = 0
        mujoco.mj_step(m, scratch)
        linear = float(np.linalg.norm(scratch.qvel[v : v + 3]))
        angular = float(np.linalg.norm(scratch.qvel[v + 3 : v + 6]))
        steady = steady + 1 if linear <= 0.003 and angular <= 0.06 else 0
        if step >= 39 and steady >= 10:
            break
    data.qpos[q : q + 7] = scratch.qpos[q : q + 7]
    data.qvel[v : v + 6] = scratch.qvel[v : v + 6]
    data.qacc_warmstart[v : v + 6] = scratch.qacc_warmstart[v : v + 6]
    env.sim.forward()
    env.update_state()
    after = data.xpos[body].copy()
    reached = 1000 * (rotation.T @ (after - before))
    obj_geom = m.body_rootid[m.geom_bodyid] == body
    contacts = data.contact
    active = (obj_geom[contacts.geom1] ^ obj_geom[contacts.geom2]) & (contacts.efc_address >= 0)
    supported = bool(np.any(active))
    inside_xy = bool(np.all(np.abs((rotation.T @ (after - center))[:2]) <= m.geom_size[region, :2]))
    error = float(np.linalg.norm(reached[:2] - [dx, dy]))
    valid = bool(
        steady >= 10 and supported and inside_xy and error <= 1.5 and np.isfinite(after).all()
    )
    return dict(
        dx_mm=dx,
        dy_mm=dy,
        local_actual_mm=reached.tolist(),
        xy_error_mm=error,
        steps=step + 1,
        linear_mps=linear,
        angular_radps=angular,
        contact=supported,
        inside_xy=inside_xy,
        qpos=data.qpos[q : q + 7].tolist(),
        qvel=data.qvel[v : v + 6].tolist(),
        valid=valid,
    )


class DisplacedEpisode:
    def __init__(self, dx, dy):
        self.dx, self.dy = dx, dy

    def reset(self, d):
        source = adapter()
        path = source.reset(d)
        self.env = source.env
        self.placement = settle(self.env, self.dx, self.dy)
        if not self.placement["valid"]:
            raise InvalidPlacement
        return path


class InvalidPlacement(Exception):
    pass


def collect(job):
    d, dx, dy, index = job
    dest = path_for(*job)
    if dest.exists():
        return
    wrapper = DisplacedEpisode(dx, dy)
    branch = EventBranch(SPEEDS[index], full_approach=True)
    try:
        result = replay(wrapper, d, branch, carry=True, after_tick=branch.after_tick)
    except InvalidPlacement:
        save(dest, dict(demo=d, speed=SPEEDS[index], placement=wrapper.placement))
        return
    finally:
        branch.release()
    c = branch.context
    if c is None or c["pos"] != 0 or branch.close_tick is None:
        raise ValueError(f"Missing full approach on {job}")
    # The unmodified reference is already archived for every parent.
    c.pop("ref")
    save(
        dest,
        dict(
            demo=d,
            speed=SPEEDS[index],
            placement=wrapper.placement,
            context=c,
            closing_tick=branch.close_tick,
            official_success=result["success"],
            seconds=result["seconds"],
        ),
    )


def variants(parents, radius, diagonal=False):
    directions = ((1, 1), (-1, 1), (-1, -1), (1, -1)) if diagonal else DIRECTIONS
    return [(d, radius * x, radius * y) for d, (x, y) in product(parents, directions)]


def paired(keys):
    pairs = []
    for key in keys:
        branches = [read(path_for(*key, i)) for i in (0, 1)]
        if branches[0]["placement"] != branches[1]["placement"]:
            raise ValueError(f"Unmatched placement {key}")
        if branches[0]["placement"]["valid"]:
            if branches[0]["context"] != branches[1]["context"]:
                raise ValueError(f"Unmatched pair {key}")
            pairs.append(tuple(int(r["official_success"]) for r in branches))
    return pairs


def run(minutes):
    workers = environment()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = design()
        manifest = OUT / "design.json"
        if manifest.exists() and read(manifest) != protocol:
            raise RuntimeError("Saved design differs")
        save(manifest, protocol)
        timing = OUT / "budget.json"
        if not timing.exists():
            start = time.time()
            save(
                timing,
                dict(
                    minutes=minutes,
                    start=iso(start),
                    deadline=iso(start + 60 * minutes),
                    start_epoch=start,
                    deadline_epoch=start + 60 * minutes,
                ),
            )
        clock = read(timing)
        if clock["minutes"] != minutes:
            raise ValueError("Requested and saved budgets differ")
        deadline = clock["deadline_epoch"]
        rate = 5.0
        batches = []

        def batch(pool, stage, keys, indices):
            nonlocal rate
            jobs = [
                (*key, i) for key, i in product(keys, indices) if not path_for(*key, i).exists()
            ]
            if jobs and time.time() + 150 + max(55.0, len(jobs) * rate * 1.35) > deadline:
                return False
            began = time.time()
            if jobs:
                list(pool.map(collect, jobs))
                elapsed = time.time() - began
                rate = 0.7 * rate + 0.3 * elapsed / len(jobs)
            batches.append(
                dict(
                    stage=stage,
                    variants=len(keys),
                    new_branches=len(jobs),
                    elapsed_s=time.time() - began,
                )
            )
            save(
                OUT / "progress.json",
                dict(
                    stage=stage,
                    updated=iso(time.time()),
                    batches=batches,
                    deadline=clock["deadline"],
                ),
            )
            return True

        with ProcessPoolExecutor(max_workers=workers) as pool:
            pilot = variants(protocol["pilot"], 5)
            batch(pool, "pilot_pair_5mm", pilot, (0, 1))
            obs = paired(pilot)
            if not obs:
                raise RuntimeError("No valid pilot placements")
            both_fail = obs.count((0, 0)) / len(obs)
            distinct = (obs.count((1, 0)) + obs.count((0, 1))) / len(obs)
            priority = 2.5 if both_fail >= 0.5 else (10 if distinct <= 0.10 else 5)
            save(
                OUT / "pilot.json",
                dict(
                    valid_pairs=len(obs),
                    recoveries=obs.count((0, 1)),
                    losses=obs.count((1, 0)),
                    both_fail=obs.count((0, 0)),
                    both_succeed=obs.count((1, 1)),
                    priority_mm=priority,
                ),
            )
            parents = protocol["pilot"] + protocol["remaining"]
            stages = [
                ("pilot_four", pilot, (2, 3)),
                ("zero_control", [(d, 0, 0) for d in parents], range(4)),
            ]
            radii = list(dict.fromkeys([priority, 5, 2.5, 10, 7.5, 12.5, 15, 3.75, 6.25]))
            for radius in radii:
                ids = protocol["remaining"] if radius == 5 else parents
                stages.append((f"axis_{radius}mm", variants(ids, radius), range(4)))
            for radius in radii:
                stages.append((f"diagonal_{radius}mm", variants(parents, radius, True), range(4)))
            stop = False
            for stage, keys, indices in stages:
                for begin in range(0, len(keys), 5):
                    if not batch(pool, stage, keys[begin : begin + 5], indices):
                        stop = True
                        break
                if stop:
                    break
        from .drawer_offset_report import evaluate

        evaluate(protocol)
        save(
            OUT / "complete.json",
            dict(
                start=clock["start"],
                end=iso(time.time()),
                elapsed_minutes=(time.time() - clock["start_epoch"]) / 60,
                branches=len(list((OUT / "branches").glob("d*/x*/speed*.json"))),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=150)
    run(parser.parse_args().minutes)
