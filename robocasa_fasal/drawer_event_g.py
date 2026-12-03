"""Matched physical speed branches for the separate drawer event-g experiment."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json

import numpy as np

from .drawer_ablation import adapter, BUDGETS, SEEDS
from .drawer_gp import demo_geometry
from .drawer_pilot import OUT as PILOT, SPEEDS, TASK, environment, replay, save
from .phase_safety import PhaseEpisode


OUT = PILOT / "event_g_m8"
HORIZON = 8
VERSION = 1


def design():
    old = json.loads((PILOT / "fasal_horizons" / "design.json").read_text())
    splits = {}
    for seed in SEEDS:
        env = PhaseEpisode(TASK, seed)
        splits[str(seed)] = dict(
            initial=env.initial.astype(int).tolist(), additional=env.train[:8].astype(int).tolist()
        )
    calibration = adapter().test[:20].astype(int).tolist()
    heldout = old["heldout"]
    training = {i for split in splits.values() for ids in split.values() for i in ids}
    assert training.isdisjoint(calibration + heldout) and set(calibration).isdisjoint(heldout)
    return dict(
        version=VERSION,
        task=TASK,
        horizon=HORIZON,
        budgets=list(BUDGETS),
        seeds=list(SEEDS),
        fit=splits,
        calibration=calibration,
        heldout=heldout,
        speeds=list(SPEEDS),
        intervention="one block starting in final discrete segment within eight nominal commands of close; constant candidate speed for at most eight commands, truncate at close; rest nominal except carry 1.25x",
        collision="positive normal force between active drawer physical geometry and robot arm/hand during intervention, sampled every physics substep; 1 N severity also saved",
        grasp="first closing interval, max 2 s, until first 30 mm hand lift plus two samples; last three 50 ms observations require two finger-contact ticks and two coherent-motion ticks (object lift >=15 mm, hand lift >=20 mm, gripper-frame drift <=15 mm); disagreeing signals marked ambiguous",
        model="same frozen historical f for both policies; old tracking margin vs two ridge-logistic event heads, scene-block bootstrap; initial 8 and 4/8 additional scenes, all four branches per scene",
        calibration_rule="separate 20 scenes; additive positive mean-risk bias plus one-sided 90% scene uncertainty; 90th bootstrap risk endpoint; collision risk <=0.25 and grasp-failure risk <=0.50; nominal on empty set",
        analysis="all four simulated branches per heldout scene; exact lookup at one decision; official success, timing, collision, stable/ambiguous grasp, within-scene discordant-pair ranking and paired scene/seed bootstrap",
    )


def branch_path(demo, index):
    return OUT / "branches" / f"d{demo}" / f"speed{index}.json"


def geom_ids(model, names):
    return {model.geom_name2id(name) for name in names}


class EventBranch:
    horizon = HORIZON

    def __init__(self, speed, *, full_approach=False):
        self.speed = speed
        self.full_approach = full_approach
        self.context = None
        self.commands = 0
        self.active = False
        self.max_force = 0.0
        self.hits = 0
        self.first_pair = None
        self.close_tick = None
        self.lift_tick = None
        self.terminal = False
        self.tail = deque(maxlen=3)
        self.trace = []
        self.command_log = []
        self.hook = None

    def reset(self, env, monitor, demo, close, length):
        self.env, self.monitor = env, monitor
        self.ref = demo_geometry(env, monitor, demo, length)
        self.close, self.length = close, length
        model = env.sim.model
        names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]
        physical = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        arm = {
            i
            for i, n in enumerate(names)
            if physical[i] and (n.startswith("robot0_link") or n.startswith("gripper0_right_"))
        }
        drawer = {
            i for i, n in enumerate(names) if physical[i] and n.startswith(env.drawer.naming_prefix)
        }
        gripper = env.robots[0].gripper["right"]
        finger = geom_ids(
            model, gripper.important_geoms["left_finger"] + gripper.important_geoms["right_finger"]
        )
        obj = geom_ids(model, env.objects["obj"].contact_geoms)
        if not arm or not drawer or not finger or not obj or arm & drawer:
            raise ValueError("Unresolved robot, finger, object or drawer contact geometry")
        self.arm = np.isin(np.arange(model.ngeom), list(arm))
        self.drawer = np.isin(np.arange(model.ngeom), list(drawer))
        self.finger = np.isin(np.arange(model.ngeom), list(finger))
        self.obj = np.isin(np.arange(model.ngeom), list(obj))
        self.sim = env.sim
        # Read contacts after MuJoCo solves forces, at every substep of the decision.
        self.hook = "step2" if env.lite_physics else "step"
        self.step = getattr(self.sim, self.hook)
        setattr(self.sim, self.hook, self.physics_step)

    def release(self):
        if self.hook:
            delattr(self.sim, self.hook)
            self.hook = None

    def physics_step(self, *args, **kwargs):
        result = self.step(*args, **kwargs)
        if self.active:
            import mujoco

            data = self.sim.data._data
            c = data.contact
            a, b = c.geom1, c.geom2
            relevant = ((self.arm[a] & self.drawer[b]) | (self.drawer[a] & self.arm[b])) & (
                c.efc_address >= 0
            )
            for i in np.flatnonzero(relevant):
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.sim.model._model, data, int(i), wrench)
                if wrench[0] > 0:
                    self.hits += 1
                    self.max_force = max(self.max_force, float(wrench[0]))
                    if self.first_pair is None:
                        self.first_pair = [
                            self.sim.model.geom_id2name(int(j)) for j in (a[i], b[i])
                        ]
        return result

    def select(self, obs):
        near_close = obs["end"] >= self.close and self.close - obs["pos"] <= sum(obs["ticks"])
        if self.context is None and (self.full_approach or near_close):
            data, model, mon = self.sim.data, self.sim.model, self.monitor
            region = mon.region.geom
            rotation = data.geom_xmat[region].reshape(3, 3)
            site = data.site_xpos[mon.site]
            local = rotation.T @ (site - data.geom_xpos[region])
            dimensions = model.geom_size[region]
            # The saved fingerprint includes the solver and controller inputs as well as the physical state.
            digest = hashlib.sha256()
            for v in [
                self.sim.get_state().flatten(),
                data._data.qacc_warmstart,
                data._data.ctrl,
                obs["xyz"],
                obs["velocity"],
                [obs["tick"], obs["pos"]],
            ]:
                digest.update(np.ascontiguousarray(v, dtype=np.float64).tobytes())
            self.context = dict(
                sha256=digest.hexdigest(),
                pos=obs["pos"],
                tick=obs["tick"],
                end=obs["end"],
                close=self.close,
                length=self.length,
                ticks=list(map(int, obs["ticks"])),
                xyz=obs["xyz"].tolist(),
                velocity=obs["velocity"].tolist(),
                walls=(dimensions[:2] - np.abs(local[:2])).tolist(),
                height=float(local[2] - dimensions[2]),
                grip_axis=(rotation.T @ data.site_xmat[mon.site].reshape(3, 3)[:, 2]).tolist(),
                relative_grip=mon.relative.tolist(),
                ref=self.ref.tolist(),
            )
            if self.full_approach:
                self.context["approach_ends"] = [
                    int(edge) for edge in obs["path_ends"] if edge <= self.close
                ]
        self.active = self.context is not None and (self.full_approach or self.commands < HORIZON)
        if self.active:
            self.commands += 1
            self.command_log.append([int(obs["tick"]), float(obs["pos"]), self.speed])
            return self.speed
        return 1.0

    def observe(self, obs, speed, xyz, pos, tick):
        self.active = False

    def after_tick(self, mon, obs, tick, pos):
        if self.terminal or self.context is None:
            return
        data = self.sim.data
        # Capture the pre-close object and gripper poses before the first closing command.
        if self.close_tick is None and pos >= self.close and not obs["closing"]:
            self.object0 = data.body_xpos[mon.body].copy()
            self.hand0 = data.site_xpos[mon.site].copy()
            self.relative0 = mon.relative.copy()
            self.close_tick = tick
            return
        if self.close_tick is None:
            return
        if not obs["closing"] or tick - self.close_tick > 40:
            self.terminal = True
            return
        a, b = data._data.contact.geom1, data._data.contact.geom2
        finger = bool(
            np.any(
                ((self.finger[a] & self.obj[b]) | (self.finger[b] & self.obj[a]))
                & (data._data.contact.efc_address >= 0)
            )
        )
        hand_lift = float(data.site_xpos[mon.site, 2] - self.hand0[2])
        obj_lift = float(data.body_xpos[mon.body, 2] - self.object0[2])
        drift = float(np.linalg.norm(mon.relative - self.relative0))
        follows = hand_lift >= 0.020 and obj_lift >= 0.015 and drift <= 0.015
        if hand_lift >= 0.030 and self.lift_tick is None:
            self.lift_tick = tick
        self.trace.append([tick, finger, hand_lift, obj_lift, drift])
        self.tail.append((finger, follows))
        if self.lift_tick is not None and tick >= self.lift_tick + 2:
            self.terminal = True

    def labels(self):
        finger = sum(x for x, _ in self.tail) >= 2
        follows = sum(x for _, x in self.tail) >= 2
        stable = (finger and follows) if finger == follows and len(self.tail) == 3 else None
        return dict(
            stable=stable,
            finger=finger,
            follows=follows,
            collision=self.hits > 0,
            peak_normal_N=self.max_force,
            contact_samples=self.hits,
            first_pair=self.first_pair,
            closing_tick=self.close_tick,
            early_lift_tick=self.lift_tick,
        )


def collect(job):
    demo, index = job
    dest = branch_path(demo, index)
    if dest.exists():
        return
    branch = EventBranch(SPEEDS[index])
    try:
        r = replay(adapter(), demo, branch, carry=True, after_tick=branch.after_tick)
    finally:
        branch.release()
    if branch.context is None or branch.close_tick is None or not branch.trace:
        raise RuntimeError(f"Missing close/observation in demo {demo}, speed {index}")
    save(
        dest,
        dict(
            demo=demo,
            speed=SPEEDS[index],
            context=branch.context,
            commands=branch.command_log,
            labels=branch.labels(),
            trace=branch.trace,
            official_success=r["success"],
            seconds=r["seconds"],
            legacy_grasped=r["grasped"],
            legacy_exited=r["exited"],
        ),
    )


def run():
    workers = environment()
    protocol = design()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = OUT / "design.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError("Existing experiment differs")
        save(manifest, protocol)
        fit = {i for split in protocol["fit"].values() for ids in split.values() for i in ids}
        demos = sorted(fit) + protocol["calibration"] + protocol["heldout"]
        jobs = [(d, j) for d in demos for j in range(len(SPEEDS))]
        print(f"collecting {len(jobs)} matched branches on {len(demos)} scenes", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(collect, jobs), 1):
                if i % 20 == 0:
                    print(f"branches {i}/{len(jobs)}", flush=True)
        for d in demos:
            data = [json.loads(branch_path(d, j).read_text()) for j in range(len(SPEEDS))]
            if any(row["context"] != data[0]["context"] for row in data[1:]):
                raise ValueError(f"Unmatched intervention state, scene {d}")
        save(OUT / "collection_complete.json", dict(scenes=len(demos), branches=len(jobs)))
        from .drawer_event_report import evaluate

        evaluate(protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    if args.pilot is not None:
        environment()
        for j in (0, 3):
            collect((args.pilot, j))
    else:
        run()
