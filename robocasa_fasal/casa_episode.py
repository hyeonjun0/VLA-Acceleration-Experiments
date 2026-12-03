"""Retiming official RoboCasa human action paths in the native headless simulator."""

import gzip
import json
from itertools import product
import os
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from .runner import SUCCESS_TOLERANCE, derived_seed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "speedtuning_fasal/shelf_retrieval_and_cube_stacking"))
from block_policy import CommandGP, INPUT_CENTER, INPUT_SCALES
from shelf_speed_policy import AMPLITUDE, NOISE, DELTA_F, DELTA_G, confidence_multiplier

DATA = Path(os.environ.get("ROBOCASA_DEMOS", HERE / ".runtime" / "demos"))
SPEEDS = (1.0, 1.25, 1.5)
HORIZON = 4
PLANS = np.array(list(product(SPEEDS, repeat=HORIZON)))
DEMO_FRAME_MS = 50
# Fractional reference frames support speeds such as 1.05x on the native clock.
FRAME_UNITS = 100
# Extra context before remaining time, progress, height and speed.
CASA_CENTER = np.insert(INPUT_CENTER, 4, [0.0, 0.0, 0.0])
CASA_SCALES = np.insert(INPUT_SCALES, 4, [1.0, 1.0, 1.0])
GRIPPER_DISTANCE_SCALE = 0.25  # metres, same scale as RoboCasa's release criterion
PHASE_DISTANCE_FEATURE = 6  # gripper separation or in-hand slip in the phase model
MOTION_SCALE_M = 0.12
CASA_AMPLITUDE = np.array([AMPLITUDE[0], 0.5])
CASA_NOISE = np.array([NOISE[0], 0.5])  # max standard deviation of a binary outcome
SETTINGS = dict(
    protocol="casa-demo-clock-task-success-v2",
    robocasa="7bfc60c9d26c02506d4265cbe0e86b35e6e25d42",
    robosuite="5ce6643f3092639d08f7b0f90ed1c6a84f50552c",
    dataset="official human pretrain 20250819 cabinet / 20250820 drawer",
    speeds=SPEEDS,
    horizon=HORIZON,
    holdout=40,
    native_hz=20,
    split_seed=8401,
    success_tolerance=SUCCESS_TOLERANCE,
    g_target="official_episode_success",
    g_reference="same_state_1x",
    g_prior_sd=float(CASA_AMPLITUDE[1]),
    g_episode_noise=float(CASA_NOISE[1]),
)


def partition(folder, seed, holdout=SETTINGS["holdout"]):
    ids = sorted(
        int(d.name.split("_")[-1]) for d in (folder / "extras").glob("episode_*") if d.is_dir()
    )
    if len(ids) < holdout + 32:
        raise ValueError(f"Insufficient disjoint reference episodes in {folder}")
    order = np.random.default_rng(SETTINGS["split_seed"]).permutation(ids)
    train = np.random.default_rng(seed).permutation(order[holdout:])
    return order[:holdout], train[:8], train[8:32]


def features(context, progress, z, speed, *, command_ticks=None):
    values = np.broadcast_arrays(*context, progress, z / MOTION_SCALE_M, (speed - 1.0) / 0.65)
    x = CASA_CENTER + CASA_SCALES * np.column_stack(values)
    if command_ticks is None:
        return x
    # Phase models also observe the planned hold duration in native control ticks.
    return np.column_stack((x[:, :-3], np.broadcast_to(command_ticks, len(x)) - 1, x[:, -3:]))


class TaskContact(NamedTuple):
    grasped: bool
    on_counter: bool
    gripper_distance: float

    def context(self, scene, remaining):
        return (
            *scene,
            self.grasped,
            self.on_counter,
            self.gripper_distance / GRIPPER_DISTANCE_SCALE,
            remaining,
        )


def task_contact(env, task):
    from robocasa.utils import object_utils as ou

    robot = env.robots[0]
    grasped = env._check_grasp(robot.gripper["right"], env.objects["obj"].contact_geoms)
    if task == "PickPlaceCabinetToCounter":
        on_counter = ou.check_obj_fixture_contact(env, "obj", env.counter)
    elif task == "PickPlaceDrawerToCounter":
        on_counter = ou.check_obj_any_counter_contact(env, "obj")
    else:
        raise ValueError(f"Unsupported task: {task}")
    data = env.sim.data
    delta = data.site_xpos[robot.eef_site_id["right"]] - data.body_xpos[env.obj_body_id["obj"]]
    return TaskContact(bool(grasped), bool(on_counter), float(np.linalg.norm(delta)))


class CasaGP(CommandGP):
    def __init__(self):
        super().__init__(0, CASA_CENTER, CASA_SCALES, CASA_AMPLITUDE, CASA_NOISE)

    def predict(self, x):
        # Both success predictions share one posterior. At 1x the difference
        # has exactly zero variance, even when the absolute success rate is uncertain.
        reference = x.copy()
        reference[:, -1] = CASA_CENTER[-1]
        phi = self.features(x)
        diff = phi - self.features(reference)
        mean = np.column_stack((phi @ self.weights[0], diff @ self.weights[1] + SUCCESS_TOLERANCE))
        var = np.column_stack(
            (np.sum((phi @ self.cov[0]) * phi, axis=1), np.sum((diff @ self.cov[1]) * diff, axis=1))
        )
        return mean, np.sqrt(np.maximum(var, 0.0))

    def observe_outcome(self, command_inputs, success):
        # The commands share one observed outcome. Give the entire episode unit
        # weight, including when its commands span several numerical batches.
        count = len(command_inputs)
        for start in range(0, count, 32):
            phi = self.features(np.asarray(command_inputs[start : start + 32]))
            self.observe_output(
                1, phi, np.full(len(phi), float(success) - 0.5), variance_factor=count
            )


class ActionPath:
    """Integrate continuous action channels; keep discrete gripper and mode edges."""

    def __init__(self, actions):
        self.actions = actions
        self.integral = np.vstack([np.zeros(actions.shape[1]), np.cumsum(actions, axis=0)])
        changes = np.any(np.diff(actions[:, [6, 11]] > 0, axis=0), axis=1)
        self.ends = np.r_[np.flatnonzero(changes) + 1, len(actions)]

    def endpoint(self, pos):
        return int(self.ends[np.searchsorted(self.ends, pos, side="right")])

    def sample(self, pos):
        index = int(pos)
        if index >= len(self.actions):
            return self.integral[-1]
        return self.integral[index] + (pos - index) * self.actions[index]

    def action(self, pos, end, control_ms=DEMO_FRAME_MS, tick=0):
        command = self.sample(end) - self.sample(pos)
        command[[6, 11]] = self.actions[int(pos), [6, 11]]
        if control_ms != DEMO_FRAME_MS:
            # Base channels are velocities, whereas arm channels are pose increments.
            command[7:10] *= DEMO_FRAME_MS / control_ms
            # PandaGripper advances by a fixed amount per nonzero command. Preserve
            # the native 20 Hz finger ramp on the faster control clock.
            if tick and (
                tick * control_ms // DEMO_FRAME_MS == (tick - 1) * control_ms // DEMO_FRAME_MS
            ):
                command[6] = 0.0
        return np.clip(command, -1.0, 1.0)


def choose(
    model,
    context,
    pos,
    end,
    length,
    z,
    ticks,
    t,
    method,
    rng,
    anchor,
    noise=CASA_NOISE,
    plans=PLANS,
    control_ms=DEMO_FRAME_MS,
    predict_phase_distance=False,
):
    """Empirical four-command rollout certificate on the reference clock."""
    n = len(plans)
    at = np.full(n, round(pos * FRAME_UNITS), dtype=np.int64)
    stop = round(end * FRAME_UNITS)
    length_units = length * FRAME_UNITS
    units_per_tick = FRAME_UNITS * control_ms / DEMO_FRAME_MS
    # Legacy models predict height. Phase models advance the distance feature
    # in the same input layout used to train g, holding measured height fixed.
    column = PHASE_DISTANCE_FEATURE if predict_phase_distance else -2
    initial = context[column] * MOTION_SCALE_M if predict_phase_distance else z
    state_m = np.full(n, initial, dtype=float)
    feature_per_metre = CASA_SCALES[column] / MOTION_SCALE_M
    error, score = np.zeros(n), np.zeros((n, 2))
    feasible = np.ones(n, dtype=bool)
    if anchor:
        feasible &= plans[:, 0] == 1.0
    bg, bf = confidence_multiplier(t, DELTA_G), confidence_multiplier(t, DELTA_F)
    simulated_ticks = np.zeros(n)
    for speed, hold_ticks in zip(plans.T, np.broadcast_to(ticks, plans.shape[1])):
        alive = at < stop
        feasible &= alive | (speed == 1.0)
        ids = np.flatnonzero(feasible & alive)
        if not len(ids):
            break
        remaining = stop - at[ids]
        step = np.rint(speed[ids] * units_per_tick).astype(np.int64)
        duration = np.minimum(hold_ticks, (remaining + step - 1) // step)
        predicted_context = (*context[:-1], remaining / length_units)
        x = features(
            predicted_context,
            at[ids] / length_units,
            z,
            speed[ids],
            command_ticks=duration if predict_phase_distance else None,
        )
        x[:, column] = CASA_CENTER[column] + state_m[ids] * feature_per_metre
        mu, sd = model.predict(x)
        lower = mu[:, 1] - bg * sd[:, 1]
        radius = np.maximum(error[ids], 0.002)
        offset = np.zeros_like(x)
        offset[:, column] = feature_per_metre * radius
        left = x - offset
        if predict_phase_distance:
            left[:, column] = np.maximum(left[:, column], CASA_CENTER[column])
        shifted_mu, shifted_sd = model.predict(np.vstack((left, x + offset)))
        bounds = (shifted_mu[:, 1] - bg * shifted_sd[:, 1]).reshape(2, -1)
        slope = np.max(abs(bounds - lower), axis=0) / radius
        feasible[ids] &= lower >= slope * error[ids]
        score[ids] += 0.5 * np.log1p((sd / noise) ** 2)
        state_m[ids] += mu[:, 0]
        if predict_phase_distance:
            state_m[ids] = np.maximum(0.0, state_m[ids])
        error[ids] = 2 * error[ids] + bf * sd[:, 0]
        simulated_ticks[ids] += duration
        at[ids] = np.minimum(stop, at[ids] + duration * step)
    allowed = np.flatnonzero(feasible)
    if not len(allowed):
        return []
    if method == "safe_random":
        idx = rng.choice(allowed)
    elif method == "fa_sal":
        a = 0.45
        info = 2 * np.sqrt(score[:, 1]) + 2 * a * sum(a**k for k in range(HORIZON - 1)) * np.sqrt(
            score[:, 0]
        )
        idx = allowed[np.argmax(info[allowed])]
    else:
        cost = simulated_ticks + (length_units - at) / (units_per_tick * plans.max())
        idx = allowed[np.argmin(cost[allowed])]
    return plans[idx].tolist()


class CasaEpisode:
    control_ms = DEMO_FRAME_MS

    def __init__(self, task, seed, *, holdout=SETTINGS["holdout"], folder=None):
        self.task = task
        self.folder = DATA / task if folder is None else folder
        self.test, self.initial, self.train = partition(self.folder, seed, holdout)
        self.env = None
        self.config = json.loads((self.folder / "extras/dataset_meta.json").read_text())["env_args"]
        info = json.loads((self.folder / "meta/info.json").read_text())
        if info["fps"] != 20 or self.config["env_name"] != task:
            raise ValueError("Unexpected dataset task or control rate")
        modality = json.loads((self.folder / "meta/modality.json").read_text())["action"]
        names = (
            "end_effector_position",
            "end_effector_rotation",
            "gripper_close",
            "base_motion",
            "control_mode",
        )
        self.columns = [
            j for name in names for j in range(modality[name]["start"], modality[name]["end"])
        ]

    def reset(self, demo):
        import robocasa
        import robosuite

        folder = self.folder / "extras" / f"episode_{demo:06d}"
        ep_meta = json.loads((folder / "ep_meta.json").read_text())
        if self.env is None:
            kwargs = dict(
                self.config["env_kwargs"],
                env_name=self.task,
                seed=123,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                camera_names=[],
                renderer="mjviewer",
                control_freq=1000 / self.control_ms,
            )
            self.env = robosuite.make(**kwargs)
        env = self.env
        env.rng = np.random.default_rng(derived_seed(11, int(demo)))
        env.set_ep_meta(ep_meta)
        env.reset()
        with gzip.open(folder / "model.xml.gz", "rt") as f:
            env.reset_from_xml_string(env.edit_model_xml(f.read()))
        env.sim.reset()
        with np.load(folder / "states.npz") as data:
            start = data["states"][0]
        env.sim.set_state_from_flattened(start)
        env.sim.forward()
        env.update_state()
        if not np.allclose(env.sim.get_state().flatten(), start, rtol=0, atol=1e-10):
            raise RuntimeError(f"Initial state mismatch for {self.task}/{demo}")
        parquet = next(self.folder.glob(f"data/*/episode_{demo:06d}.parquet"))
        raw = np.array(pq.read_table(parquet, columns=["action"])["action"].to_pylist())
        return ActionPath(raw[:, self.columns])

    def close(self):
        if self.env is not None:
            self.env.close()

    def __call__(self, req, state):
        learn = req.split != "test"
        model = CasaGP()
        if "weights" in state.arrays:
            model.weights, model.cov = state.arrays["weights"], state.arrays["cov"]
        t = state.metadata.get("queries", 0) + 1
        rng = np.random.default_rng(req.policy_seed)
        demo = int(
            {"init": self.initial, "train": self.train, "test": self.test}[req.split][req.case]
        )
        anchors = state.metadata.get("anchors", [])
        revisit = False
        if req.split == "train" and anchors:
            mu, sd = model.predict(np.array([a[1] for a in anchors]))
            uncertainty = (sd / CASA_AMPLITUDE).max(axis=1)
            j = int(np.argmax(uncertainty))
            if uncertainty[j] > 1 / np.log(np.e + t):
                if mu[j, 1] - confidence_multiplier(t, DELTA_G) * sd[j, 1] < 0:
                    anchors = []
                else:
                    demo, revisit = anchors[j][0], True
        if req.split == "train" and not anchors:
            state.metadata["queries"] = t
            return dict(
                success=False,
                status="no_certified_reference",
                seconds=0.0,
                commands=0,
                queries=0,
                demo=demo,
                revisit=False,
                speed_slots=[0] * len(SPEEDS),
                task_outcome=None,
            )

        path = self.reset(demo)
        env = self.env
        obj_id = env.obj_body_id["obj"]
        initial_pos = env.sim.data.body_xpos[obj_id].copy()
        surface = max(p[2] for p in env.counter.get_ext_sites(relative=False))
        length = len(path.actions)
        pos, sim_steps, blocks, commands = 0.0, 0, 0, 0
        speeds_used = [0] * len(SPEEDS)
        first = None
        episode_inputs = []
        contact = task_contact(env, self.task)
        ever_grasped, ever_on_counter = contact.grasped, contact.on_counter
        status = "running"
        while status == "running":
            end = path.endpoint(pos)
            a = path.actions[int(pos)]
            scene = (
                np.clip((initial_pos[2] - surface) / 0.3, -2, 2),
                length / 600,
                float(a[6] > 0),
                float(a[11] > 0),
            )
            context = contact.context(scene, (end - pos) / length)
            z = env.sim.data.body_xpos[obj_id, 2] - initial_pos[2]
            ticks = req.command_ms // 50
            method = req.method if learn else "deploy"
            if req.method == "fixed":
                plan = [SPEEDS[0]] * HORIZON
            else:
                plan = choose(
                    model,
                    context,
                    pos,
                    end,
                    length,
                    z,
                    ticks,
                    t,
                    method,
                    rng,
                    revisit and blocks == 0,
                )
            blocks += 1
            if not plan:
                status = "no_certified_block"
                break
            xs, height_changes = [], []
            for speed in plan:
                z0 = float(env.sim.data.body_xpos[obj_id, 2])
                before = contact
                measured = before.context(scene, (end - pos) / length)
                x = features(measured, pos / length, z0 - initial_pos[2], speed)[0]
                if first is None:
                    first = x.tolist()
                for _ in range(ticks):
                    next_pos = min(end, pos + speed)
                    env.step(path.action(pos, next_pos))
                    sim_steps += 1
                    pos = next_pos
                    if env._check_success():
                        status = "success"
                    elif pos >= length:
                        status = "path_ended"
                    if status != "running" or pos >= end:
                        break
                contact = task_contact(env, self.task)
                ever_grasped |= contact.grasped
                ever_on_counter |= contact.on_counter
                xs.append(x)
                height_changes.append(float(env.sim.data.body_xpos[obj_id, 2] - z0))
                commands += 1
                speeds_used[SPEEDS.index(speed)] += 1
                # Replan with real contacts when the context of a rollout changes.
                if status != "running" or pos >= end or before[:2] != contact[:2]:
                    break
            if learn:
                model.observe_output(0, model.features(np.asarray(xs)), np.asarray(height_changes))
                episode_inputs.extend(xs)
                t += 1
        outcome = status == "success" if status in ("success", "path_ended") else None
        if learn:
            if outcome is not None:
                model.observe_outcome(episode_inputs, outcome)
            state.arrays.update(weights=model.weights, cov=model.cov)
            if req.split == "train":
                state.metadata["queries"] = t if status == "no_certified_block" else t - 1
            if req.split == "init" and outcome:
                state.metadata.setdefault("anchors", []).append([demo, first])
        return dict(
            success=status == "success",
            status=status,
            seconds=sim_steps / 20,
            commands=commands,
            queries=blocks,
            demo=demo,
            revisit=revisit,
            speed_slots=speeds_used,
            task_outcome=outcome,
            ever_grasped=ever_grasped,
            ever_on_counter=ever_on_counter,
            final_on_counter=contact.on_counter,
            final_gripper_distance=contact.gripper_distance,
        )
