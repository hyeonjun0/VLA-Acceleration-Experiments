"""Frozen native OSC targets, causal sensors, independent candidate-state copies."""

import os
from pathlib import Path
import copy, json, random, sys
import numpy as np
import mujoco
from detector import RobotDynamics, reconstruct, ContactDetector

ROOT = Path(__file__).resolve().parent
BASE = (
    Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
    / "cache/projects/2026_gr00t_droid/robust_scheduling"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rim"))
from robocasa_timing import GoalReplay, canonical_scene_xml


def simple(v):
    if v is None or isinstance(v, (str, int, float, bool, np.generic, np.ndarray)):
        return True
    if isinstance(v, (list, tuple, dict)):
        return all(simple(x) for x in (v.values() if isinstance(v, dict) else v))
    return type(v).__module__ == "robosuite.utils.buffers"


class Replay:
    def __init__(self, task, seed, cal=None):
        import gymnasium as gym
        import robocasa

        self.task = task
        self.seed = seed
        self.cal = cal or {}
        self.source = (
            (BASE / "robocasa_native_basic1" if task == "OpenDrawer" else ROOT / "native_sources")
            / task
            / f"seed_{seed}"
        )
        self.meta = json.loads((self.source / "summary.json").read_text())
        self.actions = json.loads((self.source / "actions.json").read_text())
        self.goals = json.loads((self.source / "controller_goals.json").read_text())
        self.reference = np.load(self.source / "trace.npz")["states"]
        random.seed(seed)
        np.random.seed(seed)
        self.env = gym.make("robocasa/" + task, split="target", seed=seed, enable_render=True)
        self.env.reset(seed=seed)
        self.n = self.env.unwrapped.env
        self.m = self.n.sim.model._model
        self.robot = self.n.robots[0]
        if not self.n.lite_physics:
            raise ValueError("Requires native step1/step2")
        if canonical_scene_xml(self.n.sim.model.get_xml()) != canonical_scene_xml(
            (self.source / "scene.xml").read_text()
        ):
            raise ValueError("Scene mismatch")
        state = np.empty(mujoco.mj_stateSize(self.m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.m, self.d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        if not np.array_equal(state, np.load(self.source / "initial_state.npy")):
            raise ValueError("Initial state mismatch")
        self.dt = float(self.m.opt.timestep)
        self.native_ticks = round(self.meta["control_timestep"] / self.dt)
        self.arm = np.asarray(self.robot.part_controllers["right"].qvel_index)
        self.fingers = np.asarray(self.robot.part_controllers["right_gripper"].qvel_index)
        self.site = self.m.site("gripper0_right_grip_site").id
        self.dyn = RobotDynamics(self.m, self.arm, self.site)
        self.flocal = np.array([list(self.dyn.vidx).index(v) for v in self.fingers])
        self.friction = self.m.dof_frictionloss[self.fingers].copy()
        self.fdamping = self.m.dof_damping[self.fingers].copy()
        self.fq = self.m.jnt_qposadr[self.m.dof_jntid[self.fingers]]
        self.frange = self.m.jnt_range[self.m.dof_jntid[self.fingers]].copy()
        self.adapter = GoalReplay(self.n)
        self.tracked = [
            self.n,
            self.robot,
            self.robot.composite_controller,
            *self.robot.part_controllers.values(),
            *self.robot.gripper.values(),
            *self.n._observables.values(),
            *self.n.fixtures.values(),
        ]
        self.sensor = dict(
            observer=ContactDetector(
                self.cal.get("contact_on", 2.0), offset=self.cal.get("wrench_offset")
            ),
            finger_ema=np.zeros(2),
            contact=False,
            on=0,
            off=0,
            established=0,
            mode="Free",
            ever_stable=False,
            release_phase=False,
            establish_age=0,
            last={},
        )
        self.rows = []
        self.start = float(self.d.time)
        self.encoded = [self.encode(a) for a in self.actions]
        self.target_prefix = (
            self.n.drawer.naming_prefix
            if task == "OpenDrawer"
            else self.n.objects["obj"].naming_prefix
        )
        self.target_geoms = [
            g
            for g in range(self.m.ngeom)
            if self.m.geom(g).name.startswith(self.target_prefix)
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        ]
        if task == "OpenDrawer":
            self.target_geoms = [
                g for g in self.target_geoms if "door_handle" in self.m.geom(g).name
            ]
        if not self.target_geoms:
            raise ValueError("Missing task contact geometry")
        self.hand_geoms = [
            g
            for g in range(self.m.ngeom)
            if self.m.body(self.m.geom_bodyid[g]).name.startswith("gripper0_right_")
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        ]
        self.fr_body = [int(self.m.jnt_bodyid[self.m.dof_jntid[v]]) for v in self.fingers]
        self.fgeom = [
            {g for g in self.hand_geoms if self.is_child(int(self.m.geom_bodyid[g]), b)}
            for b in self.fr_body
        ]
        self.original_friction = self.m.geom_friction.copy()
        self.current_goal = -1
        for name, o in self.n._observables.items():
            if name.endswith("_image"):
                o.set_enabled(False)

    @property
    def d(self):
        return self.n.sim.data._data

    def is_child(self, b, root):
        while b:
            if b == root:
                return True
            b = int(self.m.body_parentid[b])
        return False

    def encode(self, a):
        mapped = self.env.unwrapped.key_converter.unmap_action(
            {k: np.asarray(v) for k, v in a.items()}
        )
        c = self.robot.composite_controller
        out = np.zeros(c.action_limits[0].shape)
        prefix = self.robot.robot_model.naming_prefix
        for name in c.part_controllers:
            lo, hi = c._action_split_indexes[name]
            out[lo:hi] = mapped.pop(prefix + name)
        if prefix + "base_mode" in mapped:
            out[-1] = mapped.pop(prefix + "base_mode")
        if mapped:
            raise ValueError("Unmapped actions")
        return out

    def snapshot(self):
        states = []
        for obj in self.tracked:
            states.append(
                {k: copy.deepcopy(v) for k, v in vars(obj).items() if simple(v) or k == "_regions"}
            )
        return dict(
            data=copy.copy(self.d),
            states=states,
            sensor=copy.deepcopy(self.sensor),
            goal=self.current_goal,
            obs=copy.deepcopy(self.n._obs_cache),
            current=copy.deepcopy(self.adapter.current),
            hold=self.adapter.hold_existing_goal,
            model_visual={
                k: getattr(self.m, k).copy() for k in ["site_rgba", "site_size", "geom_rgba"]
            },
        )

    def restore(self, s):
        # Every branch gets its own complete MjData, including warmstarts and
        # derived arrays. No mj_forward is inserted during restoration.
        self.n.sim.data._data = copy.copy(s["data"])
        for obj, state in zip(self.tracked, s["states"]):
            for k, v in state.items():
                setattr(obj, k, copy.deepcopy(v))
        self.sensor = copy.deepcopy(s["sensor"])
        self.current_goal = s["goal"]
        self.n._obs_cache = copy.deepcopy(s["obs"])
        self.adapter.current = copy.deepcopy(s["current"])
        self.adapter.hold_existing_goal = s["hold"]
        for k, v in s["model_visual"].items():
            getattr(self.m, k)[:] = v

    def distance(self):
        # Known simulator geometry is a privileged perception substitute in this pilot.
        closest = 0.3
        for a in self.hand_geoms:
            for b in self.target_geoms:
                if (
                    np.linalg.norm(self.d.geom_xpos[a] - self.d.geom_xpos[b])
                    - self.m.geom_rbound[a]
                    - self.m.geom_rbound[b]
                    > closest
                ):
                    continue
                try:
                    dist = mujoco.mj_geomDistance(self.m, self.d, a, b, closest, None)
                except Exception:
                    continue
                closest = min(closest, float(dist))
        return closest

    def before(self):
        q = self.d.qpos[self.dyn.qidx].copy()
        v = self.d.qvel[self.dyn.vidx].copy()
        mass, known, jac = self.dyn.terms(q, v)
        s = self.dyn.data
        fm = self.dyn.mass[np.ix_(self.fingers, self.dyn.vidx)].copy()
        fk = (s.qfrc_bias - s.qfrc_passive)[self.fingers].copy()
        rot = s.site_xmat[self.site].reshape(3, 3).copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros_like(jp)
        mujoco.mj_jacSite(self.m, s, jp, jr, self.site)
        velocity = jp[:, self.dyn.vidx] @ v
        return q, v, mass, known, jac, fm, fk, rot, velocity

    def association(self):
        # Privileged contact GEOMETRY association, not contact force. In this
        # initial model-based pilot it prevents cabinet forces masquerading as
        # object grasp force. A deployable version needs perception/tactile input.
        target = np.zeros(2, bool)
        other = np.zeros(2, bool)
        for c in self.d.contact:
            if c.dist > 0.002:
                continue
            a, b = int(c.geom1), int(c.geom2)
            for f, gs in enumerate(self.fgeom):
                opposite = b if a in gs else (a if b in gs else None)
                if opposite is None:
                    continue
                if opposite in self.target_geoms:
                    target[f] = True
                else:
                    other[f] = True
        return target & ~other

    def after(self, before, index, truth=False):
        q, v, mass, known, jac, fm, fk, rot, velocity = before
        after = self.d.qvel[self.dyn.vidx].copy()
        estimate = reconstruct(
            mass,
            known,
            self.dyn.damping,
            v,
            after,
            self.d.qfrc_actuator[self.arm],
            self.dyn.local,
            jac,
            self.dt,
            self.dyn.friction,
            self.dyn.limit_rows(q),
        )
        fm[np.arange(2), self.flocal] += self.dt * self.fdamping
        fr = (fm @ ((after - v) / self.dt) + fk - self.d.qfrc_actuator[self.fingers]) * np.array(
            [1.0, -1.0]
        )
        finger_q = q[self.flocal]
        margin = np.minimum(finger_q - self.frange[:, 0], self.frange[:, 1] - finger_q)
        usable = margin > 0.0005
        # Friction is bounded by model frictionloss; do not confuse endstop force with grasp force.
        flo = fr - self.friction
        fhi = fr + self.friction
        s = self.sensor
        alpha = 1 - np.exp(-self.dt / 0.01)
        s["finger_ema"] = (1 - alpha) * s["finger_ema"] + alpha * fr
        e = s["observer"].update(estimate["wrench"], estimate["observable"])
        observed = (e["contact"] is True) or bool(
            np.any(usable & (s["finger_ema"] > self.cal.get("finger_contact_on", 3.0)))
        )
        s["on"] = s["on"] + 1 if observed else 0
        s["off"] = s["off"] + 1 if not observed else 0
        if s["on"] >= 3:
            s["contact"] = True
        if s["off"] >= 5:
            s["contact"] = False
        closing = bool(np.asarray(self.actions[index]["action.gripper_close"]) >= 0.5)
        fmin = self.cal.get("fmin", 2.0)
        delta = self.cal.get("establish_margin", 1.0)
        associated = self.association()
        good = closing and bool(np.all(usable & associated) & np.all(flo >= fmin + delta))
        s["established"] = s["established"] + 1 if good else 0
        previous = s["mode"]
        if not closing:
            s["release_phase"] = s["release_phase"] or s["ever_stable"]
            s["ever_stable"] = False
            s["established"] = 0
            s["establish_age"] = 0
        else:
            s["release_phase"] = False
        if not estimate["observable"] and not np.any(usable):
            mode = "Unknown"
        elif closing and s["established"] >= self.cal.get("establish_ticks", 10):
            mode = "Stable"
            s["ever_stable"] = True
        elif closing and s["ever_stable"] and not np.all(usable & associated & (flo >= fmin)):
            mode = "Loss"
        elif s["contact"]:
            mode = "Establish"
        else:
            mode = "Free"
        s["mode"] = mode
        s["establish_age"] = (
            s["establish_age"] + 1 if closing and s["contact"] and not s["ever_stable"] else 0
        )
        row = dict(
            time=float(self.d.time) - self.start,
            index=index,
            mode=mode,
            previous_mode=previous,
            contact=s["contact"],
            wrench=estimate["wrench"],
            observable=estimate["observable"],
            finger_est=fr,
            finger_lo=flo,
            finger_hi=fhi,
            finger_usable=usable,
            speed=float(np.linalg.norm(velocity)),
            eef_velocity=velocity,
            rotation=rot,
            arm_q=self.d.qpos[self.m.jnt_qposadr[self.m.dof_jntid[self.arm]]].copy(),
            arm_v=self.d.qvel[self.arm].copy(),
            arm_a=((after - v) / self.dt)[self.dyn.local],
            actuator=self.d.qfrc_actuator[self.arm].copy(),
            ctrl=self.d.ctrl.copy(),
            distance=self.distance(),
            closing=closing,
            unexplained=estimate["unexplained"],
            pair_associated=associated,
            force_required=s["ever_stable"] and closing,
            release_phase=s["release_phase"],
            establish_age=s["establish_age"],
        )
        if truth:
            row.update(self.truth())
        s["last"] = row
        return row

    def truth(self):
        target_force = np.zeros(2)
        all_force = np.zeros(2)
        peak = 0.0
        pairs = set()
        net = np.zeros(6)
        origin = self.d.site_xpos[self.site]
        rot = self.d.site_xmat[self.site].reshape(3, 3)
        for i, c in enumerate(self.d.contact):
            if c.efc_address < 0:
                continue
            gs = [int(c.geom1), int(c.geom2)]
            rb = next((k for k, g in enumerate(gs) if g in self.hand_geoms), None)
            if rb is None or gs[1 - rb] in self.hand_geoms:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, f)
            sign = -1 if rb == 0 else 1
            force = sign * c.frame.reshape(3, 3).T @ f[:3]
            moment = sign * c.frame.reshape(3, 3).T @ f[3:]
            peak = max(peak, float(np.linalg.norm(force)))
            net += np.r_[rot.T @ force, rot.T @ (moment + np.cross(c.pos - origin, force))]
            projected = np.zeros(self.m.nv)
            mujoco.mj_applyFT(
                self.m, self.d, force, moment, c.pos, int(self.m.geom_bodyid[gs[rb]]), projected
            )
            signed = projected[self.fingers] * np.array([1.0, -1.0])
            all_force += signed
            if gs[1 - rb] in self.target_geoms:
                target_force += signed
                if np.linalg.norm(force) > 0.1:
                    pairs.add((gs[rb], gs[1 - rb]))
        return dict(
            true_finger=target_force,
            true_all_finger=all_force,
            true_wrench=net,
            true_peak=peak,
            pair_count=len(pairs),
        )

    def command(self, index, ticks, predict=False, truth=False, hold=False):
        self.current_goal = index
        self.adapter.current = self.goals[index]
        self.adapter.hold_existing_goal = hold
        rows = []
        for tick in range(ticks):
            self.n.sim.step1()
            self.n._pre_action(self.encoded[index], policy_step=(tick == 0 and not hold))
            b = self.before()
            self.n.sim.step2()
            rows.append(self.after(b, index, truth))
            self.n._update_observables()
        self.n.timestep += 1
        self.n.cur_time += ticks * self.dt
        self.n._post_action(self.encoded[index])
        if not predict:
            self.rows.extend(rows)
        return rows

    def success(self):
        return bool(self.n._check_success())

    def close(self):
        self.m.geom_friction[:] = self.original_friction
        self.adapter.close()
        self.env.close()


def save_rows(path, rows):
    keys = [k for k in rows[0] if k not in ["mode", "previous_mode"]]
    arrays = {k: np.asarray([r[k] for r in rows]) for k in keys}
    arrays.update(
        mode=np.asarray([r["mode"] for r in rows]),
        previous_mode=np.asarray([r["previous_mode"] for r in rows]),
    )
    np.savez_compressed(path, **arrays)
