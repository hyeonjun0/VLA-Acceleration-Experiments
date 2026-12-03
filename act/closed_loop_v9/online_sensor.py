"""Causal residual sensors adapted to all six tasks; force truth is evaluation only."""

import copy
import numpy as np
import mujoco
from sensor_reference import Replay
from detector import RobotDynamics, ContactDetector


class OnlineSensor(Replay):
    def __init__(self, n, task, cal):
        self.n = n
        self.task = task
        self.cal = cal
        self.m = n.sim.model._model
        self.robot = n.robots[0]
        self.dt = float(self.m.opt.timestep)
        self.arm = np.asarray(self.robot.part_controllers["right"].qvel_index)
        self.fingers = np.asarray(self.robot.part_controllers["right_gripper"].qvel_index)
        self.site = self.m.site("gripper0_right_grip_site").id
        self.dyn = RobotDynamics(self.m, self.arm, self.site)
        self.flocal = np.array([list(self.dyn.vidx).index(v) for v in self.fingers])
        self.friction = self.m.dof_frictionloss[self.fingers].copy()
        self.fdamping = self.m.dof_damping[self.fingers].copy()
        self.fq = self.m.jnt_qposadr[self.m.dof_jntid[self.fingers]]
        self.frange = self.m.jnt_range[self.m.dof_jntid[self.fingers]].copy()
        self.sensor = dict(
            observer=ContactDetector(2.0),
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
        self.start = float(self.d.time)
        self.actions = []
        self.active = np.zeros(2, bool)
        self.per_finger_stable = np.zeros(2, int)
        target = {
            "OpenDrawer": "drawer",
            "OpenCabinet": "fxtr",
            "CloseFridge": "fxtr",
            "TurnOnMicrowave": "microwave",
        }.get(task)
        self.target_prefix = (
            n.objects["obj"].naming_prefix
            if task == "PickPlaceCounterToCabinet"
            else getattr(n, target).naming_prefix
            if target
            else None
        )
        self.target_geoms = [
            g
            for g in range(self.m.ngeom)
            if self.target_prefix
            and self.m.geom(g).name.startswith(self.target_prefix)
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        ]
        if task == "OpenDrawer":
            self.target_geoms = [
                g for g in self.target_geoms if "door_handle" in self.m.geom(g).name
            ]
        if task != "NavigateKitchen" and not self.target_geoms:
            raise ValueError("Missing task target geometry")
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
        self.profile = (
            "both_finger_hold"
            if task == "PickPlaceCounterToCabinet"
            else "observed_finger_set"
            if task in ["OpenDrawer", "OpenCabinet"]
            else "upper_only"
        )
        self.sensor["distance_previous"] = self.distance()
        self._post_data = mujoco.MjData(self.m)
        self._post_jp = np.zeros((3, self.m.nv))
        self._post_jr = np.zeros_like(self._post_jp)

    def distance(self):
        return np.inf if not self.target_geoms else super().distance()

    def sample(self, before, action, truth=False):
        self.actions = [action]
        row = self.after(before, 0, truth)
        # MjData's kinematic arrays still describe step1 after step2 changed qpos/qvel.
        # Refresh only a private kinematic copy so every state constraint refers to
        # the achieved endpoint, without changing simulator dynamics or render state.
        self._post_data.qpos[:] = self.d.qpos
        self._post_data.qvel[:] = self.d.qvel
        mujoco.mj_kinematics(self.m, self._post_data)
        mujoco.mj_comPos(self.m, self._post_data)
        mujoco.mj_jacSite(self.m, self._post_data, self._post_jp, self._post_jr, self.site)
        row["speed_before_step"] = row["speed"]
        row["eef_velocity_before_step"] = row["eef_velocity"].copy()
        row["eef_velocity"] = self._post_jp @ self._post_data.qvel
        row["speed"] = float(np.linalg.norm(row["eef_velocity"]))
        row["distance_before_step"] = row["distance"]
        row["distance"] = self.post_distance()
        previous = self.sensor.get("distance_previous", row["distance"])
        row["normal_closing_speed"] = (
            max(0.0, (previous - row["distance"]) / self.dt)
            if np.isfinite(previous) and np.isfinite(row["distance"])
            else 0.0
        )
        self.sensor["distance_previous"] = row["distance"]
        good = (
            row["closing"]
            & row["finger_usable"]
            & row["pair_associated"]
            & (row["finger_lo"] >= self.cal.get("fmin", 2.0) + 1.0)
        )
        self.per_finger_stable = np.where(good, self.per_finger_stable + 1, 0)
        if not row["closing"]:
            self.active[:] = False
        if self.profile == "observed_finger_set":
            self.active |= self.per_finger_stable >= 10
        elif self.profile == "both_finger_hold":
            self.active[:] = row["force_required"]
        else:
            self.active[:] = False
        row["required_fingers"] = self.active.copy()
        row["force_required"] = bool(self.active.any())
        row["profile"] = self.profile
        row["net_force_est_N"] = float(np.linalg.norm(row["wrench"][:3]))
        row["target_contact_observed"] = bool(np.any(row["pair_associated"]))
        # Release and contact loss never erase a latched finger requirement unless
        # the policy explicitly opens the gripper. Upper-only tasks have no grasp lower bound.
        self.sensor["last"] = row
        return row

    def capture(self):
        return copy.deepcopy((self.sensor, self.active, self.per_finger_stable))

    def reset_capture(self, state):
        self.sensor, self.active, self.per_finger_stable = copy.deepcopy(state)

    def post_distance(self):
        if not self.target_geoms:
            return np.inf
        closest = 0.3
        d = self._post_data
        for a in self.hand_geoms:
            for b in self.target_geoms:
                if (
                    np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b])
                    - self.m.geom_rbound[a]
                    - self.m.geom_rbound[b]
                    > closest
                ):
                    continue
                closest = min(
                    closest, float(mujoco.mj_geomDistance(self.m, d, a, b, closest, None))
                )
        return closest


def check_constraints(row, cal):
    bad = []
    q = np.asarray(cal["joint_ranges"])
    tol = cal["position_tolerance"]
    if np.any((row["arm_q"] < q[:, 0] - tol) | (row["arm_q"] > q[:, 1] + tol)):
        bad.append("joint_position")
    if np.any(abs(row["arm_v"]) > cal["velocity_caps"]):
        bad.append("joint_velocity")
    if np.any(abs(row["arm_a"]) > cal["acceleration_caps"]):
        bad.append("joint_acceleration")
    if np.any(abs(row["actuator"]) > cal["torque_caps"]):
        bad.append("torque")
    if row["speed"] > cal["free_speed"]:
        bad.append("free_speed")
    # This upper bound is on estimated NET hand force, not every local contact force.
    if row["net_force_est_N"] > cal["net_force_upper_N"]:
        bad.append("estimated_net_force_upper")
    active = row["required_fingers"]
    if np.any(active):
        if not np.all((row["finger_usable"] & row["pair_associated"])[active]):
            bad.append("required_pair_unobservable")
        if np.any(row["finger_lo"][active] < cal["fmin"]):
            bad.append("force_lower")
        if np.any(row["finger_hi"][active] > cal["fmax"]):
            bad.append("force_upper")
    elif not row["release_phase"]:
        distance = max(0.0, row["distance"] - 0.01 - row["speed"] * 0.004)
        cap = min(cal["free_speed"], np.sqrt(cal["touch_speed"] ** 2 + 2.0 * distance))
        if row["speed"] > cap + 1e-6:
            bad.append("approach_speed")
    # Unknown wrench directions are logged; the estimate is not a full wrench bound.
    return bad
