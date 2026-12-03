"""Headless shelf retrieval with the workspace FFW arm, articulated hand and free can."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

ASSETS = Path(
    os.environ.get("RIM_ASSETS", Path(__file__).resolve().parents[2] / "rim_v6-main/assets")
)
DT = 0.002
FRONT = 0.40
SHELF_Z = 1.00
HAND_Y = -0.2275
START = 0.32
LIFT = 0.065
# The can centre relative to the palm base at closure (forward, palmar, vertical).
OFFSET = np.array([0.128, 0.075, -0.007])
OPEN = np.zeros(20)
OPEN[:4] = [1.15, -0.3, 0, 0]
CLOSE = np.tile([0, 1.35, 1.25, 1.1], 5)
CLOSE[:4] = [0.6, -1.3, 0.65, 1.0]


def build_model():
    robot = ASSETS / "robot/ffw_sh5/ffw_sh5_fixed.xml"
    can = ASSETS / "object/grasp_objects/can/object.xml"
    root = ET.parse(robot).getroot()
    root.find("option").set("timestep", str(DT))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(robot.parent / mesh.get("file")))
    # Fix the unused joints and keep their visual geometry for replay.
    for body in root.iter("body"):
        active = body.get("name", "").startswith(("arm_r_link", "finger_r_link", "hx5_r"))
        if not active:
            for joint in body.findall("joint"):
                body.remove(joint)
        for geom in body.findall("geom"):
            if geom.get("class") != "visual":
                geom.set("contype", "1" if active else "0")
                geom.set("conaffinity", "6" if active else "0")
    for act in list(root.find("actuator")):
        if not act.get("joint", "").startswith(("arm_r_joint", "finger_r_joint")):
            root.find("actuator").remove(act)
    for tag in ("equality", "contact", "keyframe", "sensor"):
        for elem in root.findall(tag):
            root.remove(elem)
    cup = ET.parse(can).getroot()
    for elem in cup.find("asset"):
        if elem.tag == "mesh":
            elem.set("file", str(can.parent / elem.get("file")))
        root.find("asset").append(elem)
    world = root.find("worldbody")
    cup_body = cup.find("worldbody/body")
    cup_body.find("geom[@name='object_collision']").attrib.update(contype="2", conaffinity="5")
    world.append(cup_body)
    for name, pos, size in [
        ("deck", (0.60, HAND_Y, SHELF_Z - 0.055 - 0.012), (0.20, 0.19, 0.012)),
        ("back", (0.74, HAND_Y, SHELF_Z + 0.12), (0.01, 0.19, 0.12)),
        ("left", (0.59, HAND_Y + 0.19, SHELF_Z + 0.13), (0.19, 0.01, 0.13)),
        ("right", (0.59, HAND_Y - 0.19, SHELF_Z + 0.13), (0.19, 0.01, 0.13)),
        ("roof", (0.59, HAND_Y, SHELF_Z + 0.35), (0.19, 0.20, 0.01)),
    ]:
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            contype="4",
            conaffinity="3",
            rgba=".65 .48 .32 1",
            group="1",
        )
    ET.SubElement(
        world,
        "geom",
        name="stand",
        type="cylinder",
        pos=f".55 {HAND_Y + OFFSET[1]} {SHELF_Z - 0.0275}",
        size=".023 .0275",
        contype="4",
        conaffinity="3",
        rgba=".4 .4 .45 1",
    )
    ET.SubElement(world, "light", pos="1 -1 3", dir="-.25 .3 -1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Shelf:
    def __init__(self):
        self.m = m = build_model()
        self.d = mj.MjData(m)
        self.arm = np.array([m.joint(f"arm_r_joint{i}").qposadr[0] for i in range(1, 8)])
        self.fingers = np.array([m.joint(f"finger_r_joint{i}").qposadr[0] for i in range(1, 21)])
        self.arm_ctrl = np.array([m.actuator(f"arm_r_joint{i}").id for i in range(1, 8)])
        self.finger_ctrl = np.array([m.actuator(f"finger_r_joint{i}").id for i in range(1, 21)])
        self.palm = m.body("hx5_r_base").id
        self.can = m.body("object").id
        self.can_q = m.joint("object_free_joint").qposadr[0]
        self.can_geom = m.geom("object_collision").id
        hand_geoms = np.flatnonzero(m.geom_contype == 1)
        self.finger_geoms = set(
            g for g in hand_geoms if m.body(m.geom_bodyid[g]).name.startswith("finger_r")
        )
        self.xgrid = np.arange(0.28, 0.651, 0.005)
        self.zgrid = np.arange(0, 0.081, 0.005)
        self.table = self.make_ik_table()

    def make_ik_table(self):
        m, d = self.m, mj.MjData(self.m)
        # Planar FK of the three pitch joints, evaluated from actual MJCF offsets.
        offsets = np.array([[0.041004, -0.300], [-0.041004, -0.253], [0, -0.1665]])
        base = np.array([0.0055, 1.4316])

        def residual(q, target):
            angles = np.cumsum(q)
            c, s = np.cos(angles), np.sin(angles)
            dx, dz = offsets.T
            end = base + [c @ dx + s @ dz, -s @ dx + c @ dz]
            return [*(end - target), 0.25 * (angles[-1] + np.pi / 2)]

        table = np.empty((len(self.xgrid), len(self.zgrid), 3))
        guess = [0.3, -1.6, -0.27]
        for i, x in enumerate(self.xgrid):
            for j, z in enumerate(self.zgrid):
                target = np.array([x - OFFSET[0], SHELF_Z + 0.055 + z - OFFSET[2]])
                sol = least_squares(
                    residual,
                    guess,
                    args=(target,),
                    bounds=([-3.14, -2.9361, -1.57], [3.14, 1.0786, 1.57]),
                )
                guess = sol.x
                table[i, j] = guess
            d.qpos[self.arm[[0, 3, 5]]] = table[i, 0]
            mj.mj_forward(m, d)
            if np.linalg.norm((d.xpos[self.palm] + OFFSET)[[0, 2]] - [x, SHELF_Z + 0.055]) > 0.001:
                raise RuntimeError(f"IK mismatch at {x}: {d.xpos[self.palm] + OFFSET}")
        return table

    def reference(self, x, z):
        i = np.clip((x - self.xgrid[0]) / 0.005, 0, len(self.xgrid) - 1.000001)
        j = np.clip(z / 0.005, 0, len(self.zgrid) - 1.000001)
        a, b = int(i), int(j)
        u, v = i - a, j - b
        out = np.zeros(7)
        out[[0, 3, 5]] = (1 - u) * ((1 - v) * self.table[a, b] + v * self.table[a, b + 1]) + u * (
            (1 - v) * self.table[a + 1, b] + v * self.table[a + 1, b + 1]
        )
        return out

    def reset(self, depth, wall_gap, mass_scale=1.0, side=0.19):
        m, d = self.m, self.d
        m.geom_pos[m.geom("left").id, 1] = HAND_Y + side
        m.geom_pos[m.geom("back").id, 0] = depth + wall_gap + 0.01
        m.geom_pos[m.geom("stand").id, :2] = [depth, HAND_Y + OFFSET[1]]
        m.body_mass[self.can] = 0.08 * mass_scale
        m.body_inertia[self.can] = (
            np.array([0.000102446667, 0.000102446667, 0.00004356]) * mass_scale
        )
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        d.qpos[self.can_q : self.can_q + 3] = [depth, HAND_Y + OFFSET[1], SHELF_Z + 0.0551]
        d.qpos[self.fingers] = OPEN
        d.ctrl[self.finger_ctrl] = OPEN
        d.qpos[self.arm] = self.reference(START, 0)
        d.ctrl[self.arm_ctrl] = d.qpos[self.arm]
        mj.mj_forward(m, d)
        self.depth = depth
        self.target_x = START
        self.target_z = 0.0
        self.elapsed = 0

    def metrics(self):
        d = self.d
        can_pos = d.xpos[self.can]
        axis = d.xmat[self.can].reshape(3, 3)[:, 2]
        extent_x = 0.033 * np.sqrt(max(0, 1 - axis[0] ** 2)) + 0.055 * abs(axis[0])
        pairs = d.contact.geom[d.contact.dist <= 0.0002]
        other = pairs[(pairs == self.can_geom).any(axis=1)].sum(axis=1) - self.can_geom
        fingers = sum(g in self.finger_geoms for g in other)
        return can_pos[0] + extent_x, fingers

    def step(self, q, close):
        m, d = self.m, self.d
        # Gravity feed-forward through the same bounded XML position actuators.
        kp = m.actuator_gainprm[self.arm_ctrl, 0]
        d.ctrl[self.arm_ctrl] = q + d.qfrc_bias[self.arm] / kp
        d.ctrl[self.finger_ctrl] = OPEN + (CLOSE - OPEN) * close
        mj.mj_step(m, d)
        mj.mj_fwdPosition(m, d)
        self.elapsed += 1
