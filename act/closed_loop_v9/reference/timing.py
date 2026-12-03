"""Pure timing and resolved-controller-reference sampling for replay diagnostics."""

import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def command_ticks(hz, physics_hz, end_tick):
    if not 0 < hz <= physics_hz:
        raise ValueError("Unsupported command rate")
    result = []
    n = 0
    while True:
        tick = math.ceil(n * physics_hz / hz - 1e-10)
        if tick >= end_tick:
            break
        result.append(tick)
        n += 1
    return result


def sample_goals(goals, source_time, source_hz, speed=1.0, interpolation="linear"):
    u = np.clip(source_time * source_hz, 0, len(goals) - 1)
    if abs(u - round(float(u))) < 1e-10:
        u = float(round(float(u)))
    i = int(math.floor(u))
    j = min(i + 1, len(goals) - 1)
    w = float(u - i) if interpolation == "linear" else 0.0
    out = {}
    for part, fields in goals[i].items():
        out[part] = {}
        for name, value in fields.items():
            a = np.asarray(value)
            b = np.asarray(goals[j][part][name])
            if "gripper" in part:
                v = a.copy()
            elif w == 0.0:
                v = a.copy()
            elif name == "goal_ori":
                v = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([a, b])))([w]).as_matrix()[0]
            else:
                v = (1 - w) * a + w * b
            if name in ("goal_vel", "goal_qvel") and "gripper" not in part:
                v = v * speed
            out[part][name] = v
    return out, i, w


def action_vector(wrapper, raw):
    mapped = wrapper.key_converter.unmap_action({k: np.asarray(v) for k, v in raw.items()})
    cc = wrapper.env.robots[0].composite_controller
    result = np.zeros(cc.action_limits[0].shape)
    for part, (a, b) in cc._action_split_indexes.items():
        result[a:b] = mapped.pop("robot0_" + part)
    result[-1] = mapped.pop("robot0_base_mode")
    assert not mapped
    return result


class GoalOverride:
    def __init__(self, native):
        self.cc = native.robots[0].composite_controller
        self.original = self.cc.set_goal
        self.current = None
        for c in self.cc.part_controllers.values():
            for field in ["interpolator", "interpolator_pos", "interpolator_ori"]:
                if getattr(c, field, None) is not None:
                    raise ValueError("Unsupported internal interpolator")
        self.cc.set_goal = self.set_goal

    def set_goal(self, action):
        self.original(action)
        for part, fields in self.current.items():
            for name, value in fields.items():
                setattr(self.cc.part_controllers[part], name, np.asarray(value).copy())

    def close(self):
        self.cc.set_goal = self.original
