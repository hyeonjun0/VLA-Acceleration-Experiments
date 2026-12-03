"""Headless robosuite Stack physics, served to the CPU Rainbow process via JSON."""

import contextlib
import json
import sys

import numpy as np

PERIOD = 0.05


class StackMotion:
    def __init__(self):
        import robosuite as suite

        cfg = suite.load_composite_controller_config(robot="Panda")
        cfg["body_parts"]["right"]["input_ref_frame"] = "world"
        self.env = suite.make(
            "Stack",
            robots="Panda",
            controller_configs=cfg,
            seed=41,
            initialization_noise=None,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            renderer="mujoco",
            render_camera=None,
            hard_reset=False,
            control_freq=20,
            ignore_done=True,
        )

    def reset(self, c, offset):
        e = self.env
        e.reset()
        self.offset = offset
        for cube, xy, z in [(e.cubeA, c[:2], 0.8201), (e.cubeB, c[2:], 0.8251)]:
            e.sim.data.set_joint_qpos(cube.joints[0], np.array([*xy, z, 1.0, 0.0, 0.0, 0.0]))
            e.sim.data.set_joint_qvel(cube.joints[0], np.zeros(6))
        e.sim.forward()
        self.steps = 0
        self.stage = 0
        self.best_hold = 0
        self.hold = 0
        self.transport_offset = np.zeros(3)
        return self.positions().tolist()

    def positions(self):
        e = self.env
        return np.array(
            [
                e.sim.data.site_xpos[e.robots[0].eef_site_id["right"]],
                e.sim.data.body_xpos[e.cubeA_body_id],
                e.sim.data.body_xpos[e.cubeB_body_id],
            ]
        )

    def tick(self, goal, grip, released=False):
        error = goal - self.positions()[0]
        action = np.r_[np.clip(1.6 * error / 0.05, -1.0, 1.0), 0.0, 0.0, 0.0, grip]
        self.env.step(action)
        self.steps += 1
        if released:
            self.hold = self.hold + 1 if self.env._check_success() else 0
            self.best_hold = max(self.hold, self.best_hold)

    def move(self, goal, speed, grip, settle=5, released=False):
        start = self.positions()[0]
        n = max(1, int(np.ceil(np.linalg.norm(goal - start) / (speed * PERIOD))))
        for i in range(1, n + 1):
            self.tick(start + (goal - start) * (i / n), grip, released)
        for _ in range(settle):
            self.tick(goal, grip, released)

    def phase(self, speed):
        eef, a, b = self.positions()
        e = self.env
        stage = self.stage
        if stage == 0:
            goal = a + [0, 0, 0.105]
            self.move(goal, speed, -1.0)
            margin = 0.025 - np.linalg.norm(self.positions()[0] - goal)
            status = "approach_miss"
        elif stage == 1:
            goal = a + [0, 0, self.offset]
            self.move(goal, speed, -1.0)
            for _ in range(12):
                self.tick(goal, 1.0)
            eef, a, b = self.positions()
            self.transport_offset = eef - a
            grasp = e._check_grasp(e.robots[0].gripper, e.cubeA)
            margin = 0.02 if grasp else -0.02
            status = "missed_grasp"
        elif stage == 2:
            self.move(eef + [0, 0, 0.12], speed, 1.0)
            goal = b + [0, 0, 0.145] + self.transport_offset
            self.move(goal, speed, 1.0)
            _, a, b = self.positions()
            miss = np.linalg.norm(a[:2] - b[:2])
            margin = min(a[2] - 0.845, 0.027 - miss)
            status = "transport_failed"
        else:
            goal = b + [0, 0, 0.046] + self.transport_offset
            self.move(goal, speed, 1.0, settle=7)
            for _ in range(9):
                self.tick(goal, -1.0, True)
            self.move(goal + [0, 0, 0.08], speed, -1.0, settle=12, released=True)
            # At the end the tower must still be free-standing and stable.
            _, a, b = self.positions()
            margin = min(0.025, 0.025 - np.linalg.norm(a[:2] - b[:2]), (self.hold - 9.5) * 0.003)
            status = "stack_unstable"
        self.stage += 1
        eef, a, b = self.positions()
        state_out = float(np.clip(eef[0] - goal[0], -0.1, 0.1))
        return dict(
            status="ok" if margin >= 0 else status,
            margin=float(margin),
            state=state_out,
            sim_s=self.steps * PERIOD,
            hold_s=self.hold * PERIOD,
            cube_a=a.tolist(),
            cube_b=b.tolist(),
        )


def main():
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        env = StackMotion()
        for line in sys.stdin:
            cmd, args = json.loads(line)
            result = env.reset(*args) if cmd == "reset" else env.phase(*args)
            print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    main()
