"""Cube transfer with native rewards, paired physics and a learned action guard."""

import hashlib
from functools import lru_cache
from itertools import product
import numpy as np
from handoff_checkpoints_and_seeds import OUT, SPEEDS, actor, position, read, save
from policy_speed_env import create_speed_env
from handoff_safety_gp import LocalGP, state
from handoff_outcome_model import spread

EDGES = (90, 170, 220, 310)
PROGRAMS = [
    (0, grasp, lift, meet, 3) for grasp, lift, meet in product([1, 2, 3], [1, 2, 3], [1, 2])
]
PROGRAMS.extend([(0, 0, 0, 0, 0), (0, 1, 1, 1, 1)])
DEPTHS = [1] * len(PROGRAMS) + [2] * len(PROGRAMS)
PROGRAMS = PROGRAMS * 2


@lru_cache(12)
def guard(path):
    return LocalGP(read(path))


def episode(seed, domain, checkpoint, program, guard_file=None, acquire=False, trace=False):
    target = position(seed, "nominal")
    policy, model_sha = actor(checkpoint)
    env = create_speed_env(
        "pick_and_place",
        object_pose=target,
        seed=seed,
        randomize_object_pose=True,
        render_images=False,
        speed_values=SPEEDS,
    )
    try:
        obs = policy.configure_environment(env)
        phy = env.env.physics
        if domain in ("heavy", "shift"):
            phy.named.model.body_mass["box"] *= 1.25
            phy.named.model.body_inertia["box"] *= 1.25
        if domain in ("slip", "shift"):
            phy.named.model.geom_friction["red_box", 0] *= 0.8
        if domain != "nominal":
            phy.forward()
        assert np.allclose(phy.named.data.qpos["red_box_joint"], target, atol=1e-12, rtol=0)
        initial = hashlib.sha256(phy.data.qpos.tobytes() + phy.data.qvel.tobytes()).hexdigest()
        model = phy.model
        box = model.name2id("red_box", "geom")
        table = model.name2id("table", "geom")
        fingers = {
            side: [
                model.name2id(f"vx300s_{side}/10_{i}_gripper_finger", "geom")
                for i in ("left", "right")
            ]
            for side in ["left", "right"]
        }
        xyz = phy.data.geom_xpos
        z = float(xyz[box, 2])
        peak = z
        vz = 0.0
        lift = False
        free = left_hold = bad = 0
        first = None
        error = None
        done = False
        tr = []
        checked = veto = fallback = 0
        minimum = 1.0

        def features():
            return [
                env.policy_time / 400,
                (peak - z) / 0.06,
                vz,
                float(z) / 0.28,
                min(free, 10) / 6,
            ]

        while not done:
            q = SPEEDS[policy.select_action(obs)]
            t = env.policy_time
            planned = (
                q
                if program is None
                else (PROGRAMS[program][np.searchsorted(EDGES, t, side="right")] or q)
            )
            rate = planned
            x = features()
            eligible = t >= 125
            queried = False
            gain = 0.0
            if guard_file is not None and eligible:
                rates = SPEEDS if acquire else SPEEDS[: SPEEDS.index(planned) + 1]
                bound, info = guard(guard_file).scores(
                    x, rates, 1 if acquire else DEPTHS[program], acquire
                )
                allowed = np.flatnonzero(bound >= 0)
                if not len(allowed):
                    j = 0
                    fallback += 1
                elif acquire:
                    j = int(allowed[np.argmax(info[allowed])])
                    queried = True
                    gain = float(info[j])
                else:
                    j = int(allowed[-1])
                rate = rates[j]
                checked += 1
                veto += int(rate != planned)
            env.begin_decision(rate, quantized=False)
            block_margin = 1.0
            for _ in range(10):
                obs, _, done, detail = env._step_physics(rate)
                if "physics_error" in detail:
                    error = str(detail["physics_error"])
                    break
                c = phy.data.ptr.contact
                a, b = c.geom1, c.geom2
                others = np.concatenate([b[a == box], a[b == box]])
                left = any(i in others for i in fingers["left"])
                right = any(i in others for i in fingers["right"])
                prev = z
                z = float(xyz[box, 2])
                vz = (z - prev) * 50
                lift = lift or bool((right or left) and z >= 0.055)
                if lift:
                    peak = max(z, peak)
                    free = 0 if left or right else free + 1
                    margin = min((0.030 - (peak - z)) / 0.030, (2.5 - free) / 2.5)
                    block_margin = min(block_margin, max(-1.0, margin))
                    minimum = min(minimum, margin)
                    bad += int(margin < 0)
                else:
                    peak = z
                left_hold = left_hold + 1 if left and table not in others else 0
                if detail["success"] and first is None:
                    first = env.physics_steps
                if done:
                    break
            if trace and eligible and not error:
                v = state(x)
                delta = state(features()) - v
                tr.append(
                    [
                        np.r_[v, (rate - 2) / 0.9].tolist(),
                        np.r_[delta, block_margin].tolist(),
                        queried,
                        gain,
                    ]
                )
        ok = first is not None and error is None
        return dict(
            seed=seed,
            initial=initial,
            policy=model_sha,
            ok=ok,
            ticks=env.physics_steps,
            first=first,
            bad_ticks=bad,
            clean=bool(ok and lift and not bad),
            retained=bool(ok and left_hold >= 5),
            error=error,
            checked=checked,
            veto=veto,
            fallback=fallback,
            margin=minimum,
            trace=tr if trace else [],
            mass=float(phy.named.model.body_mass["box"]),
            friction=float(phy.named.model.geom_friction["red_box", 0]),
        )
    finally:
        env.close()
