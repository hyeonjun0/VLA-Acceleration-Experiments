"""Physical contact-state attribution on the published bimanual peg-insertion task."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from policy_speed_env import create_speed_env
from speed_policy import RainbowSpeedPolicy
from .peg_safety_gp import Guard, SCALE

OUT = Path(__file__).resolve().parents[2] / "robocasa_fasal/results/speedtuning_9h_20261201"
ROOT = OUT / "insertion"
GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
FREE = (0.5, 1.0, 1.5, 2.0)
CONTACT = GRID[:-1]
OFF = {"initial": 120100, "cal": 121100, "acquire": 122100, "test": 123100}
GEOMS = ("red_peg", "socket-1", "socket-2", "socket-3", "socket-4", "pin")


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def file(group, domain, arm, i):
    return ROOT / group / domain / arm / f"{OFF[group] + i}.json"


class Monitor:
    def __init__(self, p):
        self.p = p
        self.start = p.named.data.xpos[["peg", "socket"]].copy()
        self.peak = 0
        self.stage = 0
        self.lost = 0
        self.high = self.start[:, 2].copy()
        self.events = {}
        self.shift = 0.0
        self.drop = 0.0
        self.distance = 0.0
        self.update(0, 0)

    def update(self, stage, tick):
        self.stage = int(stage)
        self.peak = max(self.stage, self.peak)
        if self.stage not in self.events:
            self.events[self.stage] = tick
        pos = self.p.named.data.xpos[["peg", "socket"]].copy()
        self.shift = float(np.max(np.linalg.norm(pos[:, :2] - self.start[:, :2], axis=1)))
        if self.peak >= 2:
            self.high = np.maximum(self.high, pos[:, 2])
            self.lost = self.lost + 1 if stage < 2 else 0
        self.drop = float(max(0, np.max(self.high - pos[:, 2]))) if self.peak >= 2 else 0.0
        self.distance = float(np.linalg.norm(pos[0] - pos[1]))
        self.z = float(np.mean(pos[:, 2] - self.start[:, 2]))

    def state(self, phase):
        return [
            self.shift if phase == "pre" else self.drop,
            float(self.lost),
            self.distance,
            self.z,
            self.peak / 4.0,
        ]

    def margin(self, phase):
        return (
            (1 - self.shift / 0.025)
            if phase == "pre"
            else min(1 - self.drop / 0.025, (1.5 - self.lost) / 1.5)
        )


def loadgps(path):
    return {
        k: Guard(v) for k, v in json.loads(path.read_text()).items() if not v.get("unavailable")
    }


class FirstLiftMonitor(Monitor):
    def update(self, stage, tick):
        if self.peak < 2 and stage >= 2:
            self.high = self.p.named.data.xpos[["peg", "socket"]][:, 2].copy()
        super().update(stage, tick)


def run(
    group,
    domain,
    arm,
    i,
    policy=None,
    gps=None,
    model_id=None,
    *,
    first_lift=False,
    speed_cap=None,
    interrupt_on_socket=False,
    safety_menus=None,
    safety_profile=None,
):
    dest = file(group, domain, arm, i)
    seed = OFF[group] + i
    if dest.exists():
        cached = json.loads(dest.read_text())
        assert cached.get("model_id") == model_id and cached.get("first_lift", False) == first_lift
        return
    rng = np.random.default_rng(seed)
    env = create_speed_env("insertion", seed=seed, speed_values=GRID)
    try:
        obs = env.reset()
        p = env.env.physics
        body = ["peg", "socket"]
        before = p.named.model.body_mass[body].copy()
        if domain == "ood":
            for name in body:
                p.named.model.body_mass[name] *= 1.5
                p.named.model.body_inertia[name] *= 1.5
            for geom in GEOMS:
                p.named.model.geom_friction[geom, 0] *= 0.5
            p.forward()
        phys = dict(
            mass=p.named.model.body_mass[body].tolist(),
            friction=p.named.model.geom_friction[list(GEOMS), 0].tolist(),
        )
        mon = (FirstLiftMonitor if first_lift else Monitor)(p)
        initial = hashlib.sha256(p.data.qpos.tobytes() + p.data.qvel.tobytes()).hexdigest()
        trace = []
        nq = Counter()
        shock = -1
        success = False
        latency = 0.0
        bad_ticks = 0
        regressions = 0
        rejected = None
        while True:
            before_step = time.perf_counter()
            phase = "pre" if mon.peak == 0 else "post"
            stage = mon.stage
            start_tick = env.physics_steps
            menu = FREE if phase == "pre" else CONTACT
            chosen = {}
            x = mon.state(phase)
            safety_menu = safety_menus[phase] if safety_menus is not None else menu
            if arm == "scout":
                rate = float(rng.choice(safety_menu))
            elif arm == "native":
                rate = 1.0
            else:
                import torch

                with torch.inference_mode():
                    q = policy.network(torch.from_numpy(obs[None]))[0].numpy()
                ordering = np.argsort(-q, kind="stable")
                chosen["raw"] = GRID[ordering[0]]
                if arm == "uniform":
                    menu = FREE
                if arm == "floor":
                    menu = [v for v in menu if v >= 1.0]
                cand = [GRID[j] for j in ordering if GRID[j] in menu][:3]
                rate = cand[0]
                chosen.update(candidates=cand, proposed=rate)
                if arm == "grip15" and phase == "post":
                    rate = 1.5
                if arm == "fasal_fast" or speed_cap is not None:
                    current_gps = gps
                    if safety_profile is not None:
                        current_gps, safety_menu = safety_profile(env, mon, phase)
                    # Score every phase-legal first speed with the same conservative continuation.
                    if current_gps is None or phase not in current_gps:
                        raise ValueError(f"Missing active safety model for {phase}")
                    lower, _ = current_gps[phase].score(x, safety_menu, 3, backup=min(safety_menu))
                    cap = max(safety_menu) if speed_cap is None else speed_cap(env, mon, rate)
                    passing = [
                        v for v, bound in zip(safety_menu, lower) if bound >= 0.0 and v <= cap
                    ]
                    chosen.update(
                        candidates=list(safety_menu), lower=lower.tolist(), allowed=len(passing)
                    )
                    if speed_cap is not None:
                        chosen["cap"] = cap
                    if not passing:
                        rejected = dict(tick=start_tick, phase=phase, state=x, **chosen)
                        latency += time.perf_counter() - before_step
                        break
                    rate = max(passing)
                elif gps is not None:
                    good = []
                    gain = []
                    if safety_menus is not None and arm == "active":
                        cand = list(safety_menu)
                        chosen["candidates"] = cand
                    if phase in gps:
                        lower, gain = gps[phase].score(
                            x,
                            cand,
                            1 if arm == "one" else 3,
                            information=arm == "active" and nq[phase] < 6,
                            backup=min(cand),
                        )
                        good = np.flatnonzero(lower >= 0)
                    query = bool(len(good) and nq[phase] < 6 and arm in ("active", "random"))
                    if not len(good):
                        rate = min(cand)
                    elif query:
                        rate = cand[
                            good[np.argmax(gain[good])] if arm == "active" else rng.choice(good)
                        ]
                    else:
                        rate = cand[good[0]]
                    chosen.update(queried=query, fallback=not len(good), allowed=len(good))
                    nq[phase] += int(query)
                    assert rate in cand
                if arm.startswith("shock"):
                    if shock == -1 and phase == "post":
                        shock = 0
                    if shock in range(5):
                        rate = (
                            1.0
                            if shock == 0
                            else (1.5 if shock == 1 else (0.75 if arm == "shockslow" else 1.0))
                        )
                        chosen["pulse_step"] = shock
                        shock += 1
            latency += time.perf_counter() - before_step
            env.begin_decision(rate, quantized=False)
            vals = []
            for _ in range(10):
                obs, _, done, detail = env._step_physics(rate)
                prior = mon.stage
                mon.update(detail["task_reward"], env.physics_steps)
                regressions += int(prior >= 2 and mon.stage < 2)
                if phase == "post" or mon.peak == 0:
                    m = mon.margin(phase)
                    vals.append(m)
                    bad_ticks += int(m < 0)
                elif first_lift:
                    bad_ticks += int(mon.margin("post") < 0)
                if done or (interrupt_on_socket and mon.events.get(3) == env.physics_steps):
                    break
            trace.append(
                dict(
                    tick=start_tick,
                    ticks=env.physics_steps - start_tick,
                    phase=phase,
                    stage=stage,
                    end_stage=mon.stage,
                    x=x,
                    y=mon.state(phase),
                    margin=min(vals) if vals else None,
                    rate=float(rate),
                    **chosen,
                )
            )
            success = bool(detail["success"])
            if done:
                break
        stop_info = dict(rejected=rejected) if arm == "fasal_fast" or speed_cap is not None else {}
        store(
            dest,
            dict(
                seed=seed,
                initial=initial,
                domain=domain,
                model_id=model_id,
                first_lift=first_lift,
                physical=phys,
                events=mon.events,
                **stop_info,
                success=success,
                ticks=env.physics_steps,
                physics_hz=50,
                decision_seconds=latency,
                violating_ticks=bad_ticks,
                regressions=regressions,
                trace=trace,
            ),
        )
    finally:
        env.close()


def obs(e, phase, query=False):
    rows = []
    for r in e["trace"]:
        if r["phase"] != phase or r["margin"] is None or (query and not r.get("queried")):
            continue
        x = np.array(r["x"]) / SCALE
        rows.append(
            ([*x, r["rate"] / 2], [*(np.asarray(r["y"]) / SCALE - x), np.clip(r["margin"], -3, 1)])
        )
    return rows


def fit(rounds, method, *, paired_acquisition=True):
    models = {}
    rng = np.random.default_rng(120101)
    for phase in ["pre", "post"]:

        def read(group, i, arm):
            return json.loads(file(group, "nominal", arm, i).read_text())

        initial = [r for i in range(64) for r in obs(read("initial", i, "scout"), phase)]
        cal = [r for i in range(64) for r in obs(read("cal", i, "scout"), phase)]
        if len(initial) < 4 or len(cal) < 4:
            models[phase] = dict(unavailable=True)
            continue
        if len(initial) > 192:
            initial = [initial[i] for i in rng.choice(len(initial), 192, replace=False)]
        extra = []
        for i in range(8 * rounds):
            acquired = obs(read("acquire", i, method), phase, True)
            if paired_acquisition:
                other = "random" if method == "active" else "active"
                acquired = acquired[: len(obs(read("acquire", i, other), phase, True))]
            extra.extend(acquired)
        gp = Guard(
            dict(
                observations=initial + extra,
                multipliers=[1.645] * 6,
                initial=len(initial),
                acquired=len(extra),
            )
        )
        gp.calibrate(cal)
        models[phase] = gp.spec
    store(ROOT / f"{method}_{rounds}.json", models)


def main(a):
    if a.mode == "fit":
        fit(a.round, a.method)
        return
    if a.group in ("initial", "cal"):
        policy = None
        pid = None
    else:
        import torch

        torch.set_num_threads(1)
        path = OUT / "insertion.pt"
        policy = RainbowSpeedPolicy.load(path)
        pid = hashlib.sha256(path.read_bytes()).hexdigest()
    ids = {}
    models = {}
    for arm in a.arms:
        if arm in ("active", "random", "fasal", "fasal_random", "one", "fasal_fast"):
            key = "random" if arm in ("random", "fasal_random") else "active"
            path = ROOT / f"{key}_{a.round}.json"
            models[arm] = loadgps(path)
            ids[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    for i in range(a.start, a.stop):
        for domain in a.domains:
            for arm in np.random.default_rng(OFF[a.group] + i).permutation(a.arms):
                run(a.group, domain, arm, i, policy, models.get(arm), [pid, ids.get(arm)])
        if i % 10 == 0:
            print(a.group, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "fit"])
    p.add_argument("--group", default="initial")
    p.add_argument("--arms", nargs="+", default=["scout"])
    p.add_argument("--domains", nargs="+", default=["nominal"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=64)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--method", default="active")
    main(p.parse_args())
