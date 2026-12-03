"""Carry-specific slip transition and final-success models for mixed-speed replanning."""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import expit

from .drawer_carry_experiment import (
    BUDGET,
    HORIZON,
    OUT,
    SPEEDS,
    CarryRecorder,
    completed,
    result_path,
    run_arm,
    save_arm,
    training_file,
)
from .drawer_event_report import logistic_fit
from .drawer_offset_success_m8 import RATES, best_speed_plan
from .drawer_pilot import CONTROL_MS, PERIOD, plan_control_ticks, save
from .drawer_report import read


@njit(cache=True)
def features(frame, boundary, length, slip, velocity, grasped, rate):
    displacement = min(slip / 0.02, 4.0)
    drift = min(4.0, max(-4.0, velocity / 0.1))
    remaining = min(4.0, (boundary - frame) / 4000.0)
    progress = frame / (100.0 * length)
    lost = 1.0 - grasped
    a = (rate - 100.0) / 25.0
    return np.array(
        [
            1.0,
            displacement,
            drift,
            lost,
            progress,
            remaining,
            a,
            a * a,
            a * displacement,
            a * drift,
            a * lost,
            a * remaining,
        ]
    )


def read_training_branch(demo, index):
    return read(training_file(demo, index))


def fit_models(training, *, read_branch=read_training_branch, output=OUT, speeds=SPEEDS):
    for seed, demos in training.items():
        xs, ys, deltas, weights = [], [], [], []
        reached = []
        discordant = 0
        for demo in demos:
            branches = [read_branch(demo, i) for i in range(len(speeds))]
            if any(b["entry"] != branches[0]["entry"] for b in branches):
                raise ValueError(f"Unequal carry entries in training scene {demo}")
            if branches[0]["entry"] is None:
                if any(
                    b["rows"]
                    or (b["success"], b["seconds"])
                    != (branches[0]["success"], branches[0]["seconds"])
                    for b in branches
                ):
                    raise ValueError(f"Divergent pre-carry training results in {demo}")
                continue
            reached.append(demo)
            discordant += len({b["success"] for b in branches}) > 1
            for i, b in enumerate(branches):
                rows = b["rows"]
                if not rows or b["index"] != i or b["demo"] != demo:
                    raise ValueError(f"Missing training trajectory for {demo}/{i}")
                for (
                    slip,
                    vel,
                    grasped,
                    pos,
                    tick,
                    end,
                    length,
                    prev,
                    speed,
                    duration,
                    next_slip,
                ) in rows:
                    if speed != speeds[i] or duration not in (1, 2):
                        raise ValueError(f"Invalid carry command at {demo}/{tick}")
                    xs.append(
                        features(
                            round(pos * 100),
                            round(end * 100),
                            length,
                            slip,
                            vel,
                            grasped,
                            round(speed * 100),
                        )
                    )
                    ys.append(int(b["success"]))
                    deltas.append((next_slip - slip) / duration)
                    weights.append(1.0 / (len(speeds) * len(rows)))
        if not reached or not np.isclose(sum(weights), len(reached)):
            raise ValueError(f"Missing or unbalanced carry data for seed {seed}")
        x, y, w = np.asarray(xs), np.asarray(ys), np.asarray(weights)
        g = logistic_fit(x, y, w)
        # Both fits give each original reached scene unit total weight.
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0
        f = np.linalg.solve(x.T @ (w[:, None] * x) + penalty, x.T @ (w * np.asarray(deltas)))
        save(
            output / "models" / f"s{seed}.json",
            dict(
                seed=int(seed),
                budget=BUDGET,
                fit_scenes=demos,
                reached_scenes=reached,
                speed_discordant_scenes=discordant,
                carry_observations=len(y),
                f=f.tolist(),
                g=g.tolist(),
                weighted_success=float(np.average(y, weights=w)),
            ),
        )


@lru_cache(maxsize=10)
def model(seed):
    return read(OUT / "models" / f"s{seed}.json")


class CarryPolicy(CarryRecorder):
    command_ms = PERIOD
    rates = RATES

    def __init__(self, seed, demo, *, horizon=HORIZON, command_ms=PERIOD, rates=RATES):
        super().__init__(None)
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("The planning horizon must be a positive number of commands")
        self.horizon = horizon
        if not isinstance(command_ms, int) or command_ms < CONTROL_MS:
            raise ValueError("A carry command must span at least one native control tick")
        self.command_ms = command_ms
        self.rates = tuple(rates)
        if (
            not self.rates
            or any(type(r) != int for r in self.rates)
            or self.rates[0] != 100
            or self.rates[-1] > 125
            or self.rates != tuple(sorted(set(self.rates)))
        ):
            raise ValueError("Expected increasing integer rates starting at 100 and at most 125")
        fit = model(seed)
        if fit["seed"] != seed or fit["budget"] != BUDGET or demo in fit["fit_scenes"]:
            raise ValueError("Evaluation parent or budget mismatch")
        self.f, self.g = np.array(fit["f"]), np.array(fit["g"])

    def reset(self, *args):
        super().reset(*args)
        self.queue = []
        self.bound = -1
        self.decisions = []
        self.revoked = 0

    def state_features(self, state, rate):
        frame, tick, slip, velocity = state
        return features(frame, self.bound, self.length, slip, velocity, self.grasped, rate)

    def logits(self, state):
        return np.array([self.state_features(state, r) @ self.g for r in self.rates])

    def accepted(self, state):
        logits = self.logits(state)
        return logits >= logits[0]

    def step(self, state, boundary, rate):
        frame, tick, slip, vel = state
        hold_ticks = plan_control_ticks(tick, self.command_ms, 1)[0]
        duration = min(hold_ticks, (boundary - frame + rate - 1) // rate)
        after = min(boundary, frame + rate * duration)
        delta = self.state_features(state, rate) @ self.f
        next_slip = max(0.0, slip + duration * delta)
        return after, tick + duration, next_slip, (next_slip - slip) / (0.05 * duration)

    def choose_plan(self, state, boundary):
        return best_speed_plan(state, boundary, self.horizon, self.accepted, self.step, self.rates)

    def select(self, obs):
        self.sample(obs)
        slip, vel, self.grasped, pos, tick, end, self.length, _ = self.current
        state = (round(pos * 100), tick, slip, vel)
        boundary = end * 100
        reason = "entry" if not self.decisions else "horizon"
        if boundary != self.bound:
            if self.decisions:
                reason = "mode_boundary"
        elif self.queue:
            rate = self.queue.pop(0)
            if rate == 100 or self.accepted(state)[self.rates.index(rate)]:
                return rate / 100.0
            self.revoked += 1
            reason = "revoked"
        self.bound = boundary
        plan = self.choose_plan(state, boundary)
        self.decisions.append(
            dict(
                tick=tick,
                frame=pos,
                reason=reason,
                slip_m=slip,
                p_success=expit(self.logits(state)).tolist(),
                plan=list(plan),
            )
        )
        self.queue = list(plan[1:])
        return plan[0] / 100.0


def adaptive_arm(case):
    if completed(case, "adaptive"):
        return
    fixed = read(result_path(case, "fixed"))
    if fixed["entry"] is None:
        # The controller is called only in CARRY. An identical prefix that ends
        # before CARRY is the complete physical trajectory of both policies.
        if sum(fixed["counts"]) or fixed["carry_ticks"]:
            raise ValueError("Contradictory no-carry control")
        save(result_path(case, "adaptive"), {**fixed, "arm": "adaptive"})
        return
    policy = CarryPolicy(case["seed"], case["demo"])
    r, _ = run_arm(case, policy)
    if policy.entry != fixed["entry"]:
        raise ValueError(f"Unmatched carry-entry state on {case}")
    if all(row[8] == 1.25 for row in policy.rows) and (
        r["success"],
        r["seconds"],
        len(policy.rows),
    ) != (fixed["success"], fixed["seconds"], sum(fixed["counts"])):
        raise ValueError(f"Identical carry commands produced different outcomes on {case}")
    save_arm(case, "adaptive", policy, r)
