"""Closed-loop m=8 evaluation of the archived binary outcome head on 685 placements."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import itertools

import numpy as np
from numba import njit

from .drawer_event_report import forecast
from .drawer_gp import OMEGA
from .drawer_offset_fasal import OFFSET, OUT as TRACKING, policy
from .drawer_offset_sweep import DisplacedEpisode
from .drawer_pilot import SPEEDS, replay, save
from .drawer_report import read, write_table

OUT = TRACKING.parent / "object_offset_685_success_g_m8"
BUDGETS = (4,)
REPORT_DIR = OUT / f"budget_{BUDGETS[0]}"
WINDOW = TRACKING.parent / "approach_windows_m8"
RATES = (100, 105, 110, 125)
HORIZON = 8


@njit(cache=True)
def target(ref, frame):
    # Reference positions use hundredths of a native (20 Hz) frame.
    index = min(frame // 100, len(ref) - 1)
    following = min(index + 1, len(ref) - 1)
    return ref[index] + (ref[following] - ref[index]) * ((frame % 100) / 100.0)


@njit(cache=True)
def advance(ref, weights, close, length, frame, tick, boundary, error, velocity, previous, rate):
    deadline = (tick * 50 // 60 + 1) * 60
    ticks = min((deadline + 49) // 50 - tick, (boundary - frame + rate - 1) // rate)
    after = min(boundary, frame + rate * ticks)
    start_ref = target(ref, frame)
    x = np.empty(14)
    x[:3] = error / 0.03
    x[3:6] = start_ref / 0.3
    x[6:9] = velocity / 0.4
    x[9:] = (
        min(1.0, (close - frame) / 2000.0),
        frame / (100.0 * length),
        ticks - 1.0,
        (rate - 100.0) / 25.0,
        (previous - 100.0) / 25.0,
    )
    angles = x @ OMEGA
    features = np.concatenate((np.cos(angles), np.sin(angles))) / 4.0
    change = features @ weights
    next_velocity = (target(ref, after) - start_ref + change) / (0.05 * ticks)
    return after, tick + ticks, error + change, next_velocity


@njit(cache=True)
def peak_feature(ref, weights, close, length, edges, frame, tick, error, velocity, previous, rate):
    peak = 0.0
    for _ in range(HORIZON):
        if frame == close:
            break
        boundary = edges[np.searchsorted(edges, frame, side="right")]
        frame, tick, error, velocity = advance(
            ref, weights, close, length, frame, tick, boundary, error, velocity, previous, rate
        )
        peak = max(peak, np.linalg.norm(error))
        previous = rate
    return min(4.0, peak / 0.025)


def best_speed_plan(state, boundary, horizon, accepted, step, rates=RATES):
    # Minimize the original elapsed + remaining / 1.25 objective. In integer
    # units each step adds 125*ticks - frame advance, which is nonnegative.
    best_cost, best = float("inf"), None

    def search(node, prefix, cost):
        nonlocal best, best_cost
        if cost > best_cost:
            return
        if node[0] == boundary or len(prefix) == horizon:
            padded = prefix + (100,) * (horizon - len(prefix))
            if cost < best_cost or (cost == best_cost and padded < best):
                best_cost, best = cost, padded
            return
        allowed = accepted(node)
        for rate, ok in zip(reversed(rates), reversed(allowed), strict=True):
            if ok:
                child = step(node, boundary, rate)
                extra = 125 * (child[1] - node[1]) - (child[0] - node[0])
                search(child, prefix + (rate,), cost + extra)

    search(state, (), 0)
    return best


class SuccessPolicy:
    horizon = HORIZON

    def __init__(self, case, budget):
        self.case = case
        self.tracker = policy(case["seed"], budget)
        head = fitted_head(case["seed"], budget)
        if case["demo"] in head["fit_scenes"]:
            raise ValueError(f"Evaluation parent in training for {case}")
        self.coef = np.array(head["coefficients"])
        self.weights = np.ascontiguousarray(self.tracker.weights[0])

    def reset(self, env, monitor, demo, close, length):
        self.tracker.reset(env, monitor, demo, close, length)
        self.env, self.monitor = env, monitor
        self.ref, self.close, self.length = self.tracker.ref, close * 100, length
        self.command_counts = Counter()
        self.queue = []
        self.previous, self.bound = 100, -1
        self.plans = self.revoked = 0
        self.checked = False

    def geometry(self):
        data, m = self.env.sim.data, self.env.sim.model
        region = self.monitor.region.geom
        rotation = data.geom_xmat[region].reshape(3, 3)
        size = m.geom_size[region]
        object_from_center = data.body_xpos[self.monitor.body] - data.geom_xpos[region]
        self.drawer_axes = rotation[:, :2].T
        self.object_local = self.drawer_axes @ object_from_center
        self.half_size = size[:2]

    def accepted(self, state):
        frame, tick, error, velocity, previous = state
        xyz = target(self.ref, frame) + error
        distance = np.linalg.norm(xyz) / 0.08
        clearance = min(self.half_size - np.abs(self.object_local - self.drawer_axes @ xyz)) / 0.07
        vel = np.linalg.norm(velocity) / 0.3
        # State-only terms cancel in logit(candidate) - logit(1x). The sigmoid is monotone.
        # The only remaining rollout feature, clipped peak error, is always in [0, 4].
        scale = np.array([0.2, 0.4, 1.0])
        interactions = np.clip(scale[:, None] * [1.0, distance, clearance, vel], -4.0, 4.0)
        direct = interactions @ self.coef[8:12]
        bound = 4.0 * abs(self.coef[12])
        result = [True]
        nominal_peak = None
        for rate, delta in zip(RATES[1:], direct):
            if delta > bound + 1e-12 or delta < -bound - 1e-12:
                result.append(bool(delta > 0))
                continue
            if nominal_peak is None:
                nominal_peak = self.peak(state, 100)
            diff = delta + self.coef[12] * (self.peak(state, rate) - nominal_peak)
            result.append(bool(diff >= 0))
        return result

    def peak(self, state, rate):
        return peak_feature(
            self.ref, self.weights, self.close, self.length, self.edges, *state, rate
        )

    def step(self, state, boundary, rate):
        frame, tick, error, velocity, previous = state
        result = advance(
            self.ref,
            self.weights,
            self.close,
            self.length,
            frame,
            tick,
            boundary,
            error,
            velocity,
            previous,
            rate,
        )
        return (*result, rate)

    def best_plan(self, state, boundary, horizon=HORIZON):
        return best_speed_plan(state, boundary, horizon, self.accepted, self.step)

    def audit_entry(self, obs, state):
        sim = self.env.sim
        digest = hashlib.sha256()
        for value in (
            sim.get_state().flatten(),
            sim.data._data.qacc_warmstart,
            sim.data._data.ctrl,
            obs["xyz"],
            obs["velocity"],
            [obs["tick"], obs["pos"]],
        ):
            digest.update(np.ascontiguousarray(value, dtype=np.float64).tobytes())
        if obs["pos"] != 0 or digest.hexdigest() != self.case["sha256"]:
            raise ValueError(f"Initial-state mismatch on {self.case}")
        first = archived_branch(self.case, 0)
        context = dict(first["context"], ref=self.ref)
        self.tracker.width = 0.0  # Only the nominal feature vector is used by the binary head.
        scores = []
        for speed, rate in zip(SPEEDS, RATES):
            x = forecast(context, speed, self.tracker)["x"][0]
            np.testing.assert_allclose(self.peak(state, rate), x[-1], atol=1e-10, rtol=1e-10)
            scores.append(x @ self.coef)
        if self.accepted(state) != list(np.asarray(scores) >= scores[0]):
            raise ValueError(f"Archived success head disagrees at entry on {self.case}")
        self.checked = True

    def select(self, obs):
        frame = round(obs["pos"] * 100)
        boundary = min(round(obs["end"] * 100), self.close)
        self.geometry()
        state = (
            frame,
            obs["tick"],
            obs["xyz"] - target(self.ref, frame),
            obs["velocity"],
            self.previous,
        )
        if not self.checked:
            self.edges = np.array([100 * int(e) for e in obs["path_ends"] if 100 * e <= self.close])
            self.audit_entry(obs, state)
        if self.queue and self.bound == boundary:
            rate = self.queue.pop(0)
            if rate == 100 or self.accepted(state)[RATES.index(rate)]:
                return rate / 100.0
            self.revoked += 1
        plan = self.best_plan(state, boundary)
        self.plans += 1
        self.bound, self.queue = boundary, list(plan[1:])
        return plan[0] / 100.0

    def observe(self, obs, speed, after_xyz, after_pos, after_tick):
        self.previous = round(speed * 100)
        self.command_counts[self.previous] += 1


@lru_cache(maxsize=20)
def fitted_head(seed, budget):
    return read(WINDOW / "models" / "full_approach" / f"s{seed}_b{budget}.json")


def archived_branch(case, speed_index):
    return read(OFFSET / "branches" / f"d{case['demo']}" / case["key"] / f"speed{speed_index}.json")


def evaluate(case, budget):
    dest = OUT / "episodes" / f"d{case['demo']}" / f"{case['key']}_b{budget}.json"
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["budget"] != budget:
            raise ValueError(f"Mismatched checkpoint at {dest}")
        return row
    base = archived_branch(case, 0)
    place = base["placement"]
    episode = DisplacedEpisode(place["dx_mm"], place["dy_mm"])
    controller = SuccessPolicy(case, budget)
    result = replay(episode, case["demo"], controller, carry=True)
    if episode.placement != place or not controller.checked or not controller.command_counts:
        raise ValueError(f"Invalid replay for {case}")
    counts = [controller.command_counts[rate] for rate in RATES]
    if result["accelerated"][0] != sum(counts[1:]):
        raise ValueError("Approach command count mismatch")
    if sum(n > 0 for n in counts) == 1:
        branch = archived_branch(case, int(np.argmax(counts)))
        if (result["success"], result["seconds"]) != (
            branch["official_success"],
            branch["seconds"],
        ):
            raise ValueError(f"Constant-speed replay differs for {case}")
    row = dict(
        case=case,
        budget=budget,
        success=result["success"],
        seconds=result["seconds"],
        counts=counts,
        plans=controller.plans,
        revoked=controller.revoked,
    )
    save(dest, row)
    return row


def run(workers):
    cases = read(TRACKING / "cohort.json")
    if len(cases) != 685 or len({(c["demo"], c["key"]) for c in cases}) != len(cases):
        raise ValueError("Unexpected evaluation cohort")
    design = dict(
        cohort="../../object_offset_685_fasal/cohort.json",
        horizon=HORIZON,
        budgets=BUDGETS,
        g="frozen full_approach binary ridge logistic, same archived weights per seed/budget",
        f="same frozen joint8 transition model as tracking comparison",
        eligibility="statewise logit difference vs 1x >= 0; head uses constant-speed 8-command peak error",
        planning="all mixed eight-command plans; same time objective, tie order, boundary truncation, and queued-command recheck",
        forecast="hold observed object and drawer pose over each plan when predicting clearance; f predicts relative xyz/velocity",
        labels="official final success; full-approach entry training transferred to intermediate states",
    )
    save(REPORT_DIR / "design.json", design)
    # Compile once before fork, avoiding parallel cache writes and compiler memory spikes.
    ref = np.zeros((20, 3))
    peak_feature(ref, np.zeros((32, 3)), 1800, 20, np.array([1800]), 0, 0, ref[0], ref[0], 100, 100)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(evaluate, c, b) for c, b in itertools.product(cases, BUDGETS)]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    from .drawer_offset_success_report import summarize

    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
