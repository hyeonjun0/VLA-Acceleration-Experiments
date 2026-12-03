"""Evaluate command-level speed selection throughout the marked drawer task."""

import argparse
import os
import traceback

import numpy as np

from . import drawer_mark_single_command as carry
from .drawer_ablation import adapter
from .drawer_carry_experiment import entry_fingerprint, stage
from .drawer_carry_placement import path_for, replay_to_mark
from .drawer_carry_policy import features
from .drawer_carry_target import target_adapter
from .drawer_event_report import logistic_fit
from .drawer_mark_geometry import freeze
from .drawer_pilot import save
from .drawer_report import read
from .phase_safety import APPROACH, EXTRACT, CARRY, PLACE

OUT = carry.OUT.parent / "mark_all_phases"
PHASES = ("approach", "grasp_extract", "carry", "place")
NEW_PHASES = (APPROACH, EXTRACT, PLACE)
RATES = carry.RATES
QUANTILES = (0.15, 0.50, 0.85)
SCORE_KEYS = ("official_success", "mark_success", "seconds", "goal_xy", "final_xy", "distance_m")


def state_distance(monitor):
    # 40 cm maps to the 0.08 feature cap used by the carry planner.
    return monitor.contact.gripper_distance / 5.0


class Recorder:
    horizon = 8

    def reset(self, env, monitor, demo, close, length):
        self.env, self.monitor = env, monitor
        self.trace = []
        self.velocity = 0.0
        self.phase = None

    def sample(self, obs):
        phase = obs["phase"]
        if phase != self.phase:
            self.velocity = 0.0
        self.phase = phase
        self.start = state_distance(self.monitor)
        return [
            phase,
            obs["pos"],
            obs["tick"],
            obs["end"],
            obs["length"],
            self.start,
            self.velocity,
            bool(self.monitor.contact.grasped),
        ]

    def select(self, obs):
        self.current = self.sample(obs)
        return 1.0

    def observe(self, obs, speed, xyz, frame, tick):
        after = state_distance(self.monitor)
        duration = tick - obs["tick"]
        self.velocity = (after - self.start) / (0.05 * duration)
        self.trace.append([*self.current, round(100 * speed), duration, after, frame])


def branch_path(demo, phase, rate):
    return OUT / "training" / f"d{demo}" / f"p{phase}_a{rate}.json"


def nominal_path(demo):
    return OUT / "training" / f"d{demo}" / "nominal.json"


class BranchRecorder(Recorder):
    def __init__(self, demo, nominal, *, output_for=None):
        self.demo = demo
        self.nominal = nominal
        self.sites = set(nominal["sites"].values())
        self.branch = None
        self.output_for = output_for

    def select(self, obs):
        super().select(obs)
        idx = len(self.trace)
        if self.branch is not None or idx not in self.sites:
            return 1.0
        phase = obs["phase"]
        if self.nominal["rows"][idx][:8] != self.current:
            raise ValueError(f"Wrong nominal state in {self.demo}/{idx}")
        self.fork = entry_fingerprint(self.env, self.monitor, obs)
        for rate in RATES[1:]:
            dest = (
                branch_path(self.demo, phase, rate)
                if self.output_for is None
                else self.output_for(self.demo, idx, rate)
            )
            if dest.exists():
                continue
            pid = os.fork()
            if pid == 0:
                self.branch = (idx, phase, rate)
                return rate / 100.0
            _, status = os.waitpid(pid, 0)
            if status:
                raise RuntimeError(
                    f"Failed replay {self.demo}/{phase}/{rate}: {os.waitstatus_to_exitcode(status)}"
                )
        return 1.0


def choose_sites(rows, demo):
    result = {}
    for phase in NEW_PHASES:
        eligible = [i for i, r in enumerate(rows) if r[0] == phase and r[3] - r[1] >= 1.25 * r[9]]
        if eligible:
            quantile = QUANTILES[(demo + phase) % len(QUANTILES)]
            result[str(phase)] = eligible[round(quantile * (len(eligible) - 1))]
    return result


def collect(demo, only_phases=NEW_PHASES):
    carry.enable_fast_scene_loading()
    path = nominal_path(demo)
    if not path.exists():
        recorder = Recorder()
        score = replay_to_mark(adapter(), demo, None, phase_controller=recorder)
        base = read(path_for(demo, 0))
        if any(score[k] != base[k] for k in SCORE_KEYS):
            raise ValueError(f"All-phase 1x differs from archived physics for {demo}")
        save(
            path,
            dict(
                demo=demo,
                sites=choose_sites(recorder.trace, demo),
                rows=recorder.trace,
                score=score,
            ),
        )
    nominal = read(path)
    sites = {name: idx for name, idx in nominal["sites"].items() if int(name) in only_phases}
    if all(branch_path(demo, int(p), r).exists() for p in sites for r in RATES):
        return
    policy = BranchRecorder(demo, nominal)
    policy.sites = set(sites.values())
    try:
        score = replay_to_mark(adapter(), demo, None, phase_controller=policy)
        if policy.branch is not None:
            idx, phase, rate = policy.branch
            if any(r[8] != (rate if i == idx else 100) for i, r in enumerate(policy.trace)):
                raise ValueError("Wrong intervention clock")
            save(
                branch_path(demo, phase, rate),
                dict(
                    demo=demo,
                    phase=phase,
                    index=idx,
                    rate=rate,
                    fork=policy.fork,
                    row=policy.trace[idx],
                    score=score,
                ),
            )
            os._exit(0)
        if score != nominal["score"] or policy.trace != nominal["rows"]:
            raise ValueError(f"Nominal replay differs after process copies for {demo}")
        for name, idx in sites.items():
            phase = int(name)
            first = read(branch_path(demo, phase, RATES[1]))
            save(
                branch_path(demo, phase, 100),
                dict(
                    demo=demo,
                    phase=phase,
                    index=idx,
                    rate=100,
                    fork=first["fork"],
                    row=nominal["rows"][idx],
                    score=score,
                ),
            )
    except BaseException:
        if policy.branch is not None:
            traceback.print_exc()
            os._exit(1)
        raise


def input_row(row):
    phase, pos, tick, end, length, distance, velocity, grasped, rate = row[:9]
    return features(round(pos * 100), end * 100, length, distance, velocity, grasped, rate)


def fit(training):
    for seed, demos in training.items():
        models = {}
        for phase in NEW_PHASES:
            xs, ys, weights = [], [], []
            transition_x, transition_y, transition_w = [], [], []
            for demo in demos:
                nominal = read(nominal_path(demo))
                if str(phase) not in nominal["sites"]:
                    continue
                idx = nominal["sites"][str(phase)]
                rows = [r for r in nominal["rows"] if r[0] == phase]
                for row in rows:
                    transition_x.append(input_row(row))
                    transition_y.append((row[10] - row[5]) / row[9])
                    transition_w.append(0.5 / len(rows))
                branches = [read(branch_path(demo, phase, rate)) for rate in RATES]
                for rate, b in zip(RATES, branches, strict=True):
                    row = b["row"]
                    if (
                        b["demo"],
                        b["phase"],
                        b["index"],
                        b["rate"],
                        b["fork"],
                        row[:8],
                        row[8],
                    ) != (
                        demo,
                        phase,
                        idx,
                        rate,
                        branches[0]["fork"],
                        nominal["rows"][idx][:8],
                        rate,
                    ):
                        raise ValueError("Mismatched phase training intervention")
                    xs.append(input_row(row))
                    ys.append(int(b["score"]["mark_success"]))
                    weights.append(1 / len(RATES))
                    transition_x.append(xs[-1])
                    transition_y.append((row[10] - row[5]) / row[9])
                    transition_w.append(0.5 / len(RATES))
            if not xs:
                raise ValueError(f"No training examples for {seed}/{phase}")
            x, w = np.asarray(transition_x), np.asarray(transition_w)
            ridge = np.eye(x.shape[1])
            ridge[0, 0] = 0
            f = np.linalg.solve(
                x.T @ (w[:, None] * x) + ridge, x.T @ (w * np.asarray(transition_y))
            )
            g = logistic_fit(np.asarray(xs), np.asarray(ys), np.asarray(weights))
            models[str(phase)] = dict(f=f.tolist(), g=g.tolist(), sites=len(xs) // len(RATES))
        freeze(
            OUT / "models" / f"s{seed}.json",
            dict(demos=demos, models=models, carry_hash=carry.single_model(int(seed))[1]),
        )


def design():
    source = read(carry.OUT / "design.json")
    cohorts = read(carry.OUT / "cohort.json")
    freeze(
        OUT / "design.json",
        dict(
            training=source["training"],
            cohorts=cohorts,
            phases=list(PHASES),
            rates=list(RATES),
            sparse=source["sparse"],
            control_ms=50,
            command_ms=60,
            horizon=8,
            radius_m=0.05,
            sites_per_new_phase=1,
            quantiles=list(QUANTILES),
            site_rule="quantile selected by (demo + phase) modulo 3; full command before discrete edge",
            observable="new phases use gripper-to-object distance divided by five, its rate of change, grasp contact and reference clock",
            learning="single-command terminal marked success followed by 1x; independent phase heads and transitions; previous carry model",
            evaluation="Same 501 target and 60 separate pretrain holdout. Paired comparisons with archived 1x and single-command carry-only, using four and eleven candidates.",
            grasp="First closing command before confirmed grasp belongs to grasp/extraction; contacts, jaws and native discrete edges remain simulated.",
        ),
    )
    return source["training"], cohorts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument(
        "--allow-repeat",
        action="store_true",
        help="Reproduce the earlier repeated-acceleration evaluation",
    )
    args = parser.parse_args()
    training, cohorts = design()
    stage(args.workers, collect, sorted(set(sum(training.values(), []))))
    fit(training)
    print("All phase models fitted", flush=True)
    if not args.train_only:
        from .drawer_mark_all_phases_eval import run

        run(cohorts, args.workers, once_per_phase=not args.allow_repeat)
