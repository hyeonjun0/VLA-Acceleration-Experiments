"""Paired marked-placement evaluation with repeated 1.00–1.05x choices."""

import argparse
from collections import Counter
from statistics import mean

import numpy as np

from . import drawer_mark_all_phases_eval as evaluation
from .drawer_mark_all_phases import (
    PHASES,
    SCORE_KEYS,
    carry,
    freeze,
    replay_to_mark,
    stage,
    target_adapter,
)
from .drawer_pilot import save
from .drawer_report import read, write_table
from .phase_safety import APPROACH, CARRY


OUT = evaluation.trial.OUT.with_name("mark_low_rates")
RATES = tuple(range(100, 106))
SCOPES = ("carry", "early_approach_and_carry", "all_phases")


class LowRatePolicy(evaluation.PhasePolicy):
    def __init__(self, case, scope):
        super().__init__(case, "dense", speeds=tuple(rate / 100 for rate in RATES))
        self.scope = scope

    def reset(self, *args):
        super().reset(*args)
        self.rate_ticks = Counter()
        self.eligible_ticks = 0

    def eligible(self, obs):
        if self.scope == "all_phases" or obs["phase"] == CARRY:
            return True
        # A full command at the maximum rate must fit in the first half of
        # the demonstrated approach, measured before the first close command.
        return (
            self.scope == "early_approach_and_carry"
            and obs["phase"] == APPROACH
            and round(obs["pos"] * 100) + RATES[-1] * obs["ticks"][0] <= obs["close"] * 50
        )

    def select(self, obs):
        if self.eligible(obs):
            return super().select(obs)
        self.phase = None
        return 1.0

    def observe(self, obs, speed, xyz, frame, tick):
        duration = tick - obs["tick"]
        rate = round(100 * speed)
        self.rate_ticks[rate] += duration
        if self.eligible(obs):
            self.eligible_ticks += duration
            super().observe(obs, speed, xyz, frame, tick)
        else:
            if rate != 100:
                raise ValueError("Acceleration outside the assigned phases")
            self.counts[obs["phase"]][rate] += 1
            self.ticks[obs["phase"]] += duration

    def score(self, result):
        if (
            sum(self.rate_ticks.values()) != round(result["seconds"] * 20)
            or sum(self.ticks) != sum(self.rate_ticks.values())
            or not self.rate_ticks.keys() <= set(RATES)
        ):
            raise ValueError("Unexpected physical clock or playback rate")
        return dict(
            **result,
            rate_ticks=[self.rate_ticks[r] for r in RATES],
            eligible_ticks=self.eligible_ticks,
            phase_ticks=self.ticks,
            commands_by_phase=[[c[r] for r in RATES] for c in self.counts],
        )


def evaluate(case):
    episode = case["episode"]
    dest = OUT / "episodes" / f"{episode:06d}.json"
    model_hash = evaluation.load_seed(case["seed"])[1]
    if dest.exists():
        saved = read(dest)
        if (saved["case"], saved["model_hash"], list(saved["arms"])) != (
            case,
            model_hash,
            list(SCOPES),
        ):
            raise ValueError(f"Invalid checkpoint {dest}")
        return
    reference = read(carry.previous.record_path("human", case))
    if reference["case"] != case:
        raise ValueError("Different baseline scene")
    nominal = reference["arms"]["fixed_100"]
    carry.enable_fast_scene_loading()
    arms = {}
    for scope in SCOPES:
        policy = LowRatePolicy(case, scope)
        outcome = replay_to_mark(target_adapter(), episode, None, phase_controller=policy)
        if outcome["goal_xy"] != nominal["goal_xy"] or (
            not sum(policy.rate_ticks[r] for r in RATES[1:])
            and any(outcome[k] != nominal[k] for k in SCORE_KEYS)
        ):
            raise ValueError(f"Baseline mismatch in scene {episode}, {scope}")
        arms[scope] = policy.score(outcome)
    save(dest, dict(case=case, model_hash=model_hash, arms=arms))


def summarize(cases):
    paired = []
    for case in cases:
        episode = case["episode"]
        reference = read(carry.previous.record_path("human", case))["arms"]
        saved = read(OUT / "episodes" / f"{episode:06d}.json")
        for name, arm in [
            ("fixed_100", reference["fixed_100"]),
            ("carry_fixed_105", reference["fixed_105"]),
            *saved["arms"].items(),
        ]:
            ticks = round(20 * arm["seconds"])
            if name in SCOPES:
                rate_ticks = arm["rate_ticks"]
            else:
                fast = arm["carry_ticks"] if name == "carry_fixed_105" else 0
                rate_ticks = [ticks - fast, 0, 0, 0, 0, fast]
            paired.append(
                dict(
                    episode=episode,
                    policy=name,
                    success=int(arm["mark_success"]),
                    seconds=arm["seconds"],
                    error_m=arm["distance_m"],
                    baseline_success=int(reference["fixed_100"]["mark_success"]),
                    baseline_seconds=reference["fixed_100"]["seconds"],
                    fast_ticks=sum(rate_ticks[1:]),
                    total_ticks=ticks,
                    **{f"ticks_{r}": n for r, n in zip(RATES, rate_ticks, strict=True)},
                )
            )
    write_table(OUT / "paired.csv", paired)
    summary = []
    for name in dict.fromkeys(row["policy"] for row in paired):
        rows = [row for row in paired if row["policy"] == name]
        ok = [r for r in rows if r["success"]]
        common = [r for r in ok if r["baseline_success"]]
        summary.append(
            dict(
                policy=name,
                n=len(rows),
                successes=len(ok),
                common_success=len(common),
                gains=sum(1 for r in ok if not r["baseline_success"]),
                losses=sum(1 for r in rows if r["baseline_success"] and not r["success"]),
                success_mean_seconds=mean(r["seconds"] for r in ok) if ok else None,
                common_mean_saved_seconds=mean(r["baseline_seconds"] - r["seconds"] for r in common)
                if common
                else None,
                mean_fast_ticks=mean(r["fast_ticks"] for r in rows),
                accelerated_percent=100
                * sum(r["fast_ticks"] for r in rows)
                / sum(r["total_ticks"] for r in rows),
                **{f"ticks_{r}": sum(row[f"ticks_{r}"] for row in rows) for r in RATES},
            )
        )
    write_table(OUT / "summary.csv", summary)


def run(workers):
    import robocasa

    cases = evaluation.evaluation_cases()["target"]
    freeze(
        OUT / "design.json",
        dict(
            rates=list(RATES),
            scopes=list(SCOPES),
            phases=list(PHASES),
            early_approach="Full speed command must fit before half the reference frame of first closing.",
            command_limit=None,
            command_ms=60,
            control_ms=50,
            horizon=8,
            radius_m=0.05,
            models="Frozen mark_all_phases single-command heads; same seed per episode.",
            cases=cases,
        ),
    )
    carry.exact_plan(
        0, 0, 0.0, 0.0, 100, 1, True, 60, np.asarray(RATES), np.zeros(12), np.zeros(12), 8
    )
    stage(workers, evaluate, cases)
    summarize(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
