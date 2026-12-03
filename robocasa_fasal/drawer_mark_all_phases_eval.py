"""Paired evaluation and phase-level speed counts for marked placement."""

import hashlib
import importlib
import os
import traceback
from collections import Counter
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import numpy as np

from . import drawer_mark_all_phases as trial
from . import drawer_mark_single_command as carry
from .drawer_pilot import save
from .drawer_report import read, write_table
from .phase_safety import CARRY

NAMES = ("four", "dense")


class DistancePolicy(carry.DenseCarryPolicy):
    def sample(self, obs):
        distance = trial.state_distance(self.monitor)
        self.current = (
            distance,
            self.slip_rate,
            bool(self.monitor.contact.grasped),
            obs["pos"],
            obs["tick"],
            obs["end"],
            obs["length"],
            self.previous,
        )

    def observe(self, obs, speed, xyz, frame, tick):
        duration = tick - obs["tick"]
        distance = trial.state_distance(self.monitor)
        self.slip_rate = (distance - self.current[0]) / (0.05 * duration)
        self.previous = speed


@lru_cache(maxsize=10)
def load_seed(seed):
    path = trial.OUT / "models" / f"s{seed}.json"
    model = read(path)
    if model["carry_hash"] != carry.single_model(seed)[1]:
        raise ValueError("Carry model changed after fitting the phase models")
    return model, hashlib.sha256(path.read_bytes()).hexdigest()


class PhasePolicy:
    horizon = 8

    def __init__(self, case, name, *, once_per_phase=False, speeds=None):
        self.once_per_phase = once_per_phase
        seed = case["seed"]
        carry_policy, _ = carry.policy_for(case, "single_" + name, speeds=speeds)
        self.report_rates = trial.RATES if speeds is None else carry_policy.rates
        self.policies = {CARRY: carry_policy}
        models = load_seed(seed)[0]["models"]
        for phase in trial.NEW_PHASES:
            policy = DistancePolicy(seed, ("evaluation", case["episode"]), rates=carry_policy.rates)
            policy.f, policy.g = (np.asarray(models[str(phase)][key]) for key in ("f", "g"))
            self.policies[phase] = policy

    def reset(self, *args):
        self.reset_args = args
        self.phase = None
        self.fast_steps = {}
        self.counts = [Counter() for p in trial.PHASES]
        self.ticks = [0 for p in trial.PHASES]
        self.trace = hashlib.sha256()

    def select(self, obs):
        phase = obs["phase"]
        p = self.policies[phase]
        if phase != self.phase:
            p.reset(*self.reset_args)
            self.phase = phase
        if self.once_per_phase and phase in self.fast_steps:
            return 1.0
        return p.select(obs)

    def observe(self, obs, speed, xyz, frame, tick):
        p = obs["phase"]
        if not self.once_per_phase or p not in self.fast_steps:
            self.policies[p].observe(obs, speed, xyz, frame, tick)
        if self.once_per_phase and speed > 1:
            if p in self.fast_steps:
                raise ValueError("More than one accelerated command in a phase")
            self.fast_steps[p] = [obs["tick"] + 1, tick, speed]
        rate = round(speed * 100)
        self.counts[p][rate] += 1
        self.ticks[p] += tick - obs["tick"]
        self.trace.update(
            np.array((obs["tick"], p, rate, tick, round(frame * 100)), dtype="<i8").tobytes()
        )

    def result(self, score):
        if sum(self.ticks) != round(score["seconds"] * 20):
            raise ValueError("Commands did not cover every control tick")
        events = (
            {"fast_steps": {trial.PHASES[p]: e for p, e in self.fast_steps.items()}}
            if self.once_per_phase
            else {}
        )
        return dict(
            **score,
            **events,
            phase_ticks=self.ticks,
            counts=[[c[r] for r in self.report_rates] for c in self.counts],
            trace=self.trace.hexdigest(),
        )


class PairedPolicies:
    """Use a single physics trajectory up to the first different applied command."""

    horizon = 8

    def __init__(self, cases):
        self.policies = cases
        self.child = False
        self.common_ticks = 0

    def reset(self, *args):
        for policy in self.policies.values():
            policy.reset(*args)

    def select(self, obs):
        actions = {name: p.select(obs) for name, p in self.policies.items()}
        if len(set(actions.values())) > 1:
            pid = os.fork()
            if pid == 0:
                self.child = True
                name = "four"
            else:
                _, status = os.waitpid(pid, 0)
                if status:
                    raise RuntimeError(
                        f"Four-rate simulation exited with status {os.waitstatus_to_exitcode(status)}"
                    )
                name = "dense"
            self.policies = {name: self.policies[name]}
            return actions[name]
        return next(iter(actions.values()))

    def observe(self, obs, speed, xyz, frame, tick):
        if len(self.policies) == 2:
            self.common_ticks += tick - obs["tick"]
        for policy in self.policies.values():
            policy.observe(obs, speed, xyz, frame, tick)


def output_dir(once_per_phase):
    return trial.OUT.with_name("mark_once_per_phase") if once_per_phase else trial.OUT


def dest_for(split, case, once_per_phase=False):
    return output_dir(once_per_phase) / "episodes" / split / f"{case['episode']:06d}.json"


def paired_execution(base, case, *, once_per_phase=False):
    policy = PairedPolicies(
        {name: PhasePolicy(case, name, once_per_phase=once_per_phase) for name in NAMES}
    )
    with TemporaryDirectory(prefix="mark_phases_") as temp:
        temp_score = Path(temp) / "four.json"
        try:
            score = trial.replay_to_mark(base, case["episode"], None, phase_controller=policy)
            arms = {name: p.result(score) for name, p in policy.policies.items()}
            if policy.child:
                save(temp_score, arms["four"])
                os._exit(0)
            if "four" not in arms:
                arms["four"] = read(temp_score)
        except BaseException:
            if policy.child:
                traceback.print_exc()
                os._exit(1)
            raise
    return arms, policy.common_ticks


def evaluate(job, *, once_per_phase=False):
    split, case = job
    dest = dest_for(split, case, once_per_phase)
    seed = case["seed"]
    model_hash = load_seed(seed)[1]
    if dest.exists():
        row = read(dest)
        if (row["case"], row["model_hash"], set(row["arms"])) != (case, model_hash, set(NAMES)):
            raise ValueError(f"Invalid checkpoint {dest}")
        return
    carry.enable_fast_scene_loading()
    base = trial.target_adapter() if split == "target" else trial.adapter()
    if split == "mark_holdout" and case["episode"] in load_seed(seed)[0]["demos"]:
        raise ValueError("Evaluation overlaps fitting")
    started = perf_counter()
    arms, shared_ticks = paired_execution(base, case, once_per_phase=once_per_phase)
    paired_elapsed = perf_counter() - started
    if split == "target":
        nominal = read(carry.previous.record_path("human", case))["arms"]["fixed_100"]
    else:
        nominal = read(carry.geometry.case_file(split, case))["arms"]["fixed_100"]
    for name, a in arms.items():
        if a["goal_xy"] != nominal["goal_xy"]:
            raise ValueError("Placement goal differs from nominal")
        if not any(sum(c[1:]) for c in a["counts"]) and any(
            a[k] != nominal[k] for k in trial.SCORE_KEYS
        ):
            raise ValueError("Zero-acceleration policy differs from fixed 1x")
        if name == "four" and any(
            c[i]
            for c in a["counts"]
            for i, r in enumerate(trial.RATES)
            if r not in (100, 105, 110, 125)
        ):
            raise ValueError("Sparse policy used a dense-only rate")
    if arms["four"]["trace"] == arms["dense"]["trace"] and arms["four"] != arms["dense"]:
        raise ValueError("Equal actions produced unequal outcomes")
    # Check prefix sharing against independent simulator resets at the first
    # scene of each published cohort, including every decision and final pose.
    checked = case["episode"] == min(c["episode"] for c in evaluation_cases()[split])
    independent_elapsed = None
    if checked:
        started = perf_counter()
        for name in NAMES:
            control = PhasePolicy(case, name, once_per_phase=once_per_phase)
            independent = trial.replay_to_mark(
                base, case["episode"], None, phase_controller=control
            )
            if control.result(independent) != arms[name]:
                raise ValueError(f"Independent replay differs for {split}/{case}/{name}")
        independent_elapsed = perf_counter() - started
    save(
        dest,
        dict(
            case=case,
            model_hash=model_hash,
            arms=arms,
            shared_ticks=shared_ticks,
            independent_replay_checked=checked,
            paired_wall_seconds=paired_elapsed,
            independent_wall_seconds=independent_elapsed,
        ),
    )


@lru_cache(maxsize=1)
def evaluation_cases():
    return read(trial.OUT / "design.json")["cohorts"]


def summarize(cohorts, *, once_per_phase=False):
    output = output_dir(once_per_phase)
    summary, activity, paired = [], [], []
    labels = dict(
        fixed_100="고정 1배",
        carry_four="운반 전용 · 4후보",
        carry_dense="운반 전용 · 11후보",
        all_four="전 구간 · 4후보",
        all_dense="전 구간 · 11후보",
    )
    report = [
        "# 10cm 표적에서 전 구간 배속 선택",
        "",
        "첫 그리퍼 닫힘부터 서랍 밖으로 물체를 꺼낼 때까지를 파지·인출로 묶었다. "
        "각 구간에 들어갈 때 계획을 새로 시작한다. 로봇 제어 주기는 50ms, "
        "배속 명령은 평균 60ms, 계획 길이는 최대 8개 명령이다.",
        "",
    ]
    if once_per_phase:
        report += [
            "전 구간 정책은 각 구간에서 처음 선택한 가속 명령 하나만 허용한다. 운반 전용 비교값은 기존 반복 허용 정책이다.",
            "",
        ]
    for split, cases in cohorts.items():
        rows = {
            name: [] for name in ("fixed_100", "carry_four", "carry_dense", "all_four", "all_dense")
        }
        shared_ticks = 0
        for case in cases:
            episode = read(dest_for(split, case, once_per_phase))
            archive = read(carry.case_file(split, case))
            if (
                episode["case"] != case
                or archive["case"] != case
                or archive["model_sha256"]["single"] != load_seed(case["seed"])[0]["carry_hash"]
            ):
                raise ValueError("Unmatched archived comparison")
            shared_ticks += episode["shared_ticks"]
            for name in NAMES:
                rows["all_" + name].append(episode["arms"][name])
                rows["carry_" + name].append(archive["arms"]["single_" + name])
            rows["fixed_100"].append(archive["arms"]["fixed_100"])
        report += [
            ("## 공식 평가" if split == "target" else "## 별도 평가"),
            "",
            "| 정책 | 성공 | 시도당 시간(초) | 성공 시도 평균(초) | 실패 포함 성공당 시간(초) | 1배 대비 회복 / 손실 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, values in rows.items():
            ok = sum(v["mark_success"] for v in values)
            seconds = sum(v["seconds"] for v in values)
            gain = sum(
                a["mark_success"] and not b["mark_success"]
                for a, b in zip(values, rows["fixed_100"], strict=True)
            )
            loss = sum(
                b["mark_success"] and not a["mark_success"]
                for a, b in zip(values, rows["fixed_100"], strict=True)
            )
            per_success = seconds / ok if ok else float("inf")
            successful_mean = (
                sum(v["seconds"] for v in values if v["mark_success"]) / ok if ok else None
            )
            successful_label = f"{successful_mean:.3f}" if ok else "해당 없음"
            summary.append(
                dict(
                    split=split,
                    mean_successful_attempt=successful_mean,
                    policy=name,
                    total=len(values),
                    success=ok,
                    attempt_s=seconds / len(values),
                    seconds_per_success=per_success,
                    gains=gain,
                    losses=loss,
                )
            )
            report.append(
                f"| {labels[name]} | {ok}/{len(values)} | {seconds / len(values):.3f} | {successful_label} | {per_success:.3f} | {gain} / {loss} |"
            )
            if name.startswith("all_"):
                for phase, label in enumerate(trial.PHASES):
                    counts = np.sum([v["counts"][phase] for v in values], axis=0)
                    activity.append(
                        dict(
                            split=split,
                            policy=name,
                            phase=label,
                            reached=sum(sum(v["counts"][phase]) > 0 for v in values),
                            accelerated=sum(sum(v["counts"][phase][1:]) > 0 for v in values),
                            **{
                                f"commands_{r}": int(n)
                                for r, n in zip(trial.RATES, counts, strict=True)
                            },
                        )
                    )
        report += [
            "",
            "| 같은 후보 수에서 운반 전용 → 전 구간 | 회복 | 손실 | 양쪽 성공 장면 | 양쪽 성공 장면의 평균 시간 차이 |",
            "|---|---:|---:|---:|---:|",
        ]
        for name in NAMES:
            changes = list(zip(rows["carry_" + name], rows["all_" + name], strict=True))
            gains = sum(b["mark_success"] and not a["mark_success"] for a, b in changes)
            losses = sum(a["mark_success"] and not b["mark_success"] for a, b in changes)
            common = [
                b["seconds"] - a["seconds"]
                for a, b in changes
                if a["mark_success"] and b["mark_success"]
            ]
            dt = sum(common) / len(common) if common else None
            paired.append(
                dict(
                    split=split,
                    candidates=name,
                    gains=gains,
                    losses=losses,
                    common_success=len(common),
                    common_mean_delta_seconds=dt,
                )
            )
            time_label = f"{dt:+.3f}초" if dt is not None else "해당 없음"
            report.append(
                f"| {4 if name == 'four' else 11}후보 | {gains} | {losses} | {len(common)} | {time_label} |"
            )
        report += [
            "",
            f"4·11후보를 짝지어 실행해 동일한 물리 제어 {shared_ticks:,}틱의 중복 재생을 줄였다. "
            "시간 차이는 전 구간 시간에서 운반 전용 시간을 뺀 값이다.",
            "",
        ]
    report += [
        "학습 원본은 시드당 8+4개이며 앞선 실험과 같은 평가 원본을 재사용했다. "
        "운반은 이전 단일 명령 모델을 사용했다. 추가 구간은 도달한 학습 원본마다 사전에 정한 위치 하나에서 "
        "다음 명령만 바꾼 결과로 학습했다. 성공당 시간에는 실패한 시도도 포함한다.",
        "",
        "[구간별 선택 횟수](phase_counts.csv) · [평가 집계](summary.csv) · [실험 설정](design.json)",
    ]
    write_table(output / "summary.csv", summary)
    write_table(output / "phase_counts.csv", activity)
    write_table(output / "paired_scope.csv", paired)
    (output / "RESULTS.md").write_text("\n".join(report) + "\n")


def evaluate_once(job):
    evaluate(job, once_per_phase=True)


def run(cohorts, workers, *, once_per_phase=True):
    if once_per_phase:
        trial.freeze(
            output_dir(True) / "design.json",
            dict(
                **read(trial.OUT / "design.json"),
                max_accelerated_commands_per_phase=1,
                step_numbering="1-based native 50 ms ticks, inclusive",
            ),
        )
    # Linux fork workers inherit robot registrations and compiled functions.
    # A worker still creates a fresh simulator for its first scene.
    importlib.import_module("robocasa")
    importlib.import_module("robosuite")
    carry.exact_plan(
        0, 0, 0.0, 0.0, 100, 1, True, 60, np.asarray(trial.RATES), np.zeros(12), np.zeros(12), 8
    )
    jobs = [(split, c) for split in ("mark_holdout", "target") for c in cohorts[split]]
    trial.stage(workers, evaluate_once if once_per_phase else evaluate, jobs)
    summarize(cohorts, once_per_phase=once_per_phase)
