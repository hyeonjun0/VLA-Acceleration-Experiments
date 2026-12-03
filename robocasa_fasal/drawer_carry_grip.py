"""Calibrate transport difficulty on archived training parents with paired grip-force caps."""

import argparse
from itertools import product

import numpy as np

from .drawer_ablation import adapter
from .drawer_carry_experiment import OUT as ARCHIVE, CarryRecorder, stage, training_file
from .drawer_pilot import SPEEDS, replay, save
from .drawer_report import read, write_table
from .phase_safety import CARRY


OUT = ARCHIVE.parent / "carry_grip_force_pilot"
CAPS = (20, 15, 10, 5)
FINGERS = ("gripper0_right_gripper_finger_joint1", "gripper0_right_gripper_finger_joint2")
MIN_NOMINAL = 0.90
MIN_SLOW_ONLY = 5


class ForceLimitedCarry:
    """Apply the environment change around each command chosen by any carry policy."""

    def __init__(self, policy, cap):
        if not 0 < cap <= CAPS[0]:
            raise ValueError("Expected a positive finger force limit up to 20 N")
        self.policy = policy
        self.horizon = policy.horizon
        self.cap = float(cap)
        self.active = False

    def reset(self, env, monitor, demo, close, length):
        self.policy.reset(env, monitor, demo, close, length)
        self.env = env
        model = env.sim.model
        self.ids = [model.actuator_name2id(name) for name in FINGERS]
        self.original = model.actuator_forcerange[self.ids].copy()
        if not (
            np.array_equal(self.original, [[-20.0, 20.0], [-20.0, 20.0]])
            and np.all(model.actuator_forcelimited[self.ids])
            and np.all(model.actuator_gear[self.ids, 0] == 1)
        ):
            raise ValueError("Unexpected force units or native finger-actuator limits")
        self.ticks = self.saturated_ticks = 0
        self.peak_force = 0.0

    def select(self, obs):
        rate = self.policy.select(obs)  # fingerprint the shared state before changing the model
        self.env.sim.model.actuator_forcerange[self.ids] = [-self.cap, self.cap]
        self.active = True
        return rate

    def after_tick(self, monitor, obs, tick, pos):
        if self.active != (obs["phase"] == CARRY):
            raise ValueError("Force-limit intervention crossed a phase boundary")
        if self.active:
            force = float(np.max(np.abs(self.env.sim.data.actuator_force[self.ids])))
            if force > self.cap + 1e-8:
                raise ValueError("Measured actuator force exceeded limit")
            self.ticks += 1
            self.peak_force = max(self.peak_force, force)
            self.saturated_ticks += int(force >= self.cap - 1e-6)

    def restore(self):
        if self.active:
            self.env.sim.model.actuator_forcerange[self.ids] = self.original
            self.active = False

    def observe(self, *args):
        self.restore()  # next command may belong to placement
        self.policy.observe(*args)


def replay_with_grip(adapter, demo, carry_policy, cap, approach=None):
    """Replay a fixed or adaptive policy with the selected carry-only limit, in newtons per finger."""
    grip = ForceLimitedCarry(carry_policy, cap)
    try:
        result = replay(adapter, demo, approach, carry_controller=grip, after_tick=grip.after_tick)
    finally:
        grip.restore()
    return result, grip


def path_for(demo, cap, speed_idx):
    return OUT / "episodes" / f"d{demo}" / f"{cap}N_{speed_idx}.json"


def collect(job):
    demo, cap, idx = job
    speed = SPEEDS[idx]
    path = path_for(*job)
    if path.exists():
        row = read(path)
        if (row["demo"], row["cap"], row["speed"]) != (demo, cap, speed):
            raise ValueError(f"Mismatched saved episode {job}")
        return
    control = read(training_file(demo, idx))
    if control["entry"] is None:
        if control["rows"]:
            raise ValueError("Archived carry commands without an entry state")
        result = control
        ticks = saturated = 0
        peak = 0.0
    else:
        policy = CarryRecorder(speed)
        result, grip = replay_with_grip(adapter(), demo, policy, cap)
        if policy.entry != control["entry"] or any(r[8] != speed for r in policy.rows):
            raise ValueError(f"Divergent prefix or wrong speed at {job}")
        if cap == CAPS[0] and (
            policy.rows != control["rows"]
            or any(result[k] != control[k] for k in ("success", "seconds"))
        ):
            raise ValueError(f"Native environment did not reproduce at {job}")
        ticks, saturated, peak = grip.ticks, grip.saturated_ticks, grip.peak_force
        if not ticks or ticks != sum(r[9] for r in policy.rows):
            raise ValueError(f"Missing actuator records at {job}")
    save(
        path,
        dict(
            demo=demo,
            cap=cap,
            speed=speed,
            entry=control["entry"],
            success=result["success"],
            seconds=result["seconds"],
            carry_ticks=ticks,
            saturated_ticks=saturated,
            peak_force=peak,
        ),
    )


def speed_summary(patterns):
    """Count each carry-reaching parent once, keeping the two directions of change distinct."""
    labels = np.array(patterns)
    counts = labels.sum(axis=0).tolist()
    slow_only = int(np.sum((labels[:, 0] == 1) & (labels[:, -1] == 0)))
    return dict(
        reached=len(labels),
        **{f"success_{s:.2f}": v for s, v in zip(SPEEDS, counts)},
        all_success=int(labels.all(axis=1).sum()),
        all_fail=int((~labels.any(axis=1)).sum()),
        mixed=int((labels.max(axis=1) != labels.min(axis=1)).sum()),
        slow_only=slow_only,
        fast_only=int(np.sum((labels[:, 0] == 0) & (labels[:, -1] == 1))),
        meets_screen=bool(counts[0] / len(labels) >= MIN_NOMINAL and slow_only >= MIN_SLOW_ONLY),
    )


def summarize(demos):
    summary = []
    parents = []
    for cap in CAPS:
        patterns = []
        ticks = saturated = 0
        for demo in demos:
            arms = [read(path_for(demo, cap, i)) for i in range(len(SPEEDS))]
            if any(r["entry"] != arms[0]["entry"] for r in arms):
                raise ValueError(f"Unpaired carry entries for {demo}")
            if arms[0]["entry"] is None and len({(r["success"], r["seconds"]) for r in arms}) != 1:
                raise ValueError(f"Divergent trajectories without carry at {demo}")
            labels = [int(r["success"]) for r in arms]
            reached = arms[0]["entry"] is not None
            parents.append(
                dict(
                    demo=demo,
                    cap_N=cap,
                    carry_reached=reached,
                    **{f"success_{s:.2f}": y for s, y in zip(SPEEDS, labels)},
                )
            )
            if reached:
                patterns.append(labels)
                ticks += sum(r["carry_ticks"] for r in arms)
                saturated += sum(r["saturated_ticks"] for r in arms)
        summary.append(
            dict(cap_N=cap, **speed_summary(patterns), saturated_tick_pct=100 * saturated / ticks)
        )
    write_table(OUT / "parents.csv", parents)
    write_table(OUT / "summary.csv", summary)
    selected = next((r["cap_N"] for r in summary if r["meets_screen"]), None)
    lines = [
        "# 서랍 운반 중 그리퍼 힘 상한 실험",
        "",
        f"기존 10개 학습 시드의 원본 합집합 {len(demos)}개에서 운반에 진입한 {summary[0]['reached']}개를 짝비교했다. "
        "시드 간 중복 원본은 한 번만 센다. 접근과 인출은 기존 학습 때와 같은 1배속이었다. "
        "같은 원본의 모든 조건에서 운반 진입 시각과 물리 상태가 일치했다. 20 N 대조군의 네 배속이 보관된 기존 궤적과 같은 결과를 냈다.",
        "",
        "|손가락당 힘 상한|1.00배 성공|1.05배 성공|1.10배 성공|1.25배 성공|네 배속 중 성패 갈림|1.00배만 성공¹|1.25배만 성공¹|힘 상한 도달²|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        counts = " | ".join(str(r[f"success_{s:.2f}"]) for s in SPEEDS)
        lines.append(
            f"| {r['cap_N']} N | {counts} | {r['mixed']} | {r['slow_only']} | {r['fast_only']} | {r['saturated_tick_pct']:.1f}% |"
        )
    lines += [
        "",
        "¹ 1.00배와 1.25배의 직접 비교. 각 셀은 운반 진입 원본 수다. "
        "² 네 배속의 운반 제어 틱 중, 마지막 물리 서브스텝에서 한쪽 이상 손가락의 힘이 상한에 도달한 비율이다.",
        "",
        "운반 명령을 실행하는 동안에만 두 손가락 구동기의 힘 범위를 제한했고, 각 운반 명령 종료 시 원래 범위를 복구했다. "
        "운반 이후에 나타난 미끄러짐이나 낙하의 결과는 그대로 반영했다. 운반에 미진입한 장면은 보관된 공통 궤적의 결과를 사용했다.",
        "",
        f"사전 기준은 1.00배 성공률 {MIN_NOMINAL:.0%} 이상이고 1.00배 성공·1.25배 실패 원본이 {MIN_SLOW_ONLY}개 이상인 가장 약한 변경이다. "
        + (
            f"기준을 만족한 후보는 {selected} N이다."
            if selected is not None
            else "이번 범위에서 기준을 만족한 조건은 없었다."
        ),
        "",
        "학습 원본으로만 난도를 점검했다. FA-SAL의 일반화 성능이나 실물 로봇의 적정 힘 수치를 평가하려면 별도 검증이 필요하다. "
        "[사전 설계](design.json) · [조건별 집계](summary.csv) · [원본별 결과](parents.csv)",
    ]
    report = OUT / "RESULTS.md"
    report.write_text("\n".join(lines) + "\n")


def run(workers):
    train = read(ARCHIVE / "design.json")["train"]
    demos = sorted({d for group in train.values() for d in group})
    design = dict(
        parents=demos,
        source=str(ARCHIVE.name),
        split="training parents only, no outcome filtering",
        caps_N=list(CAPS),
        speeds=list(SPEEDS),
        phase="CARRY only; native settings before and after",
        nominal_success_min=MIN_NOMINAL,
        min_nominal_success_fastest_failure=MIN_SLOW_ONLY,
        selection="weakest change meeting both criteria on distinct carry-reaching training parents",
        baseline="Reproduce archived native carry traces at all four speeds; share unchanged no-carry outcomes.",
    )
    path = OUT / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Different design already stored")
    save(path, design)
    stage(workers, collect, product(demos, CAPS, range(len(SPEEDS))))
    summarize(demos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
