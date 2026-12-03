"""Drawer-to-counter variant with a marked destination for the first completed placement."""

import argparse
from functools import lru_cache
from itertools import product

import numpy as np

from .drawer_ablation import adapter
from .drawer_carry_experiment import OUT as ARCHIVE, CarryRecorder, stage, training_file
from .drawer_carry_grip import MIN_NOMINAL, MIN_SLOW_ONLY, speed_summary
from .drawer_pilot import SPEEDS, TASK, replay, save
from .drawer_report import read, write_table


OUT = ARCHIVE.parent / "carry_placement_target_pilot"
RADIUS_M = 0.05


@lru_cache(maxsize=2)
def _object_positions(folder, demo, adr):
    with np.load(folder / "extras" / f"episode_{demo:06d}" / "states.npz") as data:
        # MjSimState stores time first, then qpos. This free joint belongs to the world.
        xyz = data["states"][:, 1 + adr : 4 + adr].copy()
    xyz.flags.writeable = False
    return xyz


def object_reference(folder, demo, env):
    sim = env.sim
    body = env.obj_body_id["obj"]
    joint = int(sim.model.body_jntadr[body])
    if (
        sim.model.body_parentid[body] != 0
        or sim.model.body_jntnum[body] != 1
        or int(sim.model.jnt_type[joint]) != 0
    ):
        raise ValueError("Expected a world-frame free joint on the carried object")
    ref = _object_positions(folder, demo, int(sim.model.jnt_qposadr[joint]))
    if not np.allclose(ref[0], sim.data.body_xpos[body], atol=1e-8, rtol=0):
        raise ValueError("Recorded and live object coordinate systems differ")
    return ref


class MarkedEpisode:
    def __init__(self, base, initial_transform=None):
        self.base = base
        self.initial_transform = initial_transform

    def reset(self, demo):
        path = self.base.reset(demo)
        self.env = self.base.env
        self.goal_xy = object_reference(self.base.folder, demo, self.env)[-1, :2].copy()
        if self.initial_transform is not None:
            self.initial_transform(self.env)
        return path


def replay_to_mark(
    base,
    demo,
    carry_policy,
    approach=None,
    *,
    initial_transform=None,
    phase_controller=None,
    after_tick=None,
):
    """Expose the destination from reset, then score the actual first completed placement."""
    marked = MarkedEpisode(base, initial_transform)
    result = replay(
        marked,
        demo,
        approach,
        carry_controller=carry_policy,
        phase_controller=phase_controller,
        after_tick=after_tick,
        task=getattr(base, "task", TASK),
    )
    body = marked.env.obj_body_id["obj"]
    final_xy = marked.env.sim.data.body_xpos[body, :2].copy()
    distance = float(np.linalg.norm(final_xy - marked.goal_xy))
    return dict(
        official_success=result["success"],
        mark_success=bool(result["success"] and distance <= RADIUS_M),
        seconds=result["seconds"],
        goal_xy=marked.goal_xy.tolist(),
        final_xy=final_xy.tolist(),
        distance_m=distance,
    )


def path_for(demo, index):
    return OUT / "episodes" / f"d{demo}" / f"speed{index}.json"


def collect(job):
    demo, idx = job
    path = path_for(demo, idx)
    if path.exists():
        row = read(path)
        if (row["demo"], row["speed"]) != (demo, SPEEDS[idx]):
            raise ValueError(f"Mismatched saved episode {job}")
        return
    policy = CarryRecorder(SPEEDS[idx])
    result = replay_to_mark(adapter(), demo, policy)
    control = read(training_file(demo, idx))
    if (policy.entry, policy.rows, result["official_success"], result["seconds"]) != (
        control["entry"],
        control["rows"],
        control["success"],
        control["seconds"],
    ):
        raise ValueError(f"Failed to reproduce native physics at {job}")
    save(path, dict(demo=demo, speed=SPEEDS[idx], entry=policy.entry, **result))


def summarize(demos):
    groups = {"all": [], "carry_reached": []}
    paired = []
    for demo in demos:
        arms = [read(path_for(demo, i)) for i in range(len(SPEEDS))]
        if any((r["entry"], r["goal_xy"]) != (arms[0]["entry"], arms[0]["goal_xy"]) for r in arms):
            raise ValueError("Mismatched goals or carry entries")
        reached = arms[0]["entry"] is not None
        if not reached and any(
            (r["final_xy"], r["official_success"])
            != (arms[0]["final_xy"], arms[0]["official_success"])
            for r in arms
        ):
            raise ValueError("Unmatched no-carry results")
        groups["all"].append(arms)
        if reached:
            groups["carry_reached"].append(arms)
        paired.extend(
            dict(
                demo=demo,
                reached=reached,
                speed=r["speed"],
                official=int(r["official_success"]),
                marked=int(r["mark_success"]),
                error_cm=100 * r["distance_m"],
            )
            for r in arms
        )
    write_table(OUT / "paired.csv", paired)
    summary = []
    for subset, group in groups.items():
        for goal in ("official_success", "mark_success"):
            stats = speed_summary([[int(r[goal]) for r in arms] for arms in group])
            summary.append(dict(subset=subset, goal=goal, n=stats.pop("reached"), **stats))
    write_table(OUT / "summary.csv", summary)
    lines = [
        "# 지름 10 cm 놓기 표적을 둔 서랍 운반 환경",
        "",
        f"기존 학습 원본 {len(demos)}개를 네 배속에서 모두 재생했다. 각 원본의 표적 중심은 원래 사람 시연의 마지막 물체 중심 좌표에서 정하고, "
        "속도 비교 전에 반지름 5 cm를 고정했다. 물체가 조리대에 닿고 그리퍼가 25 cm보다 멀어져 첫 배치가 완료될 때 "
        "물체 중심의 수평 거리가 표적 반지름 이내이면 성공이다. 표적은 평면 좌표로 정의했다. "
        "같은 실행에서 기존 공식 성공도 기록했고 기존 네 속도 궤적의 운반 기록·진입 상태·성공 여부·소요 시간이 재현되었다.",
        "",
        "|모집단|판정|1.00배 성공|1.05배 성공|1.10배 성공|1.25배 성공|네 배속 중 성패 갈림|1.00배 성공·1.25배 실패|반대 방향|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        counts = " | ".join(str(r[f"success_{s:.2f}"]) for s in SPEEDS)
        label = "기존 공식" if r["goal"] == "official_success" else "10 cm 표적"
        subset = "전체" if r["subset"] == "all" else "운반 진입"
        lines.append(
            f"| {subset} {r['n']}개 | {label} | {counts} | {r['mixed']} | {r['slow_only']} | {r['fast_only']} |"
        )
    passes = summary[-1]["meets_screen"]
    placed = [arms for arms in groups["carry_reached"] if all(r["official_success"] for r in arms)]
    if placed:
        offsets = [100 * np.median([arms[i]["distance_m"] for arms in placed]) for i in (0, 3)]
        lines += [
            "",
            f"네 배속에서 모두 공식 배치에 성공한 {len(placed)}개 원본에서 표적 중심까지의 오차 중앙값은 "
            f"1.00배 {offsets[0]:.2f} cm, 1.25배 {offsets[1]:.2f} cm였다. 표적 조건에서 네 배속이 모두 성공한 "
            f"운반 원본은 {summary[-1]['all_success']}개였다.",
        ]
    lines += [
        "",
        f"운반 진입 원본에서 1배속 성공률 {MIN_NOMINAL:.0%} 이상이고, 1배속은 성공하지만 1.25배속은 실패하는 원본이 "
        f"{MIN_SLOW_ONLY}개 이상인지를 같은 기준으로 확인했다. "
        + ("두 기준을 충족했다." if passes else "두 기준을 함께 충족하지 못했다."),
        "",
        "이 수치는 원래 서랍 과제에 정밀 배치 조건을 더한 학습용 파일럿 결과다. 목표 좌표를 기준 시연에서 미리 얻을 수 있는 환경을 가정한다. "
        "FA-SAL 재학습이나 새로운 원본에서의 일반화 평가는 이 실험에 포함되지 않는다. "
        "[설계](design.json) · [조건별 집계](summary.csv) · [원본별 오차와 성공](paired.csv)",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


def run(workers):
    demos = sorted({d for group in read(ARCHIVE / "design.json")["train"].values() for d in group})
    design = dict(
        parents=demos,
        speeds=list(SPEEDS),
        radius_m=RADIUS_M,
        grip_cap_N=20,
        detour_cm=0,
        target="Original human demonstration final object XY, fixed before rollout.",
        success="Official first completed placement and center horizontal distance <= fixed radius.",
        split="Training originals only, keep all original parents and all outcomes.",
        nominal_success_min=MIN_NOMINAL,
        min_nominal_success_fastest_failure=MIN_SLOW_ONLY,
    )
    path = OUT / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Different stored design")
    save(path, design)
    stage(workers, collect, product(demos, range(len(SPEEDS))))
    summarize(demos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
