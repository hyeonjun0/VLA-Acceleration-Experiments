"""Diagnostic comparisons on the same 501 original scenes."""

from collections import Counter
from math import dist
from statistics import mean, median

from . import drawer_mark_all_phases_eval as ev
from . import drawer_mark_phase_attribution as study
from .drawer_report import read, write_table
from .drawer_carry_intervention_report import paired_summary

LABELS = dict(
    fixed="고정 1배",
    approach_first="접근 · 첫 가속 한 번",
    approach_repeat="접근 · 반복 선택",
    grasp_first="파지·인출 · 첫 가속 한 번",
    grasp_repeat="파지·인출 · 반복 선택",
    all_dense="전 구간 · 반복 선택",
)


def summarize():
    cases = read(study.OUT / "design.json")["cases"]
    episodes = []
    focus = []
    for case in cases:
        row = read(study.OUT / "episodes" / f"{case['episode']:06d}.json")
        prior = read(ev.dest_for("target", case))
        if row["case"] != case or prior["case"] != case or row["model_hash"] != prior["model_hash"]:
            raise ValueError("Changed case or model while reporting")
        arms = {**row["arms"], "all_dense": prior["arms"]["dense"]}
        episodes.append(arms)
        fixed, full = arms["fixed"], arms["all_dense"]
        if (
            fixed["mark_success"]
            and sum(fixed["counts"][2])
            and not full["official_success"]
            and not sum(full["counts"][2])
            and not sum(full["counts"][3])
        ):
            focus.append(arms)
    table, comparisons, diagnostics = [], [], []
    lines = [
        "# 10cm 표적에서 접근과 파지·인출의 가속 효과",
        "",
        "공식 원본 501개에서 기존 11후보 모델과 시드를 고정했다. 선택한 구간 이외의 모든 명령은 1배속이다. "
        "한 번 조건은 같은 정책이 실제로 선택한 첫 가속 명령만 허용하고, 반복 조건은 해당 구간 내 다음 결정에서도 가속을 허용한다.",
        "",
        "| 정책 | 표적 성공 | 놓기 미완료 | 놓기 완료·표적 밖 | 시도당 초 | 성공 1건당 초 | 성공 시도 평균 초 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in LABELS.items():
        vals = [r[name] for r in episodes]
        successful = [v["seconds"] for v in vals if v["mark_success"]]
        total = sum(v["seconds"] for v in vals)
        done = sum(v["official_success"] for v in vals)
        s = dict(
            arm=name,
            n=len(vals),
            ok=len(successful),
            incomplete=len(vals) - done,
            outside=done - len(successful),
            seconds_per_attempt=total / len(vals),
            seconds_per_success=total / len(successful),
            mean_successful_attempt=mean(successful),
        )
        table.append(s)
        lines.append(
            f"| {label} | {s['ok']} | {s['incomplete']} | {s['outside']} | {s['seconds_per_attempt']:.2f} | "
            f"{s['seconds_per_success']:.2f} | {s['mean_successful_attempt']:.2f} |"
        )
        if name == "all_dense":
            continue
        deviations = [
            100 * dist(v["first_close"]["xyz"], e["fixed"]["first_close"]["xyz"])
            for e, v in zip(episodes, vals, strict=True)
            if v["first_close"] and e["fixed"]["first_close"]
        ]
        nums = [sum(sum(phase[1:]) for phase in v["counts"]) for v in vals]
        diagnostics.append(
            dict(
                arm=name,
                grasped=sum(v["grasped"] for v in vals),
                exited=sum(v["exited"] for v in vals),
                close_pairs=len(deviations),
                median_close_vector_shift_cm=median(deviations),
                accelerated_scenes=sum(n > 0 for n in nums),
                multiple_accelerations=sum(n > 1 for n in nums),
            )
        )
    paired = [
        dict(
            layout=c["layout"],
            style=c["style"],
            **{n + "_ok": int(a["mark_success"]) for n, a in row.items()},
        )
        for c, row in zip(cases, episodes, strict=True)
    ]
    for ref, name in [
        ("fixed", "approach_repeat"),
        ("fixed", "grasp_repeat"),
        ("grasp_repeat", "approach_repeat"),
        ("approach_first", "approach_repeat"),
        ("grasp_first", "grasp_repeat"),
    ]:
        comparisons.append(paired_summary(paired, name, ref))
    lines += [
        "",
        "| 기준 → 적용 | 회복 | 손실 | 성공률 차이(%p) | 주방 조합별 재표집 95% 구간(%p) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        lines.append(
            f"| {LABELS[c['reference']]} → {LABELS[c['candidate']]} | {c['gains']} | {c['losses']} | "
            f"{c['delta_pp']:+.1f} | {c['low95_pp']:+.1f} ~ {c['high95_pp']:+.1f} |"
        )
    lines += [
        "",
        "| 정책 | 파지 감지 | 서랍 밖으로 인출 감지 | 첫 닫힘 시 1배 대비 손·물체 상대위치 변화 중앙값 |",
        "|---|---:|---:|---:|",
    ]
    for d in diagnostics:
        lines.append(
            f"| {LABELS[d['arm']]} | {d['grasped']} | {d['exited']} | {d['median_close_vector_shift_cm']:.2f} cm |"
        )
    # This subset was identified in the previous experiment, before these interventions.
    fail = Counter(
        (not r["approach_repeat"]["mark_success"], not r["grasp_repeat"]["mark_success"])
        for r in focus
    )
    lines += [
        "",
        f"이전 실험에서 고정 1배로 표적에 성공하고 운반에 진입했으나 전 구간 정책으로는 운반·내려놓기에 "
        f"진입하지 못하고 과제를 미완료한 원본은 {len(focus)}개였다. 이 장면에서 표적 실패는 접근만 반복했을 때만 "
        f"{fail[True, False]}개, 파지·인출만 반복했을 때만 {fail[False, True]}개, 두 단독 조건에서 모두 "
        f"{fail[True, True]}개였다. 두 단독 조건에서 모두 성공한 원본은 {fail[False, False]}개였다.",
        "",
        "성공 1건당 시간은 모든 시도의 총시간을 표적 성공 수로 나눈 값이다. 성공 시도 평균은 성공한 실행만 집계한다. "
        "첫 닫힘 상대위치 변화는 두 실행의 세계 좌표계 손끝→물체 벡터 차이의 크기이며, 손끝 회전이나 접촉력은 포함하지 않는다.",
    ]
    write_table(study.OUT / "summary.csv", table)
    write_table(study.OUT / "paired.csv", comparisons)
    write_table(study.OUT / "diagnostics.csv", diagnostics)
    (study.OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize()
