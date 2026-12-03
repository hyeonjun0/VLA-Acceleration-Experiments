"""Audit paired target trajectories and summarize the single-command label experiment."""

from collections import defaultdict

import numpy as np

from .drawer_carry_intervention import OUT
from .drawer_carry_target import ARMS, FIXED, cohort, path_for
from .drawer_report import read, write_table


def paired_summary(rows, candidate, reference):
    # Resample whole layout/style groups; each draw preserves all six arms of each episode.
    groups = defaultdict(list)
    for row in rows:
        groups[row["layout"], row["style"]].append(row[candidate + "_ok"] - row[reference + "_ok"])
    groups = list(groups.values())
    diff = np.concatenate(groups)
    idx = np.random.default_rng(20261124).integers(len(groups), size=(5000, len(groups)))
    totals = np.array([sum(g) for g in groups])
    sizes = np.array([len(g) for g in groups])
    lo, hi = np.percentile(100 * totals[idx].sum(axis=1) / sizes[idx].sum(axis=1), [2.5, 97.5])
    return dict(
        reference=reference,
        candidate=candidate,
        gains=int(sum(diff > 0)),
        losses=int(sum(diff < 0)),
        delta_pp=100 * diff.mean(),
        low95_pp=lo,
        high95_pp=hi,
    )


def summarize(cases):
    rows = []
    for case in cases:
        episodes = {a: read(path_for(case, a)) for a in ARMS}
        nominal = episodes["fixed_100"]
        if any(
            e["case"] != case
            or e["arm"] != arm
            or any(e[k] != nominal[k] for k in ("initial", "entry", "approach_trace"))
            for arm, e in episodes.items()
        ):
            raise ValueError(f"Unmatched target case {case}")
        observed = {}
        row = dict(**case, reached=nominal["entry"] is not None)
        for arm, ep in episodes.items():
            trace = tuple(tuple(command) for command in ep["commands"])
            result = ep["success"], ep["seconds"]
            if trace in observed and result != observed[trace]:
                raise ValueError(
                    f"Identical applied speeds gave differing outcomes at {case}, {arm}"
                )
            observed[trace] = result
            row.update(
                {
                    arm + "_ok": int(ep["success"]),
                    arm + "_seconds": ep["seconds"],
                    arm + "_carry_seconds": 0.05 * ep["carry_ticks"],
                    arm + "_125": ep["counts"][-1],
                    arm + "_n": sum(ep["counts"]),
                }
            )
        row["g_commands_differ"] = (
            episodes["old_g"]["commands"] != episodes["single_command_g"]["commands"]
        )
        row["new_g_matches_fixed_125"] = (
            episodes["single_command_g"]["commands"] == episodes["fixed_125"]["commands"]
        )
        rows.append(row)
    write_table(OUT / "target_paired.csv", rows)
    reached = [r for r in rows if r["reached"]]
    summary, comparisons = [], []
    for subset, data in [("all", rows), ("carry_reached", reached)]:
        if not data:
            continue
        for arm in ARMS:
            successes = sum(r[arm + "_ok"] for r in data)
            summary.append(
                dict(
                    subset=subset,
                    arm=arm,
                    n=len(data),
                    successes=successes,
                    success_pct=100 * successes / len(data),
                    seconds_per_success=sum(r[arm + "_seconds"] for r in data) / successes
                    if successes
                    else None,
                    mean_carry_seconds=np.mean([r[arm + "_carry_seconds"] for r in data]),
                    fast_commands=sum(r[arm + "_125"] for r in data),
                    commands=sum(r[arm + "_n"] for r in data),
                )
            )
        for arm in ("old_g", *FIXED):
            comparisons.append(dict(subset=subset, **paired_summary(data, "single_command_g", arm)))
    write_table(OUT / "target_summary.csv", summary)
    write_table(OUT / "target_contrasts.csv", comparisons)
    train = read(OUT / "training_pairs.json")
    sampled = [r for r in train if r["site"] is not None]
    mixed = sum(len(set(r["labels"])) > 1 for r in sampled)
    phys = sum(r["distinct_end_frames"] == len(FIXED) for r in sampled)
    common_success = sum(all(r["labels"]) for r in sampled)
    common_failure = sum(not any(r["labels"]) for r in sampled)
    rates = {r["arm"]: r for r in summary if r["subset"] == "all"}
    carry_rates = {r["arm"]: r for r in summary if r["subset"] == "carry_reached"}
    c = comparisons[0]
    selection_changes = sum(r["g_commands_differ"] for r in reached)
    matches_fastest = sum(r["new_g_matches_fixed_125"] for r in reached)
    layouts = len({(r["layout"], r["style"]) for r in rows})
    lines = [
        "# 한 운반 명령의 개입으로 학습한 성공 예측기",
        "",
        f"공식 target 사람 시연 원본 {len(rows)}개({layouts}개 주방 레이아웃·스타일 조합)를 초기 배치 그대로 평가했다. "
        "기존 pretrain 원본 103개와 초기 물리 상태의 해시 중복이 없음을 확인했다. "
        f"운반에 진입한 장면은 {len(reached)}개였다. 각 장면의 시작 상태, 접근 명령열, 운반 진입 상태·시각을 짝지어 대조했다.",
        "",
        "| 운반 조건 | 전체 성공 | 운반 진입 장면 중 성공 | 전체 시도 기준 성공 1건당 시뮬레이션 시간 |",
        "|---|---:|---:|---:|",
    ]
    names = {
        **{a: f"고정 {v:.2f}배" for a, v in FIXED.items()},
        "old_g": "기존 FA-SAL",
        "single_command_g": "한 명령 개입 FA-SAL",
    }
    for r in summary:
        if r["subset"] == "all":
            sec = f"{r['seconds_per_success']:.2f}초" if r["successes"] else "정의되지 않음"
            carry = carry_rates.get(r["arm"])
            carry_result = (
                f"{carry['successes']}/{carry['n']} ({carry['success_pct']:.2f}%)"
                if carry
                else "해당 없음"
            )
            lines.append(
                f"| {names[r['arm']]} | {r['successes']}/{r['n']} ({r['success_pct']:.2f}%) | {carry_result} | {sec} |"
            )
    lines += [
        "",
        f"새 모델은 기존 FA-SAL 대비 {c['gains']}건을 되찾고 {c['losses']}건을 잃었다. "
        f"성공률 차이는 {c['delta_pp']:+.2f}%p이고, 주방 조합 단위로 5,000회 짝지어 재표집한 탐색적 95% 구간은 "
        f"{c['low95_pp']:+.2f} ~ {c['high95_pp']:+.2f}%p다. 운반 명령열이 실제로 바뀐 장면은 {selection_changes}개다. "
        "성공당 시간의 분자에는 실패한 시도의 시간도 포함한다.",
        "",
        "## 학습과 판정 범위",
        "",
        f"각 시드는 같은 기본 8장면과 추가 4장면을 사용했다. 중복을 합친 원본 {len(train)}개에서 "
        f"각 4개 속도를 실행했다. 동일 상태에서 한 명령만 개입할 수 있었던 원본은 {len(sampled)}개였으며, "
        f"{phys}개에서 네 속도가 서로 다른 시연 프레임까지 진행했다. 속도에 따라 최종 성공·실패가 갈린 원본은 "
        f"{mixed}개였다. 네 분기가 모두 성공한 원본은 {common_success}개, 모두 실패한 원본은 {common_failure}개였다.",
        "",
        "분기점은 기존 1배속 운반 기록에서 네 배속이 한 명령 동안 진행할 공간이 있는 위치 중 장면별 고정 난수로 정했다. "
        "접근·인출·개입 전후의 운반·배치는 1배속이다. 각 시드에서 한 원본의 학습 가중치 합은 1이고, "
        "4개 속도에 균등하게 배분했다. 모델 구조, 정규화, 기존 전이 모델 f, 1배속 대비 가속 허용 기준, 8명령 계획은 동일하다. "
        "평가의 접근 정책은 기존 모델을 동결했다. 원본마다 시드 하나를 사전 배정해 여섯 운반 정책에 공통 적용했다.",
        "",
        f"평가 중 1.25배 운반 명령은 기존 FA-SAL에서 {rates['old_g']['fast_commands']}/{rates['old_g']['commands']}회, "
        f"새 FA-SAL에서 {rates['single_command_g']['fast_commands']}/{rates['single_command_g']['commands']}회였다. "
        f"운반에 진입한 {len(reached)}개 중 {matches_fastest}개에서 새 FA-SAL의 전체 운반 명령열이 1.25배 고정 조건과 같았다.",
        "",
        "공식 target 시연은 별도의 주방 분포이며, 기존 685개 위치 변형과 평가 모집단이 다르다. "
        "한 지점의 한 명령을 바꾸고 1배속으로 복귀하는 개입과 여러 명령의 속도를 연속 선택하는 평가 간에는 차이가 있다.",
        "",
        "공식 배포본은 target/atomic/PickPlaceDrawerToCounter/20250820/lerobot.tar이며 SHA-256은 "
        "`f49e4eb4ee02d0f026d906618215becd08274dcfb8fad4e9deafae7df574d1b4`이다. "
        "실행은 작업 폴더에서 아래 순서로 재개할 수 있다. [RoboCasa target 시연](https://utexas.box.com/s/xec45dl0meig2yl1v4cmi1hqxw3eu74l)",
        "",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MUJOCO_GL=glfw",
        "python -m robocasa_fasal.drawer_carry_intervention",
        "python -m robocasa_fasal.drawer_carry_target",
        "```",
        "",
        "[설계](design.json) · [학습 분기 결과](training_pairs.json) · [평가 원본 목록](target_cohort.json) · "
        "[조건별 집계](target_summary.csv) · [짝비교](target_contrasts.csv) · [원본별 결과](target_paired.csv)",
    ]
    tmp = OUT / "RESULTS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "RESULTS.md")


if __name__ == "__main__":
    summarize(cohort())
