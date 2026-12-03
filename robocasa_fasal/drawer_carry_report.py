"""Summarize the matched fixed and adaptive carry policies."""

import numpy as np

from .drawer_carry_experiment import (
    BUDGET,
    HORIZON,
    OUT,
    SPEEDS,
    experiment,
    result_path,
    training_file,
)
from .drawer_offset_success_report import paired
from .drawer_report import read, write_table
from .drawer_pilot import save


def summarize(cases, training):
    rows = []
    counts = dict.fromkeys(SPEEDS, 0)
    for case in sorted(cases, key=lambda c: (c["demo"], c["key"])):
        fixed, adaptive = [read(result_path(case, arm)) for arm in ("fixed", "adaptive")]
        if any(
            r["case"] != case or r["arm"] != arm
            for r, arm in [(fixed, "fixed"), (adaptive, "adaptive")]
        ):
            raise ValueError(f"Case identity mismatch on {case}")
        if fixed["entry"] != adaptive["entry"]:
            raise ValueError(f"Unpaired carry state on {case}")
        entry = adaptive["entry"]
        commands = sum(adaptive["counts"])
        plans = adaptive["plans"]
        if bool(entry) != bool(plans) or bool(entry) != bool(commands):
            raise ValueError("Missing or unexpected carry decision")
        if entry and (
            plans[0]["tick"] != entry["tick"]
            or any(len(p["plan"]) != HORIZON or p["plan"][0] / 100 not in SPEEDS for p in plans)
        ):
            raise ValueError("Invalid saved carry plan")
        if not entry and (fixed["success"], fixed["seconds"]) != (
            adaptive["success"],
            adaptive["seconds"],
        ):
            raise ValueError("Invalid unreached pair")
        for speed, n in zip(SPEEDS, adaptive["counts"]):
            counts[speed] += n
        rows.append(
            dict(
                **case,
                entry_hash=entry["sha256"] if entry else "",
                carry_reached=bool(entry),
                entry_tick=entry["tick"] if entry else None,
                fixed_success=int(fixed["success"]),
                success=int(adaptive["success"]),
                fixed_seconds=fixed["seconds"],
                seconds=adaptive["seconds"],
                fixed_carry_ticks=fixed["carry_ticks"],
                carry_ticks=adaptive["carry_ticks"],
                commands=commands,
                slower_commands=sum(adaptive["counts"][:-1]),
                plans=len(plans),
                revoked=adaptive["revoked"],
                **{f"commands_{s:.2f}": n for s, n in zip(SPEEDS, adaptive["counts"])},
            )
        )
    if len(rows) != 685 or len({(r["demo"], r["key"]) for r in rows}) != 685:
        raise ValueError("Incomplete pairs")
    write_table(OUT / "paired_episodes.csv", rows)
    reached = [r for r in rows if r["carry_reached"]]
    summaries = []
    for name, group in [("all", rows), ("carry_reached", reached)]:
        both = [r for r in group if r["success"] and r["fixed_success"]]
        ok, fixed_ok = sum(r["success"] for r in group), sum(r["fixed_success"] for r in group)
        summaries.append(
            dict(
                subset=name,
                pairs=len(group),
                fixed_successes=fixed_ok,
                successes=ok,
                fixed_seconds_per_success=sum(r["fixed_seconds"] for r in group) / fixed_ok
                if fixed_ok
                else None,
                seconds_per_success=sum(r["seconds"] for r in group) / ok if ok else None,
                shared_success=len(both),
                shared_mean_seconds_saved=np.mean([r["fixed_seconds"] - r["seconds"] for r in both])
                if both
                else None,
                fixed_mean_carry_seconds=0.05 * np.mean([r["fixed_carry_ticks"] for r in group]),
                mean_carry_seconds=0.05 * np.mean([r["carry_ticks"] for r in group]),
                slower_cases=sum(r["slower_commands"] > 0 for r in group),
                **paired(group, "fixed"),
            )
        )
    write_table(OUT / "summary.csv", summaries)
    demos = sorted({d for scenes in training.values() for d in scenes})
    training_rows = []
    for demo in demos:
        branches = [read(training_file(demo, i)) for i in range(4)]
        training_rows.append(
            dict(
                demo=demo,
                reached=branches[0]["entry"] is not None,
                **{f"success_{s:.2f}": int(b["success"]) for s, b in zip(SPEEDS, branches)},
                discordant=len({b["success"] for b in branches}) > 1,
            )
        )
    write_table(OUT / "training_pairs.csv", training_rows)
    n_train = sum(r["reached"] for r in training_rows)
    mixed = sum(r["discordant"] for r in training_rows)
    models = [read(OUT / "models" / f"s{s}.json") for s in training]
    for s, m in zip(training, models):
        if m["fit_scenes"] != training[s] or m["budget"] != BUDGET:
            raise ValueError("Training roster mismatch")
    lines = [
        "# 운반 중 최대 8명령을 내다보는 속도 선택",
        "",
        "동일한 서랍 배치 685개(원본 58개)에서 접근은 기존 성공 여부 g를 사용했다. 추가 학습은 시드당 4장면이다. "
        "한 조건은 운반을 1.25배로 고정했고, 다른 조건은 운반 중 1.00·1.05·1.10·1.25배를 선택했다. "
        "인출과 배치·후퇴는 1배속이다.",
        "",
        "| 평가 대상 | 고정 1.25배 성공 | 운반 속도 선택 성공 | 차이 | 되찾음 / 잃음 | 고정 성공당 시간 | 속도 선택 성공당 시간 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, r in zip(("전체 배치", "운반에 진입한 배치"), summaries):
        lines.append(
            f"| {title} | {r['fixed_successes']}/{r['pairs']} | {r['successes']}/{r['pairs']} | "
            f"{r['delta_pp']:+.2f}%p | {r['gains']} / {r['losses']} | "
            f"{r['fixed_seconds_per_success']:.2f}초 | {r['seconds_per_success']:.2f}초 |"
        )
    a = summaries[0]
    lines += [
        "",
        f"성공당 시간은 실패한 시도를 포함한 총 시뮬레이션 시간을 성공 수로 나눈 값이다. "
        f"전체 성공률 차이의 탐색적 95% 구간은 {a['low95_pp']:+.2f} ~ {a['high95_pp']:+.2f}%p다. "
        "원본 장면 단위로 5,000회 짝지어 재표집했다.",
        "",
        f"운반 진입 {len(reached)}개 중 {a['slower_cases']}개에서 1.25배보다 느린 명령을 한 번 이상 선택했다. "
        f"운반 진입 시 물리 상태·관측·시각을 두 조건 간에 대조했다. 단계 감지기가 운반을 기록하지 않은 "
        f"{len(rows) - len(reached)}개는 공통 궤적으로 집계했고, 그중 "
        f"{sum(r['success'] for r in rows if not r['carry_reached'])}개에서 공식 작업 성공을 관측했다. "
        f"운반 진입 배치에서 평균 운반 시간은 고정 {summaries[1]['fixed_mean_carry_seconds']:.2f}초, "
        f"속도 선택 {summaries[1]['mean_carry_seconds']:.2f}초였다. "
        f"운반 계획을 총 {sum(r['plans'] for r in rows):,}번 선택했고, 예정된 가속이 실제 상태에서 "
        f"허용되지 않아 다시 계획한 횟수는 {sum(r['revoked'] for r in rows):,}번이었다.",
        "",
        "| 운반 속도 | 실행 명령 수 |",
        "|---:|---:|",
    ]
    lines.extend(f"| {s:.2f}배 | {counts[s]} |" for s in SPEEDS)
    lines += [
        "",
        "## 운반 모델과 학습 자료",
        "",
        f"각 시드는 기존 기본 8장면과 추가 4장면만 사용했다. 시드 사이에 겹치는 원본을 합치면 {len(demos)}개이며 "
        f"각 원본에서 운반 속도 네 가지를 실행했다(총 {len(demos) * 4}회). "
        f"접근과 인출을 1배속으로 고정한 학습 실행 중 {n_train}개 원본이 운반에 진입했고, "
        f"이 중 {mixed}개에서 속도별 최종 성패가 갈렸다. 각 시드 모델은 운반에 도달한 자기 학습 장면의 관측만 사용했다. "
        "평가에서는 학습에서 제외된 원본 장면의 위치 변형과 기존 접근 정책을 사용했다.",
        "",
        "운반은 파지한 물체가 서랍을 벗어나면 시작되며, 조리대 지지 또는 놓기 단계로 전환되면 끝난다. "
        "f는 명령을 실행한 뒤 물체가 손에서 미끄러진 거리의 변화를 예측한다. "
        "g는 운반 중 관측한 상태와 속도에서 공식 작업 성공(1) 또는 실패(0)를 예측한다. "
        "상태에는 첫 파지 이후의 미끄러짐, 최근 미끄러짐 속도, 파지 접촉, 시연 진행도, 다음 제어 경계까지의 거리가 포함된다. "
        "원본마다 학습 가중치의 합은 1이고 각 속도 분기의 비중은 같다. "
        "고정 속도 궤적의 최종 성패를 각 운반 명령에 연결했으므로 명령 하나를 바꾼 효과는 따로 측정해야 한다.",
        "",
        "실행 중에는 최대 8개 명령의 혼합 속도열을 검사한다. 각 예측 상태에서 같은 상태의 1배속 이상으로 "
        "성공확률을 예측한 속도를 허용하고 가장 시간이 짧을 것으로 예상된 계획을 고른다. 미래 파지 접촉은 "
        "계획 진입 때 관측값을 사용한다. 실제 명령 직전 가속 허용 여부를 다시 검사하고, 실패하거나 제어 모드가 바뀌면 재계획한다. "
        "속도 명령 주기는 평균 60ms, 제어 틱은 50ms다.",
        "",
        "각 조건의 원자료는 episodes/fixed 및 episodes/adaptive에 있다. 적응 조건은 계획 시각(제어 틱), "
        "미끄러짐, 속도별 예측 확률, 계획된 명령열과 재계획 이유를 저장했다.",
        "",
        "[실험 설계](design.json) · [배치별 비교](paired_episodes.csv) · [전체·운반 진입 집계](summary.csv) · [학습 장면별 분기](training_pairs.csv)",
        "",
        "작업 폴더 hyeonjun에서 아래 명령으로 실행한다. 이미 완료한 물리 실행은 저장된 결과를 읽는다.",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=glfw python -m robocasa_fasal.drawer_carry_experiment",
        "```",
    ]
    tmp = OUT / "RESULTS.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "RESULTS.md")
    save(
        OUT / "complete.json",
        dict(
            pairs=len(rows),
            reached=len(reached),
            parents=58,
            models=len(models),
            training_runs=len(demos) * 4,
            additional_scenes=BUDGET,
            horizon=HORIZON,
            fixed_replays=len(rows),
            adaptive_replays=len(reached),
        ),
    )


if __name__ == "__main__":
    summarize(*experiment())
