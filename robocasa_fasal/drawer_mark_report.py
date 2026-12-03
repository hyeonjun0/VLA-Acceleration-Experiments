"""Audit and summarize the paired 10 cm placement runs."""

from collections import Counter

import numpy as np

from .drawer_carry_intervention_report import paired_summary
from .drawer_mark_fasal import ARMS, FIXED, OUT, SPEEDS, case_file, mark, marked_model
from .drawer_report import read, write_table


def time_contrast(rows, reference, candidate="fasal"):
    groups = {}
    for r in rows:
        totals = groups.setdefault((r["layout"], r["style"]), np.zeros(4))
        totals += [
            r[candidate + "_sec"],
            r[candidate + "_ok"],
            r[reference + "_sec"],
            r[reference + "_ok"],
        ]
    totals = np.array(list(groups.values()))
    idx = np.random.default_rng(20261124).integers(len(totals), size=(5000, len(totals)))
    summed = totals[idx].sum(axis=1)
    valid = (summed[:, 1] > 0) & (summed[:, 3] > 0)
    delta = summed[valid, 0] / summed[valid, 1] - summed[valid, 2] / summed[valid, 3]
    lo, hi = np.percentile(delta, [2.5, 97.5])
    a, n, b, m = totals.sum(axis=0)
    return dict(delta_seconds_per_success=a / n - b / m, low95_seconds=lo, high95_seconds=hi)


def arm_summary(subset, data, arm):
    successes = sum(r[arm + "_ok"] for r in data)
    seconds = sum(r[arm + "_sec"] for r in data)
    return dict(
        subset=subset,
        arm=arm,
        n=len(data),
        successes=successes,
        success_pct=100 * successes / len(data),
        official=sum(r[arm + "_official"] for r in data),
        total_seconds=seconds,
        seconds_per_success=seconds / successes if successes else None,
        mean_carry_seconds=np.mean([r[arm + "_carry_sec"] for r in data]),
    )


def summarize(cases):
    rows = []
    reset = Counter()
    for case in cases:
        record = read(case_file(case))
        arms = record["arms"]
        if (
            record["case"] != case
            or record["model_sha256"] != marked_model(case["seed"])[1]
            or tuple(arms) != ARMS
        ):
            raise ValueError(f"Unmatched stored evaluation {case}")
        nominal = arms["fixed_100"]
        reset[record["reset_method"]] += 1
        row = dict(**case, reached=nominal["entry"] is not None)
        seen = {}
        for arm, result in arms.items():
            if (
                result["entry"] != nominal["entry"]
                or result["goal_xy"] != nominal["goal_xy"]
                or not np.isclose(
                    result["distance_m"],
                    np.linalg.norm(np.subtract(result["final_xy"], result["goal_xy"])),
                    rtol=0,
                    atol=1e-12,
                )
                or result["mark_success"]
                != (result["official_success"] and result["distance_m"] <= mark.RADIUS_M)
            ):
                raise ValueError(f"Invalid matched placement {case}/{arm}")
            key = result["trace_sha256"]
            observed = result["final_xy"], result["seconds"], result["official_success"]
            if key in seen and seen[key] != observed:
                raise ValueError(f"Divergent replay of identical carry commands {case}/{arm}")
            seen[key] = observed
            row.update(
                {
                    arm + "_ok": int(result["mark_success"]),
                    arm + "_official": int(result["official_success"]),
                    arm + "_err_cm": 100 * result["distance_m"],
                    arm + "_sec": result["seconds"],
                    arm + "_carry_sec": 0.05 * result["carry_ticks"],
                }
            )
        counts = arms["fasal"]["counts"]
        row.update({f"n_{s:.2f}": v for s, v in zip(SPEEDS, counts)})
        row["accelerated"] = any(counts[1:])
        rows.append(row)
    write_table(OUT / "paired.csv", rows)
    summary, contrasts = [], []
    carry = [r for r in rows if r["reached"]]
    for subset, data in [("all", rows), ("carry_reached", carry)]:
        summary.extend(arm_summary(subset, data, arm) for arm in ARMS)
        contrasts.extend(
            dict(subset=subset, **paired_summary(data, "fasal", arm), **time_contrast(data, arm))
            for arm in FIXED
        )
    write_table(OUT / "summary.csv", summary)
    write_table(OUT / "contrasts.csv", contrasts)
    per_arm = {r["arm"]: r for r in summary if r["subset"] == "all"}
    per_carry = {r["arm"]: r for r in summary if r["subset"] == "carry_reached"}
    c = contrasts[0]
    counts = [sum(r[f"n_{s:.2f}"] for r in carry) for s in SPEEDS]
    seeds = []
    for seed in sorted({r["seed"] for r in rows}):
        group = [r for r in rows if r["seed"] == seed]
        trained = marked_model(seed)[0]["reached_scenes"]
        train_success = {
            f"train_success_{s:.2f}": sum(
                read(mark.path_for(d, i))["mark_success"] for d in trained
            )
            for i, s in enumerate(SPEEDS)
        }
        seeds.append(
            dict(
                seed=seed,
                n=len(group),
                reached=sum(r["reached"] for r in group),
                train_reached=len(trained),
                **train_success,
                fasal_success=sum(r["fasal_ok"] for r in group),
                fixed_100_success=sum(r["fixed_100_ok"] for r in group),
                accelerated_scenes=sum(r["accelerated"] for r in group),
                **{f"n_{s:.2f}": sum(r[f"n_{s:.2f}"] for r in group) for s in SPEEDS},
            )
        )
    write_table(OUT / "seeds.csv", seeds)
    vulnerable = [r for r in carry if r["fixed_100_ok"] and not r["fixed_125_ok"]]
    easy = [r for r in carry if all(r[a + "_ok"] for a in FIXED)]
    names = {**{k: f"운반 고정 {v:.2f}배" for k, v in FIXED.items()}, "fasal": "표적 성공 g FA-SAL"}
    lines = [
        "# 10 cm 표적에서의 운반 FA-SAL",
        "",
        f"학습 장면과 초기 상태가 겹치지 않는 공식 target 원본 {len(rows)}개에서 평가했다. "
        f"이 중 운반에 진입한 원본은 {len(carry)}개다. 시연에서 마지막으로 물건을 놓은 수평 좌표를 표적 중심으로 사용했다. "
        "공식 놓기가 처음 완료된 순간 물체 중심이 반경 5 cm 이내이면 표적 성공이다.",
        "",
        "| 조건 | 전체 표적 성공 | 운반 진입 후 표적 성공 | 전체 시뮬레이션 시간 / 표적 성공 수 | 진입 후 평균 운반 시간 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        a, b = per_arm[arm], per_carry[arm]
        sec = f"{a['seconds_per_success']:.3f}초" if a["successes"] else "정의되지 않음"
        lines.append(
            f"| {names[arm]} | {a['successes']}/{a['n']} ({a['success_pct']:.2f}%) | "
            f"{b['successes']}/{b['n']} ({b['success_pct']:.2f}%) | {sec} | {b['mean_carry_seconds']:.3f}초 |"
        )
    lines += [
        "",
        f"1.00배 대비 FA-SAL만 성공한 원본은 {c['gains']}개, 고정 1.00배만 성공한 원본은 {c['losses']}개였다. "
        f"성공률 차이는 {c['delta_pp']:+.2f}%p이며 레이아웃·스타일 조합 단위로 짝지어 재표집한 탐색적 95% 구간은 "
        f"{c['low95_pp']:+.2f}~{c['high95_pp']:+.2f}%p다. 성공당 시간 차이는 {c['delta_seconds_per_success']:+.3f}초 "
        f"(같은 방식의 구간 {c['low95_seconds']:+.3f}~{c['high95_seconds']:+.3f}초)다. 성공당 시간에는 실패한 시도에 쓴 시간도 포함한다.",
        "",
        f"운반 진입 원본 {len(carry)}개 중 FA-SAL이 한 번이라도 가속한 원본은 {sum(r['accelerated'] for r in carry)}개다. "
        + "운반 명령 횟수는 "
        + ", ".join(f"{s:.2f}배 {n:,}회" for s, n in zip(SPEEDS, counts))
        + "였다. "
        + f"1.00배 성공·1.25배 실패 원본 {len(vulnerable)}개 중 FA-SAL은 {sum(r['fasal_ok'] for r in vulnerable)}개를 성공했다. "
        + f"네 고정 배속 모두 성공한 {len(easy)}개 중 FA-SAL이 한 번이라도 가속한 원본은 {sum(r['accelerated'] for r in easy)}개다.",
        "",
        f"평가 원본에서 가속을 사용한 학습 시드는 {len([s for s in seeds if s['accelerated_scenes']])}/{len(seeds)}개다. "
        "시드별 표에는 학습 원본의 고정 배속별 성공 수도 포함했다.",
        "",
        "학습은 시드마다 기존 기본 8개와 추가 4개 원본을 사용했다. 고정 배속으로 운반한 학습 궤적의 각 명령에 그 궤적의 최종 표적 성공을 부여했다. "
        "운반에 진입한 원본당 총 가중치는 1이고 네 배속에 균등 배분했다. 운반 전이 모델 f, 입력 변수, 정규화, "
        "1배속 이상의 성공 확률을 요구하는 가속 허용 규칙, 8명령 혼합 계획 및 재검사 규칙을 유지했다. "
        "표적 좌표는 성공 판정에 사용했다. 접근·인출·배치는 앞선 표적 파일럿과 같이 모든 조건에서 1배속이다.",
        "",
        "각 평가 원본에는 미리 배정된 시드 하나를 다섯 조건에 공통 적용했다. 원본의 초기 상태와 운반 진입 상태를 대조했으며, "
        f"운반 명령 없이 끝난 {reset['common_before_carry']}개 원본은 공통 물리 궤적으로 집계했다. "
        "이 평가 원본은 앞서 일반 조리대 놓기로도 평가한 적이 있다. 이번 실험에서 표적 성공을 이용한 튜닝은 학습 원본에 한정했다.",
        "",
        "[사전 설계](design.json) · [학습 모델](models) · [조건별 집계](summary.csv) · [짝비교](contrasts.csv) · [시드별 결과](seeds.csv) · [원본별 결과](paired.csv)",
    ]
    report = OUT / "RESULTS.md"
    report.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize(read(OUT / "cohort.json"))
