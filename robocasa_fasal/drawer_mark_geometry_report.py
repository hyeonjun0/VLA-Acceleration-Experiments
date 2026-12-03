"""Paired outcomes and applied carry rates for the two marked-placement cohorts."""

from collections import Counter

import numpy as np

from .drawer_carry_intervention_report import paired_summary
from .drawer_mark_geometry import ARMS, OUT, RADIUS_M, SPEEDS, case_file, model_digest
from .drawer_mark_report import arm_summary, time_contrast
from .drawer_report import read, write_table


def summarize():
    cohorts = read(OUT / "cohort.json")
    paired, summary, contrasts, by_seed = [], [], [], []
    lines = [
        "# 10 cm 표적에서 위치 정보를 추가한 FA-SAL",
        "",
        "운반 속도를 정하는 성공 예측 모델에 물체에서 표적까지의 수평 벡터와 기준 시연 대비 물체의 수평 위치 오차를 추가했다. "
        "두 벡터는 표적 반지름(5 cm) 단위이며 속도와의 상호작용을 포함한다. "
        "실행 중에는 명령 직전에 측정하고, 8개 명령을 계획할 때는 가장 최근 오차가 유지된다고 가정한다. "
        "슬립 전이 모델, 1배 대비 가속 허용 기준, 시드별 기본 원본 8개와 추가 원본 4개, 최종 성공 라벨은 기존과 같다.",
        "",
    ]
    names = dict(fixed_100="고정 1.00배", old_g="기존 g", geometry_g="위치 정보를 추가한 g")
    for split, cases in cohorts.items():
        rows = []
        counts = Counter()
        for case in cases:
            saved = read(case_file(split, case))
            if saved["case"] != case or saved["model_sha256"] != model_digest(case["seed"]):
                raise ValueError("Wrong evaluation model or scene")
            arms = saved["arms"]
            control = arms["fixed_100"]
            seen = {}
            row = dict(split=split, **case, reached=control["entry"] is not None)
            for arm in ARMS:
                result = arms[arm]
                if (
                    result["entry"] != control["entry"]
                    or result["goal_xy"] != control["goal_xy"]
                    or not np.isclose(
                        result["distance_m"],
                        np.linalg.norm(np.subtract(result["final_xy"], result["goal_xy"])),
                        atol=1e-12,
                        rtol=0,
                    )
                    or result["mark_success"]
                    != (result["official_success"] and result["distance_m"] <= RADIUS_M)
                ):
                    raise ValueError(f"Unmatched or incorrectly scored arm {case}/{arm}")
                key = result["trace_sha256"]
                if key in seen and result != seen[key]:
                    raise ValueError("Identical carry trajectory with different outcome")
                seen[key] = result
                row.update(
                    {
                        arm + "_ok": int(result["mark_success"]),
                        arm + "_sec": result["seconds"],
                        arm + "_official": int(result["official_success"]),
                        arm + "_carry_sec": 0.05 * result["carry_ticks"],
                        arm + "_accelerated": int(any(result["counts"][1:])),
                        arm + "_intermediate": int(any(result["counts"][1:3])),
                    }
                )
                for speed, n in zip(SPEEDS, result["counts"], strict=True):
                    counts[arm, speed] += n
                    row[f"{arm}_n_{speed:.2f}"] = n
            rows.append(row)
        paired.extend(rows)
        title = "공식 target 원본 재평가" if split == "target" else "10 cm 표적 첫 평가 원본"
        lines.extend(
            [
                f"## {title}",
                "",
                f"원본 {len(rows)}개 중 운반에 진입한 장면은 {sum(r['reached'] for r in rows)}개다.",
                "",
                "| 조건 | 표적 성공 | 성공률 | 초/성공 | 1회 이상 가속한 장면 | 1.05배 / 1.10배 명령 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for subset, group in [("all", rows), ("carry_reached", [r for r in rows if r["reached"]])]:
            for arm in ARMS:
                stats = arm_summary(subset, group, arm)
                summary.append(
                    dict(
                        split=split,
                        **stats,
                        accelerated_scenes=sum(r[arm + "_accelerated"] for r in group),
                        intermediate_scenes=sum(r[arm + "_intermediate"] for r in group),
                        **{f"n_{s:.2f}": sum(r[f"{arm}_n_{s:.2f}"] for r in group) for s in SPEEDS},
                    )
                )
                if subset == "all":
                    lines.append(
                        f"| {names[arm]} | {stats['successes']}/{len(group)} | {stats['success_pct']:.2f}% | "
                        f"{stats['seconds_per_success']:.3f} | {summary[-1]['accelerated_scenes']} | "
                        f"{counts[arm, 1.05]} / {counts[arm, 1.10]} |"
                    )
            for ref in ARMS[:-1]:
                lost = [r for r in group if r[ref + "_ok"] and not r["geometry_g_ok"]]
                contrast = dict(
                    split=split,
                    subset=subset,
                    **paired_summary(group, "geometry_g", ref),
                    **time_contrast(group, ref, candidate="geometry_g"),
                    losses_placed_outside=sum(r["geometry_g_official"] for r in lost),
                    losses_used_125=sum(r["geometry_g_n_1.25"] > 0 for r in lost),
                )
                contrasts.append(contrast)
                if subset == "all":
                    lines.extend(
                        [
                            "",
                            f"{names[ref]} 대비 새 g만 성공한 장면 {contrast['gains']}개, "
                            f"비교 조건만 성공한 장면 {contrast['losses']}개. 성공률 차이 {contrast['delta_pp']:+.2f}%p "
                            f"(95% 구간 {contrast['low95_pp']:+.2f} ~ {contrast['high95_pp']:+.2f}), "
                            f"성공당 시간 차이 {contrast['delta_seconds_per_success']:+.3f}초 "
                            f"(95% 구간 {contrast['low95_seconds']:+.3f} ~ {contrast['high95_seconds']:+.3f}). "
                            f"비교 조건만 성공한 {len(lost)}개에서 새 g가 배치를 완료했으나 표적을 벗어난 경우는 "
                            f"{contrast['losses_placed_outside']}개였고, 1.25배를 사용한 경우는 {contrast['losses_used_125']}개였다.",
                        ]
                    )
        lines.append("")
        for seed in sorted({r["seed"] for r in rows}):
            group = [r for r in rows if r["seed"] == seed]
            by_seed.append(
                dict(
                    split=split,
                    seed=seed,
                    n=len(group),
                    **{a + "_ok": sum(r[a + "_ok"] for r in group) for a in ARMS},
                    **{
                        a + "_accelerated": sum(r[a + "_accelerated"] for r in group)
                        for a in ARMS[1:]
                    },
                )
            )
    lines += [
        "성공당 시간은 실패를 포함한 전체 시뮬레이션 시간을 성공 수로 나눈 값이다. "
        "95% 구간은 레이아웃·스타일 쌍 단위 5,000회 부트스트랩으로 계산했다. "
        "기존 501개 결과는 이번 입력을 제안할 때 참고했다. 추가 60개는 같은 과제의 pretrain 시연 중 "
        "열 개 시드의 학습 원본과 표적 파일럿 원본을 모두 제외하고 선택했다. 다른 서랍 실험에서 사용한 이력은 있다.",
        "",
        "[실험 설계](design.json) · [집계](summary.csv) · [짝비교](contrasts.csv) · [원본별 결과](paired.csv)",
    ]
    for name, table in [
        ("paired", paired),
        ("summary", summary),
        ("contrasts", contrasts),
        ("seeds", by_seed),
    ]:
        write_table(OUT / f"{name}.csv", table)
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize()
