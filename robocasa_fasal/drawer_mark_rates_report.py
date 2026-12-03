"""Report the paired action-set ablation and the two added fixed-speed placement curves."""

from collections import Counter

from . import drawer_mark_rates as trial
from .drawer_carry_intervention_report import paired_summary
from .drawer_mark_report import arm_summary, time_contrast
from .drawer_report import read, write_table


def summarize():
    prospective = read(trial.OUT / "prospective.json")["split"]
    cohorts = {
        "human": read(trial.marked.OUT / "cohort.json"),
        prospective: read(trial.OUT / f"{prospective}_cohort.json"),
    }
    models = read(trial.OUT / "shared_models.json")
    paired, summary, contrasts, invalid = [], [], [], []
    lines = [
        "# 10 cm 표적에서 허용 배속 4개와 6개의 짝비교",
        "",
        "주 비교의 두 정책은 시드별로 동일한 학습 데이터와 f, g 계수를 사용했다. 원본 12개(기본 8개와 추가 4개)에 "
        "각각 여섯 배속을 적용했다. 열 개 시드가 공유한 고유 원본 43개에서 새로 실행한 고정 배속 궤적은 86개다. "
        "실행 시 네 후보 조건은 1.00·1.05·1.10·1.25배, 여섯 후보 조건은 여기에 1.15·1.20배를 추가한다. "
        "운반에서만 개입하고 로봇 제어는 50ms, 속도 명령은 60ms, 계획 길이는 8이다.",
        "",
    ]
    if prospective == "shifted":
        lines += [
            "공식 MimicGen 배포 파일에서 선정한 500개 원본의 재생용 상태·XML과 환경 설정을 찾을 수 없었다. "
            "사전에 정한 대체 설계에 따라 기존 501개 시연마다 서랍 안 물체의 시작 위치를 서랍 평면에서 4mm 옮겼다. "
            "방향은 시드 2026112406으로 결과 확인 전에 지정했다. 목표는 원래 시연의 마지막 물체 위치에 고정했다. "
            "초기 정착·접촉·위치 검사를 통과한 경우를 모두 평가했다. 시연과 레이아웃은 기존 원본을 재사용했다.",
            "",
        ]
    for split, cases in cohorts.items():
        names = (
            [f"fixed_{round(100 * s)}" for s in trial.SIX] if split == "human" else ["fixed_100"]
        ) + list(trial.MODELS)
        rows = []
        for case in cases:
            record = read(trial.record_path(split, case))
            if case != record["case"] or record["shared_sha256"] != models[str(case["seed"])]:
                raise ValueError("Wrong scene or shared model")
            if "arms" not in record:
                if split != "shifted" or record["placement"]["valid"]:
                    raise ValueError("Missing paired outcomes")
                invalid.append(dict(episode=case["episode"], **record["placement"]))
                continue
            arms = record["arms"]
            if set(arms) != set(names):
                raise ValueError("Incomplete paired conditions")
            trial.audit(case, arms)
            row = dict(
                split=split,
                episode=case["episode"],
                seed=case["seed"],
                layout=case["layout"],
                style=case["style"],
                reached=arms["fixed_100"]["entry"] is not None,
            )
            for name, r in arms.items():
                row.update(
                    {
                        name + "_ok": int(r["mark_success"]),
                        name + "_sec": r["seconds"],
                        name + "_official": int(r["official_success"]),
                        name + "_carry_sec": 0.05 * r["carry_ticks"],
                        name + "_trace": r["trace_sha256"],
                        name + "_accelerated": int(any(r["counts"][1:])),
                        name + "_added": int(any(r["counts"][3:5])),
                        **{
                            f"{name}_n_{s:.2f}": n
                            for s, n in zip(trial.SIX, r["counts"], strict=True)
                        },
                    }
                )
            rows.append(row)
        if not rows:
            raise ValueError(f"No valid evaluation scenes in {split}")
        carry = [r for r in rows if r["reached"]]
        paired.extend(rows)
        title = {
            "human": "기존 공식 원본",
            "shifted": "미리 정한 새 초기 배치",
            "mimicgen": "미평가 합성 시연",
        }[split]
        labels = {
            **{f"fixed_{round(s * 100)}": f"고정 {s:.2f}배" for s in trial.SIX},
            "old": "기존 FA-SAL",
            "four": "공통 모델 · 4개 후보",
            "six": "공통 모델 · 6개 후보",
        }
        lines += [
            f"## {title}",
            "",
            f"지정한 {len(cases)}개 중 평가 {len(rows)}개, 운반에 진입한 장면 {len(carry)}개.",
            "",
            "| 정책 | 표적 성공 | 성공률 | 시도당 초 | 성공당 초 |",
            "|---|---:|---:|---:|---:|",
        ]
        for subset, group in [("all", rows), ("carry_reached", carry)]:
            for name in names:
                stats = arm_summary(subset, group, name)
                item = dict(
                    split=split,
                    **stats,
                    mean_attempt_seconds=stats["total_seconds"] / len(group),
                    accelerated_scenes=sum(r[name + "_accelerated"] for r in group),
                    added_rate_scenes=sum(r[name + "_added"] for r in group),
                    **{
                        f"commands_{s:.2f}": sum(r[f"{name}_n_{s:.2f}"] for r in group)
                        for s in trial.SIX
                    },
                )
                summary.append(item)
                if subset == "all":
                    lines.append(
                        f"| {labels[name]} | {stats['successes']}/{len(group)} | {stats['success_pct']:.2f}% | "
                        f"{item['mean_attempt_seconds']:.3f} | {stats['seconds_per_success']:.3f} |"
                    )
            for a, b in [("six", "four"), ("four", "old"), ("six", "old"), ("six", "fixed_100")]:
                both = [r for r in group if r[a + "_ok"] and r[b + "_ok"]]
                contrasts.append(
                    dict(
                        split=split,
                        subset=subset,
                        **paired_summary(group, a, b),
                        **time_contrast(group, b, a),
                        different_traces=sum(r[a + "_trace"] != r[b + "_trace"] for r in group),
                        both_success=len(both),
                        mean_delta_common_success_sec=sum(
                            r[a + "_sec"] - r[b + "_sec"] for r in both
                        )
                        / len(both)
                        if both
                        else None,
                    )
                )
            if subset == "all":
                c = contrasts[-4]
                freq = next(r for r in reversed(summary) if r["arm"] == "six")
                lines += [
                    "",
                    f"6개 후보만 성공한 장면은 {c['gains']}개, 4개 후보만 성공한 장면은 {c['losses']}개다. "
                    f"운반 명령·상태 궤적이 달라진 장면은 {c['different_traces']}개다. "
                    f"6개 후보가 새 배속을 사용한 장면은 {freq['added_rate_scenes']}개였고, "
                    f"1.15배 명령은 {freq['commands_1.15']}회, 1.20배는 {freq['commands_1.20']}회였다.",
                    "",
                ]
        if split == "human":
            patterns = Counter(
                tuple(r[f"fixed_{s}_ok"] for s in (110, 115, 120, 125)) for r in rows
            )
            write_table(
                trial.OUT / "fixed_patterns.csv",
                [
                    dict(zip(("ok_110", "ok_115", "ok_120", "ok_125"), p), n=n)
                    for p, n in sorted(patterns.items())
                ],
            )
            vulnerable = [r for r in rows if r["fixed_110_ok"] and not r["fixed_125_ok"]]
            lines += [
                f"1.10배에서 성공하고 1.25배에서 실패한 {len(vulnerable)}개 중 "
                f"1.15배로 성공한 원본은 {sum(r['fixed_115_ok'] for r in vulnerable)}개, "
                f"1.20배로 성공한 원본은 {sum(r['fixed_120_ok'] for r in vulnerable)}개였다.",
                "",
            ]
    # Fixed-speed arms are present only on the human originals.
    columns = list(dict.fromkeys(k for r in paired for k in r))
    write_table(trial.OUT / "paired.csv", [{k: r.get(k, "") for k in columns} for r in paired])
    write_table(trial.OUT / "summary.csv", summary)
    write_table(trial.OUT / "contrasts.csv", contrasts)
    if invalid:
        write_table(trial.OUT / "invalid_placements.csv", invalid)
    lines += [
        "성공당 시간에는 실패한 시도의 시뮬레이션 시간도 포함했다. 1.15·1.20배는 기존 501개 결과를 참고해 선정했다. "
        "짝비교의 95% 구간은 레이아웃·스타일 조합 단위 부트스트랩 5,000회로 계산했다.",
        "",
        "[실험 설계](design.json) · [조건별 결과](summary.csv) · [짝비교](contrasts.csv) · "
        "[고정 배속별 성공 조합](fixed_patterns.csv) · [원본별 결과](paired.csv)",
    ]
    (trial.OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize()
