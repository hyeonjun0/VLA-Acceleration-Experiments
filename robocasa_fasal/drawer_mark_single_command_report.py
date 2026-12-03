"""Summarize placement outcomes at the matched forks and during closed-loop execution."""

import fcntl
from itertools import combinations

from . import drawer_mark_single_command as trial
from .drawer_carry_intervention_report import paired_summary
from .drawer_mark_report import arm_summary, time_contrast
from .drawer_report import read, write_table


def training_results():
    design = read(trial.OUT / "design.json")
    rows = []
    for demo, sites in design["sites"].items():
        for site in sites:
            branches = [read(trial.training_path(int(demo), site, r)) for r in trial.RATES]
            nominal = branches[0]
            rows.append(
                dict(
                    demo=int(demo),
                    site=site,
                    tick=nominal["state"][4],
                    **{
                        f"a{r}_ok": int(b["mark_success"])
                        for r, b in zip(trial.RATES, branches, strict=True)
                    },
                    **{
                        f"a{r}_error_cm": 100 * b["distance_m"]
                        for r, b in zip(trial.RATES, branches, strict=True)
                    },
                )
            )
    write_table(trial.OUT / "training_sites.csv", rows)
    mixed = [r for r in rows if any(r[f"a{rate}_ok"] != r["a100_ok"] for rate in trial.RATES[1:])]
    rate_summary = []
    for rate in trial.RATES:
        rate_summary.append(
            dict(
                rate=rate,
                sites=len(rows),
                successes=sum(r[f"a{rate}_ok"] for r in rows),
                harmed=sum(r["a100_ok"] and not r[f"a{rate}_ok"] for r in rows),
                rescued=sum(not r["a100_ok"] and r[f"a{rate}_ok"] for r in rows),
            )
        )
    write_table(trial.OUT / "training_rates.csv", rate_summary)
    return rows, mixed, rate_summary


def summarize():
    with (trial.OUT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _summarize()


def _summarize():
    pools = read(trial.OUT / "cohort.json")
    training, mixed, rate_summary = training_results()
    summary, contrasts, paired = [], [], []
    labels = dict(
        fixed_100="고정 1배",
        whole_four="전체 운반 g · 4후보",
        whole_dense="전체 운반 g · 11후보",
        single_four="한 명령 g · 4후보",
        single_dense="한 명령 g · 11후보",
    )
    lines = [
        "# 10 cm 표적에서 한 운반 명령의 배속 개입",
        "",
        f"기존 학습 원본 43개 가운데 {len({r['demo'] for r in training})}개에서 개입 가능한 운반 상태를 찾았다. "
        f"운반 초·중·후반 총 {len(training)}개 상태에서, 상태별로 단 한 명령의 배속을 11개 후보에서 바꿨다. "
        "나머지 명령은 1배로 실행하고 첫 공식 배치에서 반경 5 cm 표적을 확인했다. "
        "평가의 네 FA-SAL 정책은 같은 전이 모델, 60 ms 명령 주기, m=8 계획과 1배 대비 가속 허용 규칙을 사용했다.",
        "",
        "11개 후보는 " + ", ".join(f"{s:.2f}배" for s in trial.DENSE) + "다. "
        f"단일 명령으로 표적 성패가 바뀐 학습 상태는 {len(mixed)}/{len(training)}개이며, "
        f"원본 단위로는 {len({r['demo'] for r in mixed})}개다. "
        "배속별 성공·실패와 최종 오차를 학습 시점별 파일에 남겼다.",
        "",
        "| 한 명령 개입 배속 | 표적 성공 | 1배만 성공 | 개입만 성공 |",
        "|---|---:|---:|---:|",
    ]
    for r in rate_summary:
        lines.append(
            f"| {r['rate'] / 100:.2f}배 | {r['successes']}/{r['sites']} | {r['harmed']} | {r['rescued']} |"
        )
    lines.append("")
    for split, cases in pools.items():
        rows = []
        for case in cases:
            record = read(trial.case_file(split, case))
            seed = case["seed"]
            if record["case"] != case or record["model_sha256"] != {
                "whole": trial.previous.shared_model(seed)[1],
                "single": trial.single_model(seed)[1],
            }:
                raise ValueError(f"Unexpected episode or models in {case}")
            arms = record["arms"]
            if set(arms) != set(trial.ARMS):
                raise ValueError(f"Missing arm on {case}")
            row = dict(split=split, **case, reached=arms["fixed_100"]["entry"] is not None)
            for name, a in arms.items():
                row.update(
                    {
                        name + "_ok": int(a["mark_success"]),
                        name + "_sec": a["seconds"],
                        name + "_official": int(a["official_success"]),
                        name + "_carry_sec": 0.05 * a["carry_ticks"],
                        name + "_error_cm": 100 * a["distance_m"],
                        name + "_trace": a["trace_sha256"],
                        name + "_accelerated": int(any(a["counts"][1:])),
                        **{
                            f"{name}_n_{r}": n
                            for r, n in zip(trial.RATES, a["counts"], strict=True)
                        },
                    }
                )
            rows.append(row)
        paired.extend(rows)
        carry = [r for r in rows if r["reached"]]
        title = "공식 평가 원본" if split == "target" else "별도 pretrain 평가 원본"
        lines += [
            f"## {title}",
            "",
            f"전체 {len(rows)}개, 운반 진입 {len(carry)}개.",
            "",
            "| 정책 | 표적 성공 | 시도당 초 | 성공당 초 | 가속한 장면 |",
            "|---|---:|---:|---:|---:|",
        ]
        for subset, group in [("all", rows), ("carry_reached", carry)]:
            for name in trial.ARMS:
                a = arm_summary(subset, group, name)
                s = dict(
                    split=split,
                    **a,
                    mean_attempt_seconds=a["total_seconds"] / len(group),
                    accelerated_scenes=sum(r[name + "_accelerated"] for r in group),
                    **{
                        f"commands_{r}": sum(row[f"{name}_n_{r}"] for row in group)
                        for r in trial.RATES
                    },
                )
                summary.append(s)
                if subset == "all":
                    lines.append(
                        f"| {labels[name]} | {a['successes']}/{len(group)} ({a['success_pct']:.2f}%) | "
                        f"{s['mean_attempt_seconds']:.4f} | {a['seconds_per_success']:.4f} | {s['accelerated_scenes']} |"
                    )
            for b, a in combinations(trial.ARMS, 2):
                c = dict(
                    split=split,
                    subset=subset,
                    **paired_summary(group, a, b),
                    **time_contrast(group, b, a),
                    changed_traces=sum(r[a + "_trace"] != r[b + "_trace"] for r in group),
                )
                contrasts.append(c)
        lines.append("")
        focus = [
            ("single_four", "whole_four"),
            ("single_dense", "whole_dense"),
            ("single_dense", "single_four"),
        ]
        for a, b in focus:
            c = next(
                c
                for c in contrasts
                if c["split"] == split
                and c["subset"] == "all"
                and (c["candidate"], c["reference"]) == (a, b)
            )
            lines += [
                f"{labels[b]} 대비 {labels[a]}는 {c['gains']}건을 회복했고 {c['losses']}건을 잃었다. "
                f"운반 명령 기록은 {c['changed_traces']}개에서 달랐다. 성공당 시간 차이는 "
                f"{c['delta_seconds_per_success']:+.4f}초였다.",
                "",
            ]
    lines += [
        "학습 라벨은 한 번만 가속한 뒤 1배로 복귀하는 효과를 측정한다. 여러 명령을 연속으로 가속할 때의 누적 영향은 "
        "닫힌루프 평가에서 측정했다. 평가 장면은 모두 학습에서 제외했으며 이전 실험에도 사용한 원본이다. "
        "성공당 시간은 실패에 쓴 시간도 포함한다.",
        "",
        "[설계](design.json) · [학습 상태별 결과](training_sites.csv) · [학습 배속별 집계](training_rates.csv) · "
        "[평가 집계](summary.csv) · [평가 짝비교](contrasts.csv) · [장면별 결과](paired.csv)",
    ]
    for name, table in [("summary", summary), ("contrasts", contrasts), ("paired", paired)]:
        write_table(trial.OUT / f"{name}.csv", table)
    path = trial.OUT / "RESULTS.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    summarize()
