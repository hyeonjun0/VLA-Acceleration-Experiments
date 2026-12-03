"""Paired outcome report for the binary-head m=8 replays."""

from collections import defaultdict
import numpy as np

from .drawer_offset_success_m8 import (
    BUDGETS,
    OUT,
    REPORT_DIR,
    TRACKING,
    archived_branch,
    fitted_head,
)
from .drawer_report import read, write_table
from .drawer_pilot import save


def paired(rows, reference):
    differences = defaultdict(list)
    for row in rows:
        delta = int(row["success"]) - int(row[reference + "_success"])
        differences[row["demo"]].append(delta)
    groups = list(differences.values())
    ids = np.random.default_rng(20261123).integers(len(groups), size=(5000, len(groups)))
    deltas = np.concatenate(groups)
    totals = np.array([sum(g) for g in groups])[ids].sum(axis=1)
    counts = np.array([len(g) for g in groups])[ids].sum(axis=1)
    lo, hi = np.percentile(100 * totals / counts, [2.5, 97.5])
    return dict(
        reference=reference,
        gains=int(sum(deltas > 0)),
        losses=int(sum(deltas < 0)),
        delta_pp=100 * deltas.mean(),
        low95_pp=lo,
        high95_pp=hi,
    )


def summarize():
    cases = read(TRACKING / "cohort.json")
    rows = []
    for case in sorted(cases, key=lambda c: (c["demo"], c["key"])):
        demo, key = case["demo"], case["key"]
        branches = [archived_branch(case, i) for i in range(4)]
        old = read(TRACKING / "episodes" / f"d{demo}" / (key + ".json"))
        if old["case"] != case or any(x["context"] != branches[0]["context"] for x in branches):
            raise ValueError(f"Unpaired source data for {case}")
        fixed = old["baseline"]
        if (fixed["success"], fixed["seconds"]) != (
            branches[0]["official_success"],
            branches[0]["seconds"],
        ):
            raise ValueError(f"Baseline mismatch for {case}")
        for budget in BUDGETS:
            result = read(OUT / "episodes" / f"d{demo}" / f"{key}_b{budget}.json")
            tracking = old["budgets"][str(budget)]
            if (result["case"], result["budget"]) != (case, budget) or demo in fitted_head(
                case["seed"], budget
            )["fit_scenes"]:
                raise ValueError(f"Mismatched policy or training split for {case}")
            counts = result["counts"]
            if result["plans"] < 1 or sum(counts) < result["plans"]:
                raise ValueError(f"Invalid plan counts for {case}")
            rows.append(
                dict(
                    **case,
                    budget=budget,
                    fixed_success=int(fixed["success"]),
                    fixed_seconds=fixed["seconds"],
                    tracking_success=int(tracking["success"]),
                    tracking_seconds=tracking["seconds"],
                    success=int(result["success"]),
                    seconds=result["seconds"],
                    plans=result["plans"],
                    revoked=result["revoked"],
                    fast_commands=sum(counts[1:]),
                    commands=sum(counts),
                    tracking_fast_commands=tracking["fast_commands"],
                    n_fixed_speeds_succeed=sum(x["official_success"] for x in branches),
                )
            )
    if (
        len(cases) != 685
        or len(rows) != len(cases) * len(BUDGETS)
        or len({r["demo"] for r in rows}) != 58
    ):
        raise ValueError("Incomplete evaluation")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_table(REPORT_DIR / "episodes.csv", rows)
    summary, comparisons, mixed = [], [], []
    for budget in BUDGETS:
        block = [r for r in rows if r["budget"] == budget]
        for name, prefix in [("fixed", "fixed_"), ("tracking_g", "tracking_"), ("success_g", "")]:
            ok = sum(r[prefix + "success"] for r in block)
            duration = sum(r[prefix + "seconds"] for r in block)
            accelerations = [0 if name == "fixed" else r[prefix + "fast_commands"] for r in block]
            summary.append(
                dict(
                    budget=budget,
                    policy=name,
                    placements=len(block),
                    successes=ok,
                    success_pct=100 * ok / len(block),
                    seconds_per_success=duration / ok,
                    mean_seconds=duration / len(block),
                    accelerated=sum(n > 0 for n in accelerations),
                )
            )
        for ref in ("fixed", "tracking"):
            comparisons.append(dict(budget=budget, **paired(block, ref)))
        for group, subset in [
            ("mixed", [r for r in block if 0 < r["n_fixed_speeds_succeed"] < 4]),
            (
                "recoverable",
                [r for r in block if not r["fixed_success"] and r["n_fixed_speeds_succeed"] > 0],
            ),
            ("all_fail", [r for r in block if r["n_fixed_speeds_succeed"] == 0]),
        ]:
            mixed.append(
                dict(
                    budget=budget,
                    subset=group,
                    placements=len(subset),
                    fixed=sum(r["fixed_success"] for r in subset),
                    tracking=sum(r["tracking_success"] for r in subset),
                    success_g=sum(r["success"] for r in subset),
                )
            )
    write_table(REPORT_DIR / "summary.csv", summary)
    write_table(REPORT_DIR / "paired.csv", comparisons)
    write_table(REPORT_DIR / "subsets.csv", mixed)
    lines = [
        "# 성공 여부 g로 8명령을 재계획한 서랍 실험",
        "",
        "58개 원본에서 만든 동일한 위치 변형 685개를 평가했다. 각 배치에서 두 g는 같은 학습 시드, "
        "추가 학습 예산, 전이 모델 f를 사용했다. 운반 속도는 1.25배였다.",
        "",
        "| 정책 | 추가 학습 | 성공 | 성공률 | 성공 1건당 시간 | 한 번이라도 접근을 가속한 배치 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"fixed": "접근 1배속", "tracking_g": "추적 오차 g", "success_g": "성공 여부 g"}
    for r in summary:
        if r["policy"] == "fixed" and r["budget"] != BUDGETS[0]:
            continue
        budget = "—" if r["policy"] == "fixed" else str(r["budget"]) + "회"
        lines.append(
            f"| {labels[r['policy']]} | {budget} | {r['successes']}/{r['placements']} | {r['success_pct']:.1f}% | "
            f"{r['seconds_per_success']:.2f}초 | {r['accelerated']} |"
        )
    lines += [
        "",
        "성공 1건당 시간은 실패한 시도를 포함한 총 시뮬레이션 시간을 성공 수로 나눈 값이다.",
        "",
        "| 추가 학습 | 성공 여부 g의 비교 대상 | 되찾은 성공 | 잃은 성공 | 성공률 차이 | 탐색적 95% 구간 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in comparisons:
        reference = "접근 1배속" if r["reference"] == "fixed" else "추적 오차 g"
        lines.append(
            f"| {r['budget']}회 | {reference} | {r['gains']} | {r['losses']} | {r['delta_pp']:+.1f}%p | "
            f"{r['low95_pp']:+.1f} ~ {r['high95_pp']:+.1f}%p |"
        )
    lines += [
        "",
        "같은 배치에서 비교 대상만 실패하고 성공 여부 g가 성공한 경우를 되찾은 성공으로 집계했다. "
        "구간은 원본 장면 단위의 짝지은 재표집 5,000회로 계산했다.",
        "",
        "| 추가 학습 | 배치 구분 | 1배속 성공 | 추적 오차 g 성공 | 성공 여부 g 성공 |",
        "|---:|---|---:|---:|---:|",
    ]
    names = {
        "mixed": "네 고정 속도에서 성패가 갈림",
        "recoverable": "1배속 실패, 고정 가속으로 회복 가능",
        "all_fail": "네 고정 속도 모두 실패",
    }
    for r in mixed:
        n = r["placements"]
        lines.append(
            f"| {r['budget']}회 | {names[r['subset']]} | {r['fixed']}/{n} | {r['tracking']}/{n} | {r['success_g']}/{n} |"
        )
    lines += [
        "",
        "## 평가 조건",
        "",
        "기존 접근 전체 실험에서 작업의 최종 성공(1)과 실패(0)로 적합한 로지스틱 모델을 동결했다. "
        "성공 모델은 접근 시작 상태를 입력으로 쓰고 학습 장면마다 네 고정 속도의 실제 분기에서 성패 라벨을 얻었다. "
        "추적 모델은 해당 시드의 초기 및 능동 수집 궤적에서 명령별 추적 오차를 학습했다. "
        "표의 추가 학습 횟수는 원본 장면 수이며 두 모델의 학습용 물리 실행 수는 다르다. "
        "이번에는 접근 중간의 관측 및 예측 상태에서도 "
        "동일한 계수로 후보 속도와 1배속의 성공확률을 비교했다. 이 확률은 중간 상태의 새 분기 데이터로 보정하지 않았다.",
        "",
        "계획 길이는 최대 8명령이며 명령마다 네 배율을 조합할 수 있다. 각 후보는 해당 배율의 8명령 예측 특징을 "
        "사용해 같은 상태의 1배속 이상일 경우 허용했다. 허용된 계획 중 기존 시간 기준이 가장 빠른 계획을 선택하고, "
        "계획에 남은 가속 명령은 실제 관측 상태에서 다시 검사했다. 제어 모드 경계나 첫 닫힘에서 계획을 잘랐다. "
        "예측 중에는 물체와 서랍의 위치를 현재 관측값으로 두고, f가 예측한 상대 위치로 서랍 벽까지의 거리를 계산했다.",
        "",
        "각 배치의 원본 장면은 해당 모델의 학습에서 제외했다. 저장된 원래 상태 해시 및 네 속도의 진입 예측을 "
        "검사하고, 접근 전체에 한 속도만 쓴 경우 기존 물리 분기와 공식 성공·시간을 대조했다. "
        "원래 추적 g로 수집한 f 및 성공 여부 g 체크포인트를 사용한 평가이며 성공 여부 g로 능동 수집을 다시 수행한 결과는 별도 실험 대상이다.",
        "",
        "[배치별 기록](episodes.csv) · [전체 집계](summary.csv) · [배치별 짝비교 집계](paired.csv) · [실험 설정](design.json)",
    ]
    tmp = REPORT_DIR / "RESULTS.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT_DIR / "RESULTS.md")
    save(
        REPORT_DIR / "complete.json",
        dict(placements=len(cases), episodes=len(rows), parents=58, budgets=BUDGETS, horizon=8),
    )


if __name__ == "__main__":
    summarize()
