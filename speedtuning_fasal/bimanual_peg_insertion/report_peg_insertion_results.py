"""Render the peg comparisons from a completed experiment archive as Markdown."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DOMAINS = {"nominal": "기본", "ood": "변경"}


def table(columns, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [line(columns), line(["---"] * len(columns)), *map(line, rows)]


def count(row):
    return f"{row['success']}/{row['n']}"


def seconds(row, key="sec_per_success"):
    value = row[key]
    return "—" if value is None else f"{value:.3f}"


def cost_interval(path, winner):
    """Resample matching scene pairs with the original seed and batch size."""
    arms = {"phase": {}, winner: {}}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] in arms:
                entries = arms[row["arm"]]
                if row["seed"] in entries:
                    raise ValueError(f"Duplicate seed {row['seed']} in {path}")
                entries[row["seed"]] = (float(row["sec"]), int(row["ok"]))
    base, learned = arms["phase"], arms[winner]
    if not base or base.keys() != learned.keys():
        raise ValueError(f"Expected matching, nonempty scene pairs in {path}")
    seeds = sorted(base, key=int)
    # Keep durations and success flags separate to preserve the original ratio of totals.
    base_sec, base_ok = np.asarray([base[s] for s in seeds]).T
    exp_sec, exp_ok = np.asarray([learned[s] for s in seeds]).T
    rng = np.random.default_rng(28730000)
    samples = []
    for _ in range(40):
        idx = rng.integers(len(seeds), size=(250, len(seeds)))
        successes_a, successes_b = base_ok[idx].sum(axis=1), exp_ok[idx].sum(axis=1)
        if np.any(successes_a == 0) or np.any(successes_b == 0):
            return None
        a = base_sec[idx].sum(axis=1) / successes_a
        b = exp_sec[idx].sum(axis=1) / successes_b
        samples.append(100 * (1 - b / a))
    return np.percentile(np.concatenate(samples), [2.5, 97.5])


def render(root):
    def read(path):
        return json.loads((root / path).read_text())

    (winner,) = read("frozen.json")
    main_rows, safety_rows, cap_rows, extra_rows = [], [], [], []
    for domain, label in DOMAINS.items():
        results = read(f"test/{domain}/summary.json")
        base, learned = results["phase"], results[winner]
        interval = cost_interval(root / "test" / domain / "paired.csv", winner)
        cost_a, cost_b = base["sec_per_success"], learned["sec_per_success"]
        reduction = "—"
        if cost_a and cost_b is not None:
            reduction = f"{100 * (1 - cost_b / cost_a):.1f}%"
            if interval is not None:
                reduction += f" [{interval[0]:.1f}, {interval[1]:.1f}]"
        main_rows.append(
            (label, count(base), count(learned), seconds(base), seconds(learned), reduction)
        )
        for name, row in (("단독", base), ("결합", learned)):
            safety_rows.append(
                (
                    label,
                    name,
                    row["violation"],
                    row["violation_ticks"],
                    row["stops"],
                    seconds(row, "first_per_success"),
                )
            )

        results = read(f"check/{domain}/summary.json")
        arms = ("phase", "original_range", "approach_extension", "transport_extension", winner)
        cap_rows.append((label, *(seconds(results[arm]) for arm in arms)))

        results = read(f"extra/{domain}/summary.json")
        for key, cap in (("phase", "단독"), ("approach3_followup", "3배"), (winner, "4배")):
            row = results[key]
            extra_rows.append(
                (label, cap, count(row), seconds(row), row["violation"], row["violation_ticks"])
            )

    stress_rows = []
    for domain, label in (("mass_only", "질량·관성만 변경"), ("friction_only", "마찰만 변경")):
        results = read(f"stress/{domain}/summary.json")
        base, learned = results["phase"], results[winner]
        stress_rows.append((label, count(base), count(learned), seconds(base), seconds(learned)))

    timing = read("serial_timing.json")
    lines = [
        "# 양팔 페그 삽입 배속 비교",
        "",
        f"SpeedTuning 단독과 결합 정책 `{winner}`을 같은 초기 자세에서 비교했다. "
        "성공당 시간은 실패한 시도까지 포함한 총 시뮬레이션 시간을 성공 수로 나눈 값이다.",
        "",
        *table(
            (
                "물성",
                "단독 성공/시도",
                "결합 성공/시도",
                "단독 초/성공",
                "결합 초/성공",
                "시간 단축률 [짝 재표집 95% 구간]",
            ),
            main_rows,
        ),
        "",
        "## 안전과 최초 접촉",
        "",
        "최초 접촉 기준 시간은 성공 시 최초 핀 접촉까지, 실패 시 전체 시도 시간을 합산한다.",
        "",
        *table(
            (
                "물성",
                "정책",
                "위반 장면",
                "위반 틱",
                "모든 배속 거부로 중단",
                "최초 접촉 기준 초/성공",
            ),
            safety_rows,
        ),
        "",
        "## 배속 상한별 초/성공",
        "",
        *table(("물성", "단독", "기존 상한", "접근만 확장", "운반만 확장", "둘 다 확장"), cap_rows),
        "",
        "## 후속 확인",
        "",
        *table(
            ("조건", "단독 성공/시도", "결합 성공/시도", "단독 초/성공", "결합 초/성공"),
            stress_rows,
        ),
        "",
        *table(("물성", "접근 상한", "성공/시도", "초/성공", "위반 장면", "위반 틱"), extra_rows),
        "",
        "## 단일 워커 실행 시간",
        "",
        *table(
            ("정책", "성공/시도", "벽시계 초/성공", "CPU 초/성공"),
            (
                (
                    name,
                    count(timing[key]),
                    seconds(timing[key], "wall"),
                    seconds(timing[key], "cpu"),
                )
                for key, name in (("phase", "단독"), (winner, "결합"))
            ),
        ),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, help="Directory containing frozen.json and evaluation folders"
    )
    args = parser.parse_args()
    print(render(args.run_dir), end="")
