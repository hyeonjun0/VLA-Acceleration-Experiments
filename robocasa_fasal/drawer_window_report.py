"""Evaluate one entry decision in each approach window on matched simulator branches."""

from itertools import product

import numpy as np
from scipy.special import expit

from . import drawer_ablation as old
from .drawer_event_g import branch_path
from .drawer_event_report import choose, forecast, logistic_fit
from .drawer_gp import Tracker, confidence_multiplier
from .drawer_pilot import OUT as PILOT, CONTROL_MS, SPEEDS, save
from .drawer_report import crossed_success_interval, read, write_table
from .drawer_window_sweep import OUT, full_path


def score_window(window, protocol, data):
    test = protocol["heldout"]
    choices, scores = [], []

    def record(demo, index, policy, budget=0, seed=None, fallback=False):
        branch = data[demo, index]
        close_tick = (
            branch["closing_tick"]
            if window == "full_approach"
            else branch["labels"]["closing_tick"]
        )
        window_ticks = close_tick - branch["context"]["tick"]
        choices.append(
            dict(
                window=window,
                policy=policy,
                budget=budget,
                seed=seed,
                demo=demo,
                speed=SPEEDS[index],
                success=int(branch["official_success"]),
                seconds=branch["seconds"],
                window_ticks=window_ticks,
                fallback=fallback,
            )
        )

    for d in test:
        record(d, 0, "fixed_1")
        record(d, len(SPEEDS) - 1, "fixed_1.25")
    for budget, seed in product(protocol["budgets"], protocol["seeds"]):
        split = protocol["fit"][str(seed)]
        train = split["initial"] + split["additional"][:budget]
        history, limits, t = old.snapshot("joint8", seed, budget, PILOT / "fasal_horizons")
        model = Tracker("joint8", "eval", history, limits, t=t)
        model.width = confidence_multiplier(t, 0.05)
        plans = {
            (d, i): forecast(data[d, 0]["context"], speed, model)
            for d in train + test
            for i, speed in enumerate(SPEEDS)
        }
        keys = list(product(train, range(len(SPEEDS))))
        x = np.stack([plans[k]["x"][0] for k in keys])
        y = np.array([data[k]["official_success"] for k in keys], dtype=float)
        weights = np.full(len(keys), 1 / len(SPEEDS))
        beta = logistic_fit(x, y, weights)
        save(
            OUT / "models" / window / f"s{seed}_b{budget}.json",
            dict(
                fit_scenes=train,
                coefficients=beta.tolist(),
                success_prior=(weights @ y + 0.5) / (weights.sum() + 1),
            ),
        )
        for d in test:
            candidates = [plans[d, i] for i in range(len(SPEEDS))]
            cost = [plan["cost"] for plan in candidates]
            slack = np.array([plan["slack"] for plan in candidates])
            p = expit(np.stack([plan["x"][0] for plan in candidates]) @ beta)
            idx, fallback = choose(slack >= 0, cost)
            record(d, idx, "tracking_g", budget, seed, fallback)
            idx, fallback = choose(p >= p[0], cost)
            record(d, idx, "success_g", budget, seed, fallback)
            for i, speed in enumerate(SPEEDS):
                branch = data[d, i]
                if (
                    window == "full_approach"
                    and cost[i] != branch["closing_tick"] - branch["context"]["tick"]
                ):
                    raise ValueError(f"Wrong planned approach duration for scene {d} at {speed}")
                scores.append(
                    dict(
                        window=window,
                        budget=budget,
                        seed=seed,
                        demo=d,
                        speed=speed,
                        p_success=p[i],
                        tracking_slack_m=slack[i],
                        predicted_ticks=cost[i],
                        official_success=int(branch["official_success"]),
                    )
                )
    return choices, scores


def summarize(protocol, choices):
    groups = {}
    for row in choices:
        key = row["window"], row["policy"], row["budget"]
        groups.setdefault(key, []).append(row)
    paired = {}
    for key, rows in groups.items():
        paired[key] = {
            (seed, r["demo"]): r
            for r in rows
            for seed in (protocol["seeds"] if r["seed"] is None else [r["seed"]])
        }
    summary = []
    for key, rows in groups.items():
        window, policy, budget = key
        ok = sum(r["success"] for r in rows)
        seconds = sum(r["seconds"] for r in rows)
        row = dict(
            window=window,
            policy=policy,
            additional_scenes=budget,
            successes=ok,
            evaluations=len(rows),
            success_pct=100 * ok / len(rows),
            seconds_per_success=seconds / ok if ok else None,
            seconds_per_attempt=seconds / len(rows),
            mean_window_seconds=np.mean([r["window_ticks"] for r in rows]) * CONTROL_MS / 1000,
            accelerated=sum(r["speed"] > 1 for r in rows),
            fallback_count=sum(r["fallback"] for r in rows),
        )
        comparisons = dict(
            nominal=(window, "fixed_1", 0),
            preclose=("preclose", policy, budget),
            tracking=(window, "tracking_g", budget) if budget else None,
        )
        for label, reference in comparisons.items():
            if reference is None:
                row[f"delta_vs_{label}_pp"] = row[f"low95_vs_{label}_pp"] = row[
                    f"high95_vs_{label}_pp"
                ] = None
                continue
            base = paired[reference]
            differences = [r["success"] - base[k]["success"] for k, r in paired[key].items()]
            low, high = crossed_success_interval(paired[key], base, protocol["heldout"])
            row[f"delta_vs_{label}_pp"] = 100 * np.mean(differences)
            row[f"low95_vs_{label}_pp"], row[f"high95_vs_{label}_pp"] = low, high
        summary.append(row)
    return summary


def write_report(protocol, summary, scene_rows):
    labels = {
        "fixed_1": "고정 1배속",
        "fixed_1.25": "고정 1.25배속",
        "tracking_g": "기존 추적 g",
        "success_g": "성공 여부 g",
    }
    windows = {"preclose": "파지 직전", "full_approach": "접근 전체"}
    lines = [
        "# 서랍 접근 구간별 속도 선택 실험",
        "",
        "각 구간에 들어갈 때 1.00·1.05·1.10·1.25배 중 하나를 선택해 그리퍼를 닫기 직전까지 유지했다. "
        "단계 감지기가 운반으로 판정한 구간은 항상 1.25배, 그 외 개입 대상 밖은 1배다. "
        "두 정책 모두 같은 동결된 f와 8명령 예측을 사용한다. 기존 추적 g는 이 8명령의 추적 여유로 후보를 선별한다. "
        "성공 여부 g는 각 접근 구간에서 관측한 최종 성공·실패로 각각 학습했다. "
        "구간 중간에 속도를 다시 고르는 정책은 이 실험의 범위 밖이다.",
        "",
        "동일한 평가 장면 20개를 사용했다. 고정 속도 행은 장면별 1회이고 학습 정책은 시드 10개의 선택을 집계했다. "
        "학습 장면 수는 시드별 초기 8개에 더한 장면 수다. 성공 1건당 시간은 실패를 포함한 전체 시뮬레이션 시간의 합을 성공 건수로 나눈 값이다.",
        "",
        "| 구간 | 정책 | 추가 학습 장면 | 성공 건수 | 성공률 | 성공 1건당 시간 | 가속 선택 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        n = r["evaluations"]
        duration = (
            "산출 불가" if r["seconds_per_success"] is None else f"{r['seconds_per_success']:.2f}초"
        )
        lines.append(
            f"| {windows[r['window']]} | {labels[r['policy']]} | {r['additional_scenes'] or '—'} "
            f"| {r['successes']}/{n} | {r['success_pct']:.1f}% | {duration} | {r['accelerated']}/{n} |"
        )
    lines += [
        "",
        "| 구간 | 평가 장면 | 속도로 성패가 달라진 장면 | 네 속도 모두 성공 | 네 속도 모두 실패 |",
        "|---|---:|---:|---:|---:|",
    ]
    for window in protocol["windows"]:
        rows = [r for r in scene_rows if r["window"] == window and r["split"] == "heldout"]
        counts = [r["successful_speeds"] for r in rows]
        lines.append(
            f"| {windows[window]} | {len(rows)} | {sum(0 < c < len(SPEEDS) for c in counts)} "
            f"| {counts.count(len(SPEEDS))} | {counts.count(0)} |"
        )
    lines += [
        "",
        "접근 전체에서 두 학습 정책의 성공률 차이를 같은 장면·시드끼리 비교했다. "
        "95% 구간은 장면 20개와 학습 시드 10개를 각각 짝지어 재표집한 탐색적 구간이다.",
        "",
        "| 추가 학습 장면 | 성공 여부 g − 기존 추적 g | 95% 구간 |",
        "|---:|---:|---:|",
    ]
    for r in summary:
        if r["window"] == "full_approach" and r["policy"] == "success_g":
            lines.append(
                f"| {r['additional_scenes']} | {r['delta_vs_tracking_pp']:+.1f}%p "
                f"| {r['low95_vs_tracking_pp']:+.1f} ~ {r['high95_vs_tracking_pp']:+.1f}%p |"
            )
    lines += [
        "",
        "파지 직전 조건은 이전 시뮬레이션 기록을 사용하고, 접근 전체 조건은 같은 시연 초기 상태에서 네 속도를 모두 새로 실행했다. "
        "같은 장면의 분기 시작 상태와 두 구간 1배속의 닫힘 시각·공식 성공·전체 시간이 일치하는지 확인했다. "
        "저장한 점수와 선택을 각 속도의 실제 실행 결과와 연결해 평가했다.",
        "",
        "[정책 집계와 짝비교 구간](summary.csv) · [장면별 네 속도 성패](scene_outcomes.csv) · "
        "[실제 정책 선택](choices.csv) · [후보 예측](predictions.csv) · [실험 설정](design.json)",
    ]
    temp = OUT / "RESULTS.md.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(OUT / "RESULTS.md")


def evaluate(protocol):
    train = {d for split in protocol["fit"].values() for ids in split.values() for d in ids}
    test = protocol["heldout"]
    choices, scores, scene_rows = [], [], []
    for window, path in [("preclose", branch_path), ("full_approach", full_path)]:
        data = {}
        for d in sorted(train.union(test)):
            branches = [read(path(d, i)) for i in range(len(SPEEDS))]
            if any(r["context"] != branches[0]["context"] for r in branches):
                raise ValueError(f"Unmatched state at entry to {window} on scene {d}")
            row = dict(
                window=window,
                split="heldout" if d in test else "fit",
                demo=d,
                successful_speeds=sum(r["official_success"] for r in branches),
            )
            for i, r in enumerate(branches):
                if r["speed"] != SPEEDS[i] or r["demo"] != d:
                    raise ValueError(f"Wrong branch identity for {window}/{d}/{i}")
                data[d, i] = r
                row[f"success_{SPEEDS[i]:.2f}"] = int(r["official_success"])
            scene_rows.append(row)
        selections, predictions = score_window(window, protocol, data)
        choices.extend(selections)
        scores.extend(predictions)
    summary = summarize(protocol, choices)
    for name, rows in [
        ("scene_outcomes", scene_rows),
        ("choices", choices),
        ("predictions", scores),
        ("summary", summary),
    ]:
        write_table(OUT / f"{name}.csv", rows)
    write_report(protocol, summary, scene_rows)
    save(
        OUT / "complete.json",
        dict(
            full_approach_simulations=(len(test) + len(train)) * len(SPEEDS),
            heldout_scenes=len(test),
            choices=len(choices),
            predictions=len(scores),
        ),
    )
    print("Window comparison complete", flush=True)
