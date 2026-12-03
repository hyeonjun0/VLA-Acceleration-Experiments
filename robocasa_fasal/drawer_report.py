"""Summarize the paired interventions and the matched approach-learning ablations."""

from collections import Counter
import csv
import json
import sys
import time
from math import dist, sqrt
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import binomtest

from .drawer_gp import Tracker, phi

from .drawer_ablation import OUT, METHODS, BUDGETS, SEEDS, snapshot
from .evaluate_speed_rules import write_table


def read(p):
    return json.loads(p.read_text())


def rate(n, d):
    return n / d if d else None


def diagnostics():
    rows = []
    for p in sorted((OUT.parent / "diagnosis").glob("*.json")):
        branches = read(p)
        base = branches["fixed"]
        for site in ("far", "near"):
            r = branches[site]
            if not r["applied"]:
                continue
            start = r["sites"][site]
            assert start == base["sites"][site]
            rows.append(
                dict(
                    demo=r["demo"],
                    site=site,
                    reference_frame=start["pos"],
                    state_sha256=start["sha256"],
                    distance_m=dist(start["xyz"], [0] * 3),
                    relative_xyz_m=str(start["xyz"]),
                    relative_velocity_mps=str(start["velocity"]),
                    baseline_grasped=int(base["grasped"]),
                    pulse_grasped=int(r["grasped"]),
                    baseline_success=int(base["success"]),
                    pulse_success=int(r["success"]),
                    close_pose_shift_mm=1000 * dist(base["first_close_xyz"], r["first_close_xyz"])
                    if base["first_close_xyz"] and r["first_close_xyz"]
                    else None,
                    seconds_saved=base["seconds"] - r["seconds"],
                )
            )
    assert len(rows) == 40
    write_table(OUT.parent / "single_command_pairs.csv", rows)
    return {
        k: dict(
            n=len(part),
            losses=sum(r["baseline_success"] and not r["pulse_success"] for r in part),
            gains=sum(r["pulse_success"] and not r["baseline_success"] for r in part),
            close_shift_mm=median(
                r["close_pose_shift_mm"] for r in part if r["close_pose_shift_mm"] is not None
            ),
        )
        for k in ("far", "near")
        if (part := [r for r in rows if r["site"] == k])
    }


def crossed_success_interval(policies, reference, scenes):
    """Paired exploratory percentile interval with both demo and seed resampling."""
    diff = np.array(
        [
            [int(policies[s, d]["success"]) - int(reference[s, d]["success"]) for d in scenes]
            for s in SEEDS
        ]
    )
    rng = np.random.default_rng(20261123)
    sampled_seeds = rng.integers(0, len(SEEDS), size=(5000, len(SEEDS), 1))
    sampled_scenes = rng.integers(0, len(scenes), size=(5000, 1, len(scenes)))
    estimates = 100 * diff[sampled_seeds, sampled_scenes].mean(axis=(1, 2))
    return np.quantile(estimates, [0.025, 0.975])


def summarize():
    diagnosis = diagnostics()
    design = read(OUT / "design.json")
    scenes = design["heldout"]
    n = len(scenes)
    ref = {
        k: {d: read(OUT / "reference" / f"{d}_{k}.json") for d in scenes}
        for k in ("fixed", "carry")
    }
    shared = []
    initial_tolerances = [snapshot("joint4", seed, BUDGETS[0])[1] for seed in SEEDS]
    nominal_violations = Counter()
    for demo in scenes:
        with np.load(OUT / "reference" / f"{demo}_fixed.npz") as f:
            rows = f["samples"]
            shared.append(rows)
        for tolerance in initial_tolerances:
            exceeded = bool(np.any(rows[:, -1] > tolerance[rows[:, -2].astype(int)]))
            nominal_violations[ref["fixed"][demo]["success"], exceeded] += 1
    shared = np.concatenate(shared)
    common_phi = phi(shared[:, :14])
    summary = []
    matched = []
    training = []
    per_seed = []
    by_scene = []
    for name in ("fixed", "carry"):
        episodes = list(ref[name].values())
        ok = sum(r["success"] for r in episodes)
        savings = [
            ref["fixed"][d]["seconds"] - ref[name][d]["seconds"]
            for d in scenes
            if ref["fixed"][d]["success"] and ref[name][d]["success"]
        ]
        summary.append(
            dict(
                method=name,
                budget=0,
                scenes=n,
                attempts=n,
                successes=ok,
                success_pct=100 * ok / n,
                delta_vs_fixed_pp=100 * (ok - sum(r["success"] for r in ref["fixed"].values())) / n,
                joint_fixed=len(savings),
                mean_saved_vs_fixed_s=mean(savings) if savings else None,
                seconds_per_success=rate(sum(r["seconds"] for r in episodes), ok),
                approach_fast=sum(r["accelerated"][0] for r in episodes),
                f_rmse_3d_m=None,
                f_rmse_common_fixed_m=None,
                SVR=None,
                D_SVR=None,
            )
        )
    for budget in BUDGETS:
        policies = {m: {} for m in METHODS}
        for method in METHODS:
            tr = Counter()
            tt = Counter()
            common_sse = 0.0
            secs = 0.0
            successes = 0
            savings = []
            faster = 0
            cases = 0
            for seed in SEEDS:
                history, limits, t = snapshot(method, seed, budget)
                model = Tracker(method, "eval", history, limits, t=t)
                common_sse += np.square(common_phi @ model.weights[0] - shared[:, 14:17]).sum()
                for i in range(1, budget + 1):
                    u = read(OUT / "training" / method / f"s{seed}_{i}.json")
                    tr.update(u["metrics"])
                    tr["successes"] += int(u["result"]["success"])
                    tr["episodes"] += 1
                episode_ok = loss = gain = 0
                for demo in scenes:
                    data = read(OUT / "evaluation" / method / f"s{seed}_b{budget}_d{demo}.json")
                    r = data["result"]
                    assert r["demo"] == demo
                    policies[method][seed, demo] = r
                    b = ref["fixed"][demo]
                    cases += 1
                    episode_ok += r["success"]
                    successes += r["success"]
                    secs += r["seconds"]
                    faster += r["accelerated"][0]
                    loss += b["success"] and not r["success"]
                    gain += r["success"] and not b["success"]
                    if b["success"] and r["success"]:
                        savings.append(b["seconds"] - r["seconds"])
                    tt.update(data["metrics"])
                lower = (
                    binomtest(gain, n, alternative="greater").proportion_ci(0.975).low
                    - binomtest(loss, n, alternative="less").proportion_ci(0.975).high
                )
                per_seed.append(
                    dict(
                        method=method,
                        budget=budget,
                        seed=seed,
                        scenes=n,
                        successes=episode_ok,
                        gains=gain,
                        losses=loss,
                        delta_pp=100 * (gain - loss) / n,
                        conservative_lower95_pp=100 * lower,
                    )
                )
            training.append(
                dict(
                    method=method,
                    budget=budget,
                    episodes=tr["episodes"],
                    task_success=tr["successes"],
                    plans=tr["plans"],
                    selected=tr["selected"],
                    fallback=tr["fallback"],
                    revoked=tr["revoked"],
                    query_windows=tr["query_windows"],
                    tracking_violations=tr["violations"],
                    delayed_tracking_violations=tr["delayed"],
                    tracking_svr=rate(tr["violations"], tr["query_windows"]),
                    tracking_d_svr=rate(tr["delayed"], tr["query_windows"]),
                )
            )
            summary.append(
                dict(
                    method=method,
                    budget=budget,
                    scenes=n,
                    attempts=cases,
                    successes=successes,
                    success_pct=100 * successes / cases,
                    delta_vs_fixed_pp=100 * successes / cases - summary[0]["success_pct"],
                    joint_fixed=len(savings),
                    mean_saved_vs_fixed_s=mean(savings) if savings else None,
                    seconds_per_success=rate(secs, successes),
                    approach_fast=faster,
                    f_rmse_3d_m=sqrt(tt["sse"] / tt["steps"]),
                    f_rmse_common_fixed_m=sqrt(common_sse / (len(shared) * len(SEEDS))),
                    SVR=rate(tt["violations"], tt["query_windows"]),
                    D_SVR=rate(tt["delayed"], tt["query_windows"]),
                )
            )
        for demo in scenes:
            row = dict(
                demo=demo,
                budget=budget,
                seeds=len(SEEDS),
                fixed_success=int(ref["fixed"][demo]["success"]),
                carry_success=int(ref["carry"][demo]["success"]),
            )
            for method in METHODS:
                row[method + "_successes"] = sum(
                    policies[method][s, demo]["success"] for s in SEEDS
                )
            by_scene.append(row)
        for method in METHODS:
            for other in ("fixed", "carry", *METHODS):
                if method == other:
                    continue
                gains = losses = 0
                saved = []
                for (seed, demo), r in policies[method].items():
                    b = ref[other][demo] if other in ref else policies[other][seed, demo]
                    gains += r["success"] and not b["success"]
                    losses += b["success"] and not r["success"]
                    if b["success"] and r["success"]:
                        saved.append(b["seconds"] - r["seconds"])
                base_map = (
                    {(s, d): ref[other][d] for s in SEEDS for d in scenes}
                    if other in ref
                    else policies[other]
                )
                low, high = crossed_success_interval(policies[method], base_map, scenes)
                matched.append(
                    dict(
                        method=method,
                        reference=other,
                        budget=budget,
                        task_scenes=n,
                        scene_seed_pairs=n * len(SEEDS),
                        success_delta_pp=100 * (gains - losses) / (n * len(SEEDS)),
                        exploratory_low95_pp=low,
                        exploratory_high95_pp=high,
                        gains=gains,
                        losses=losses,
                        both_success=len(saved),
                        mean_saved_s=mean(saved) if saved else None,
                    )
                )
    for name, data in [
        ("summary", summary),
        ("paired", matched),
        ("train_safety", training),
        ("by_seed", per_seed),
        ("by_scene", by_scene),
    ]:
        write_table(OUT / (name + ".csv"), data)
    labels = {
        "fixed": "고정 1배속",
        "carry": "운반만 1.25배",
        "joint4": "4-step 정보량",
        "random4": "4-step 무작위",
        "joint1": "1-step 정보량",
    }
    lines = [
        "# 서랍 접근 가속 실험 결과",
        "",
        "공통 장면 20개에서 서랍에서 물체를 꺼내 조리대에 놓는 공식 성공을 측정했다. 학습 정책은 같은 10개 시드를 사용한다.",
        "성공 1건당 시간은 실패한 시도를 포함한 총 시뮬레이션 시간에서 계산한다. 실제 장비의 초기화 시간은 포함하지 않는다.",
        "",
        "| 방법 | 추가 수집 에피소드 | 성공 | 1배속 대비 성공률 차이 | 공통 성공 시 평균 단축 | 성공 1건당 시간 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {labels[r['method']]} | {r['budget']} | {r['successes']}/{r['attempts']} | "
            f"{r['delta_vs_fixed_pp']:+.1f}%p | {r['mean_saved_vs_fixed_s']:.2f}초 | {r['seconds_per_success']:.2f}초 |"
        )
    lines.extend(
        [
            "",
            "## 같은 장면과 시드에서의 4단계 정보량 정책 비교",
            "",
            "양의 시간 차이는 두 정책이 모두 성공한 시도에서 4단계 정보량 정책이 더 빨랐다는 뜻이다. "
            "성공률 차이의 탐색적 95% 구간은 공통 장면과 학습 시드를 각각 복원 추출해 계산했다.",
            "",
            "| 수집 예산 | 비교 대상 | 성공률 차이 | 탐색적 95% 구간 | 추가 성공 / 잃은 성공 | 공통 성공 시 평균 단축 |",
            "|---:|---|---:|---|---:|---:|",
        ]
    )
    for pair in matched:
        if pair["method"] == "joint4" and pair["reference"] in ("carry", "random4", "joint1"):
            lines.append(
                f"| {pair['budget']} | {labels[pair['reference']]} | {pair['success_delta_pp']:+.1f}%p | "
                f"{pair['exploratory_low95_pp']:+.1f} ~ {pair['exploratory_high95_pp']:+.1f}%p | "
                f"{pair['gains']} / {pair['losses']} | {pair['mean_saved_s']:+.2f}초 |"
            )
    lines.extend(
        [
            "",
            "## 공통 경로에서의 전이 예측",
            "",
            "새 장면 20개의 동일한 1배속 접근 명령에서 다음 명령의 3차원 추적오차 변화량을 예측했다. "
            "세 축의 벡터 오차를 합한 RMSE이며 단위는 mm다.",
            "",
            "| 추가 수집 에피소드 | 4단계 정보량 | 4단계 무작위 | 1단계 정보량 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for budget in BUDGETS:
        rmse = {
            r["method"]: 1000 * r["f_rmse_common_fixed_m"] for r in summary if r["budget"] == budget
        }
        lines.append(
            f"| {budget} | {rmse['joint4']:.2f} | {rmse['random4']:.2f} | {rmse['joint1']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 명령 하나를 가속한 진단",
            "",
            "기존 20개 장면에서 접근 명령 하나만 1.25배로 바꾸고, 이후에는 1배속으로 실행했다. 조건마다 기준 시뮬레이터 상태와 일치하는지 확인했다.",
            "",
        ]
    )
    for k, name in [("far", "접근 중간"), ("near", "닫기 직전")]:
        v = diagnosis[k]
        lines.append(
            f"- {name} {v['n']}쌍에서 성공→실패 {v['losses']}회, 실패→성공 {v['gains']}회. "
            f"닫기 시점 상대 위치 변화의 중앙값은 {v['close_shift_mm']:.2f} mm였다."
        )
    lines.extend(
        [
            "",
            "## 데이터를 수집하는 동안의 안전",
            "",
            "| 방법 | 수집 예산 | 공식 성공 | 추적오차 SVR | 추적오차 D-SVR |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in training:
        lines.append(
            f"| {labels[r['method']]} | {r['budget']} | {r['task_success']}/{r['episodes']} | "
            f"{100 * r['tracking_svr']:.1f}% | {100 * r['tracking_d_svr']:.1f}% |"
        )
    active = next(r for r in training if r["method"] == "joint4" and r["budget"] == max(BUDGETS))
    lines.extend(
        [
            "",
            f"4단계 정보량 선택의 {active['budget']}회 수집 조건에서 {active['plans']:,}번 재계획했다. "
            f"허용되는 계획을 찾지 못해 1배속으로 복귀한 경우는 {active['fallback']:,}번"
            f"({100 * active['fallback'] / active['plans']:.1f}%)이었다.",
        ]
    )
    lines.extend(
        [
            "",
            "같은 고정 1배속으로 실행한 새 장면에 초기 시드별 허용 오차를 적용해 공식 결과와 비교했다. "
            "각 장면을 같은 궤적에 대해 10개의 허용 오차로 판정하므로 아래 분모는 장면과 시드의 조합 수다.",
            "",
        ]
    )
    for ok, label in ((True, "공식 성공"), (False, "공식 실패")):
        exceeded = nominal_violations[ok, True]
        total = exceeded + nominal_violations[ok, False]
        lines.append(
            f"- {label} {total}조합 중 {exceeded}조합에서 접근 도중 적어도 한 명령이 허용 오차를 넘었다."
        )
    lines.extend(
        [
            "",
            "시뮬레이터의 그리퍼–물체 상대 위치가 시연 상대 위치를 얼마나 벗어났는지로 국소 위반을 판정한다. 공식 성공은 별도로 관측한다. "
            "D-SVR은 관측한 네 명령 중 첫 명령이 허용 범위 안이었으나 뒤에 위반한 창의 비율이다.",
            "",
            "장면과 시드를 짝지어 다시 표집한 성공률 차이 구간은 [paired.csv](ablation/paired.csv)에, "
            "시드별 보수적 단측 하한은 [by_seed.csv](ablation/by_seed.csv)에 기록했다. "
            "고유 장면은 20개이므로 200번의 정책 평가를 모두 독립 장면으로 세지 않는다. "
            "[전체 실험 조건](PROTOCOL.md)",
        ]
    )
    (OUT.parent / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(diagnosis)
    for row in summary:
        print(row)


def watch():
    design = read(OUT / "design.json")
    while not (OUT / "complete.json").exists():
        available = list(OUT.glob("evaluation/*/*.json"))
        status = [
            f"저장된 학습 에피소드 {len(list(OUT.glob('training/*/*.json')))}/240, 평가 {len(available)}/1200."
        ]
        for budget in BUDGETS:
            paths = {
                (m, s, d): OUT / "evaluation" / m / f"s{s}_b{budget}_d{d}.json"
                for m in METHODS
                for s in SEEDS
                for d in design["heldout"]
            }
            scenes = [
                d
                for d in design["heldout"]
                if all(paths[m, s, d].exists() for m in METHODS for s in SEEDS)
            ]
            if not scenes:
                continue
            status.append(f"학습 {budget}회, 모든 시드·방법이 완료한 공통 장면 {len(scenes)}개.")
            for method in METHODS:
                runs = [read(paths[method, s, d])["result"] for s in SEEDS for d in scenes]
                ok = sum(r["success"] for r in runs)
                sec = sum(r["seconds"] for r in runs) / ok if ok else None
                duration = f"{sec:.2f}초" if sec is not None else "계산 불가"
                status.append(f"- {method} 성공 {ok}/{len(runs)}, 성공 1건당 {duration}")
        tmp = OUT / "progress.tmp"
        tmp.write_text("\n".join(status) + "\n")
        tmp.replace(OUT / "progress.txt")
        time.sleep(30)
    summarize()
    (OUT / "progress.txt").write_text(
        "학습 240회, 평가 1200회 완료. 최종 집계는 summary.csv에 저장했습니다.\n"
    )


if __name__ == "__main__":
    if "--watch" in sys.argv:
        watch()
    else:
        summarize()
