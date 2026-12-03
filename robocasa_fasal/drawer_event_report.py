"""Fit event-risk heads and score the precomputed matched drawer branches."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t

from . import drawer_ablation as old
from .drawer_event_g import OUT, SPEEDS, branch_path
from .drawer_gp import Tracker, phi, confidence_multiplier
from .drawer_pilot import OUT as PILOT, CONTROL_MS, PERIOD, plan_control_ticks, save
from .drawer_report import crossed_success_interval, read, write_table


HEADS = ("grasp_failure", "drawer_collision")
LIMIT = np.array([0.50, 0.25])
BOOTSTRAPS = 100


def forecast(context, speed, model):
    """Predict this speed plan from the pre-intervention state, without branch outcomes."""
    model.ref = np.asarray(context["ref"])
    model.close, model.length = context["close"], context["length"]
    pos, end = context["pos"], context["close"]
    edges = context.get("approach_ends")
    err = np.asarray(context["xyz"]) - model.target(pos)
    vel = np.asarray(context["velocity"])
    previous = 1.0
    radius = 0.0
    slacks, peaks, low_peaks, high_peaks = [], [], [], []
    total_ticks = 0
    for ticks in context["ticks"]:
        if pos >= end:
            break
        boundary = end
        if edges is not None:
            # A change of base/gripper mode may shorten a command in the full approach.
            boundary = next(edge for edge in edges if edge > pos)
            ticks = plan_control_ticks(context["tick"] + total_ticks, PERIOD, 1)[0]
        hold = min(ticks, int(np.ceil((boundary - pos) / speed - 1e-10)))
        after = min(boundary, round((pos + speed * hold) * 100) / 100)
        z = phi(model.x(pos, err, vel, hold, speed, previous))
        sd_f, sd_g = (np.sqrt(max(0.0, z @ cov @ z)) for cov in model.covs)
        mean_g = (z @ model.weights[1]).item()
        slack = model.tolerance(after) - np.linalg.norm(err) + mean_g - model.width * sd_g - radius
        slacks.append(float(slack))
        change = z @ model.weights[0]
        radius += model.width * np.sqrt(3) * sd_f
        err = err + change
        size = np.linalg.norm(err)
        peaks.append(size)
        low_peaks.append(max(0.0, size - radius))
        high_peaks.append(size + radius)
        vel = (model.target(after) - model.target(pos) + change) / (hold * CONTROL_MS / 1000)
        pos, previous = after, speed
        total_ticks += hold
    # Measured geometry only at decision time. Future positions enter via frozen f.
    r = np.asarray(context["relative_grip"]) / 0.08
    vx = np.linalg.norm(context["velocity"]) / 0.3
    clearance = min(context["walls"]) / 0.07
    h = context["height"] / 0.08
    a = (speed - 1.0) / 0.25
    common = [
        1.0,
        *r,
        vx,
        clearance,
        h,
        context["grip_axis"][2],
        a,
        a * np.linalg.norm(r),
        a * clearance,
        a * vx,
    ]
    features = np.array(
        [common + [peak / 0.025] for peak in (max(peaks), max(low_peaks), max(high_peaks))]
    )
    cost = total_ticks + (end - pos) / max(SPEEDS)
    if edges is not None:
        # Exact scheduled time to close at constant speed, including discrete mode boundaries.
        lengths = np.diff([context["pos"], *edges])
        cost = int(np.ceil(lengths / speed - 1e-10).sum())
    return dict(x=np.clip(features, -4, 4), slack=min(slacks), peak=max(peaks), cost=cost)


def logistic_fit(x, y, weights):
    """Ridge-logistic MAP, with one half-positive and half-negative intercept observation."""

    def objective(w):
        score = x @ w
        loss = weights @ (np.logaddexp(0, score) - y * score)
        gradient = x.T @ (weights * (expit(score) - y))
        loss += 0.5 * (w[1:] @ w[1:]) + np.logaddexp(0, w[0]) - 0.5 * w[0]
        gradient[1:] += w[1:]
        gradient[0] += expit(w[0]) - 0.5
        return loss, gradient

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "maxiter": 150},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def target(branch, head):
    labels = branch["labels"]
    if head == "drawer_collision":
        return int(labels["collision"])
    if labels["stable"] is None:
        return None
    return int(not labels["stable"])


def fit_heads(fit_ids, contexts, data, seed):
    models = {}
    for head in HEADS:
        x, y, groups, weights = [], [], [], []
        for group, d in enumerate(fit_ids):
            valid = [i for i in range(len(SPEEDS)) if target(data[d, i], head) is not None]
            for i in valid:
                x.append(contexts[d, i]["x"][0])
                y.append(target(data[d, i], head))
                weights.append(1 / len(valid))
                groups.append(group)
        if not x:
            raise RuntimeError("No resolved training labels for " + head)
        x, y, weights, groups = map(np.asarray, (x, y, weights, groups))
        rng = np.random.default_rng(seed)
        fits = []
        for _ in range(BOOTSTRAPS):
            counts = np.bincount(
                rng.integers(len(fit_ids), size=len(fit_ids)), minlength=len(fit_ids)
            )
            fits.append(logistic_fit(x, y, weights * counts[groups]))
        models[head] = dict(
            w=logistic_fit(x, y, weights),
            bootstrap=np.stack(fits),
            count=len(y),
            events=int(y.sum()),
            prior=(weights @ y + 0.5) / (weights.sum() + 1.0),
        )
    return models


def calibrate(cal_ids, contexts, data, models):
    offsets = {}
    for head in HEADS:
        residuals = []
        for d in cal_ids:
            pred = [expit(contexts[d, i]["x"][0] @ models[head]["w"]) for i in range(len(SPEEDS))]
            y = [target(data[d, i], head) for i in range(len(SPEEDS))]
            # Bound assumes ambiguous grasps could all have failed.
            residuals.append(np.mean([1 if v is None else v for v in y]) - np.mean(pred))
        hi = np.mean(residuals) + student_t.ppf(0.90, len(residuals) - 1) * np.std(
            residuals, ddof=1
        ) / np.sqrt(len(residuals))
        offsets[head] = float(max(0, hi))
    return offsets


def risks(context, models, offsets):
    point, upper = [], []
    for head in HEADS:
        x = context["x"]
        w = models[head]["w"]
        point.append(float(expit(x[0] @ w)))
        # Worst of nominal and two f-error endpoints; probabilities stay dimensionless.
        draws = expit(x @ models[head]["bootstrap"].T).max(axis=0)
        upper.append(
            float(min(1.0, max(expit(x @ w).max(), np.quantile(draws, 0.9)) + offsets[head]))
        )
    return point, upper


def choose(allowed, cost):
    ids = np.flatnonzero(allowed)
    return (int(ids[np.argmin(np.asarray(cost)[ids])]), False) if len(ids) else (0, True)


def record_choice(branch, budget, seed, d, policy, index, fallback):
    label = branch["labels"]
    return dict(
        budget=budget,
        seed=seed,
        demo=d,
        policy=policy,
        speed=SPEEDS[index],
        fallback=fallback,
        success=int(branch["official_success"]),
        seconds=branch["seconds"],
        collision=int(label["collision"]),
        peak_N=label["peak_normal_N"],
        stable=label["stable"],
        finger=label["finger"],
        follows=label["follows"],
    )


def rank_evidence(pair_rows):
    """Weight scenes equally within each endpoint; all distinct speed pairs from the same state."""
    result = []
    for b in (4, 8):
        for head in HEADS:
            for close_tracking in (False, True):
                part = [
                    r
                    for r in pair_rows
                    if r["budget"] == b
                    and r["head"] == head
                    and (not close_tracking or r["peak_difference_mm"] <= 2.0)
                ]
                scores = defaultdict(list)
                for r in part:
                    scores[r["demo"]].append([r["new_concordance"], r["old_concordance"]])
                means = np.array([np.mean(v, axis=0) for v in scores.values()])
                result.append(
                    dict(
                        budget=b,
                        head=head,
                        similar_f_peak_within_2mm=close_tracking,
                        distinct_scenes=len(scores),
                        discordant_scene_seed_speed_pairs=len(part),
                        event_g_concordance=float(means[:, 0].mean()) if len(means) else None,
                        tracking_g_concordance=float(means[:, 1].mean()) if len(means) else None,
                    )
                )
    return result


def concordance(difference):
    return 0.5 if abs(difference) < 1e-10 else float(difference > 0)


def evaluate(protocol):
    scenes = protocol["heldout"]
    cal = protocol["calibration"]
    fitset = {d for split in protocol["fit"].values() for ids in split.values() for d in ids}
    data = {
        (d, i): read(branch_path(d, i))
        for d in list(fitset) + cal + scenes
        for i in range(len(SPEEDS))
    }
    for d in scenes:
        nominal = data[d, 0]
        recorded = read(old.source(d, "carry", "json"))
        if (nominal["official_success"], nominal["seconds"]) != (
            recorded["success"],
            recorded["seconds"],
        ):
            raise ValueError(f"Nominal branch disagrees with existing carry reference on demo {d}")
    selections, scores, matched, model_info = [], [], [], []
    saved_models = OUT / "models"
    saved_models.mkdir(exist_ok=True)
    for budget in protocol["budgets"]:
        for seed in protocol["seeds"]:
            fit = protocol["fit"][str(seed)]
            train = fit["initial"] + fit["additional"][:budget]
            history, limits, t = old.snapshot("joint8", seed, budget, PILOT / "fasal_horizons")
            f = Tracker("joint8", "eval", history, limits, t=t)
            f.width = confidence_multiplier(t, 0.05)
            # Only nominal prefix data are passed into the predictor.
            contexts = {
                (d, i): forecast(data[d, 0]["context"], speed, f)
                for d in train + cal + scenes
                for i, speed in enumerate(SPEEDS)
            }
            models = fit_heads(train, contexts, data, seed)
            offsets = calibrate(cal, contexts, data, models)
            coeff = {}
            for h in HEADS:
                model_info.append(
                    dict(
                        seed=seed,
                        budget=budget,
                        head=h,
                        train_scenes=len(train),
                        resolved_rows=models[h]["count"],
                        events=models[h]["events"],
                        calibration_offset=offsets[h],
                    )
                )
                coeff[h + "_w"] = models[h]["w"]
                coeff[h + "_bootstrap"] = models[h]["bootstrap"]
                coeff[h + "_offset"] = offsets[h]
            dest = saved_models / f"s{seed}_b{budget}.npz"
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **coeff)
            tmp.replace(dest)
            for d in scenes:
                c = [contexts[d, i] for i in range(len(SPEEDS))]
                risk = [risks(v, models, offsets) for v in c]
                point = np.array([v[0] for v in risk])
                upper = np.array([v[1] for v in risk])
                cost = [v["cost"] for v in c]
                old_scores = [-v["slack"] for v in c]
                policies = {
                    "tracking_g": choose(np.asarray(old_scores) <= 0, cost),
                    "event_g": choose((upper <= LIMIT).all(axis=1), cost),
                    "nominal": (0, False),
                }
                for name, (index, fb) in policies.items():
                    selections.append(
                        record_choice(data[d, index], budget, seed, d, name, index, fb)
                    )
                for j, h in enumerate(HEADS):
                    for i, speed in enumerate(SPEEDS):
                        scores.append(
                            dict(
                                budget=budget,
                                seed=seed,
                                demo=d,
                                speed=speed,
                                head=h,
                                observed_risk=target(data[d, i], h),
                                event_g_risk=point[i, j],
                                event_g_upper=upper[i, j],
                                tracking_g_risk_score_mm=1000 * old_scores[i],
                                fit_prevalence=models[h]["prior"],
                                predicted_f_peak_mm=1000 * c[i]["peak"],
                            )
                        )
                    for u, v in combinations(range(len(SPEEDS)), 2):
                        yu, yv = target(data[d, u], h), target(data[d, v], h)
                        if yu is None or yv is None or yu == yv:
                            continue
                        sign = yv - yu
                        matched.append(
                            dict(
                                budget=budget,
                                seed=seed,
                                demo=d,
                                head=h,
                                slower=SPEEDS[u],
                                faster=SPEEDS[v],
                                peak_difference_mm=1000 * abs(c[u]["peak"] - c[v]["peak"]),
                                new_concordance=concordance(sign * (point[v, j] - point[u, j])),
                                old_concordance=concordance(sign * (old_scores[v] - old_scores[u])),
                            )
                        )
    write_table(OUT / "model_audit.csv", model_info)
    write_table(OUT / "heldout_predictions.csv", scores)
    write_table(OUT / "policy_choices.csv", selections)
    if matched:
        write_table(OUT / "discordant_pairs.csv", matched)
    ranking = rank_evidence(matched)
    write_table(OUT / "within_state_ranking.csv", ranking)
    write_results(selections, scores, ranking, data, protocol)


def write_results(selections, scores, ranking, data, protocol):
    scenes = protocol["heldout"]
    summary = []
    for budget in protocol["budgets"]:
        base = {
            (r["seed"], r["demo"]): r
            for r in selections
            if r["budget"] == budget and r["policy"] == "tracking_g"
        }
        for policy in ("nominal", "tracking_g", "event_g"):
            selected = [r for r in selections if r["budget"] == budget and r["policy"] == policy]
            picks = {(r["seed"], r["demo"]): r for r in selected}
            ok = sum(r["success"] for r in selected)
            delta = np.mean([picks[k]["success"] - base[k]["success"] for k in base]) * 100
            low, high = crossed_success_interval(picks, base, scenes)
            summary.append(
                dict(
                    budget=budget,
                    policy=policy,
                    attempts=len(selected),
                    successes=ok,
                    success_pct=100 * ok / len(selected),
                    seconds_per_success=sum(r["seconds"] for r in selected) / ok if ok else None,
                    collisions=sum(r["collision"] for r in selected),
                    stable=sum(r["stable"] is True for r in selected),
                    grasp_failed=sum(r["stable"] is False for r in selected),
                    ambiguous=sum(r["stable"] is None for r in selected),
                    faster_selections=sum(r["speed"] > 1 for r in selected),
                    fallbacks=sum(r["fallback"] for r in selected),
                    success_delta_vs_tracking_pp=delta,
                    exploratory_low95_pp=low,
                    exploratory_high95_pp=high,
                )
            )
    write_table(OUT / "summary.csv", summary)
    quality = []
    for budget in protocol["budgets"]:
        for h in HEADS:
            rows = [
                r
                for r in scores
                if r["budget"] == budget and r["head"] == h and r["observed_risk"] is not None
            ]
            i = HEADS.index(h)
            allow = [r for r in rows if r["event_g_upper"] <= LIMIT[i]]
            quality.append(
                dict(
                    budget=budget,
                    head=h,
                    resolved=len(rows),
                    positive=sum(r["observed_risk"] for r in rows),
                    brier_event=np.mean(
                        [(r["event_g_risk"] - r["observed_risk"]) ** 2 for r in rows]
                    )
                    if rows
                    else None,
                    brier_prevalence=np.mean(
                        [(r["fit_prevalence"] - r["observed_risk"]) ** 2 for r in rows]
                    )
                    if rows
                    else None,
                    admitted=len(allow),
                    admitted_events=sum(r["observed_risk"] for r in allow),
                )
            )
    write_table(OUT / "prediction_quality.csv", quality)
    label_audit = []
    for (demo, index), branch in data.items():
        split = (
            "test"
            if demo in scenes
            else "calibration"
            if demo in protocol["calibration"]
            else "fit"
        )
        lab = branch["labels"]
        label_audit.append(
            dict(
                split=split,
                demo=demo,
                speed=SPEEDS[index],
                official_success=branch["official_success"],
                legacy_grasped=branch["legacy_grasped"],
                finger=lab["finger"],
                co_motion=lab["follows"],
                stable=lab["stable"],
                close_samples=len(branch["trace"]),
                collision=lab["collision"],
                peak_normal_N=lab["peak_normal_N"],
                first_pair=" / ".join(lab["first_pair"] or []),
            )
        )
    write_table(OUT / "label_audit.csv", label_audit)
    test = [data[d, i] for d in scenes for i in range(len(SPEEDS))]
    labels = [r["labels"] for r in test]
    force_ranges = []
    success_changes = 0
    for d in scenes:
        branches = [data[d, i] for i in range(len(SPEEDS))]
        success_changes += len({r["official_success"] for r in branches}) > 1
        force_ranges.append(np.ptp([r["labels"]["peak_normal_N"] for r in branches]))
    lines = [
        "# 서랍 접근 파지·충돌 g 실험",
        "",
        "m=8의 닫기 직전 한 번의 결정에서 속도 1.00, 1.05, 1.10, 1.25배를 비교했다. "
        "각 장면에서 동일한 물리 상태로 분기해 네 후보를 실제로 실행했다. "
        "접근의 나머지 구간은 1배속, 운반은 기존과 같이 1.25배다. "
        "두 정책은 같은 시드의 기존 전이 모델 f, 시작 상태, 후보, 예상 소요 시간 기준을 사용했다. "
        "기존 g도 이 한 번의 결정과 동일 후보로 다시 평가했다.",
        "",
        "새 모델은 시드별 초기 8개와 추가 4개 또는 8개 장면 각각의 네 분기를 사용했다. "
        "분기 없는 기존 학습과 물리 시도 수가 다르다. 독립된 20개 장면으로 위험 보정을 하고 "
        "이전에 사용한 평가 장면 20개에서 정책을 비교했다. 각 시드가 같은 물리 분기 결과를 공유한다.",
        "",
        "| 추가 학습 장면 | 정책 | 공식 성공 | 성공 1건당 시간 | 서랍 접촉 | 안정 파지 / 실패 / 판정보류 | 가속 선택 | 빈 후보로 1배속 복귀 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(event_g="파지·충돌 g", tracking_g="기존 추적 g", nominal="접근 1배속")
    for r in summary:
        duration = (
            f"{r['seconds_per_success']:.2f}초"
            if r["seconds_per_success"] is not None
            else "계산 불가"
        )
        lines.append(
            f"| {r['budget']} | {names[r['policy']]} | {r['successes']}/{r['attempts']} | {duration} | "
            f"{r['collisions']} | {r['stable']} / {r['grasp_failed']} / {r['ambiguous']} | "
            f"{r['faster_selections']} | {r['fallbacks']} |"
        )
    lines.extend(
        [
            "",
            "시간은 실패한 시도를 포함한다. 서랍 접촉은 개입 중 손·팔과 해당 서랍 사이에 양의 법선력이 발생한 시도 수다. "
            "안정 파지는 닫기 후 초기 인출 구간에서 손가락 접촉과 물체 동반 이동이 함께 관측된 경우다. "
            "둘이 불일치하는 기록은 파지 회귀 학습에서 제외하고 위험 보정에서는 잠재적 실패로 취급했다.",
            "",
            f"평가의 고유 물리 분기 {len(test)}개에서 접촉 {sum(v['collision'] for v in labels)}개, "
            f"안정 파지 {sum(v['stable'] is True for v in labels)}개, 판정보류 {sum(v['stable'] is None for v in labels)}개였다. "
            f"접촉만 관측한 분기는 {sum(v['finger'] and not v['follows'] for v in labels)}개, "
            f"동반 이동만 관측한 분기는 {sum(v['follows'] and not v['finger'] for v in labels)}개였다. "
            "1배속 복귀 시에도 서랍 접촉이 생길 수 있다.",
            "",
            "| 데이터 | 목표 | 결과가 달라진 고유 장면 | 새 g 순위 일치율 | 기존 g 순위 일치율 |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for r in ranking:
        if r["similar_f_peak_within_2mm"]:
            continue

        def pct(value):
            return "산출 불가" if value is None else f"{100 * value:.1f}%"

        lines.append(
            f"| {r['budget']} | {r['head']} | {r['distinct_scenes']} | {pct(r['event_g_concordance'])} | {pct(r['tracking_g_concordance'])} |"
        )
    lines.extend(
        [
            "",
            f"평가 장면 {len(scenes)}개 중 속도 선택에 따라 공식 성공 여부가 바뀐 장면은 {success_changes}개였다. "
            f"네 속도 사이의 최대 법선력 범위는 장면별 중앙값 {np.median(force_ranges):.1f} N이었다. "
            "이 수치는 접촉 강도의 사후 진단이다.",
            "",
            "| 학습 장면 추가 | 예측 목표 | 새 g Brier 점수 | 학습 사건 빈도만 사용한 점수 |",
            "|---:|---|---:|---:|",
        ]
    )
    for q in quality:
        if q["brier_event"] is not None:
            lines.append(
                f"| {q['budget']} | {q['head']} | {q['brier_event']:.3f} | {q['brier_prevalence']:.3f} |"
            )
    lines.extend(
        [
            "",
            "Brier 점수는 예측 확률과 관측값 사이의 평균제곱오차로 낮을수록 좋다. 파지 판정보류는 점수에서 제외했다. "
            "확률 예측력과 실제로 속도를 골라 얻는 효과를 구분해 평가했다.",
            "",
            "순위 비교는 같은 장면에서 실제 결과가 달라진 속도 쌍에 한해 장면별 평균을 냈다. 동점은 0.5점이다. "
            "기존 g의 위험 순위 점수는 계획에서의 최소 추적 여유에 음수를 취한 값이다. "
            "새 g는 물리 사건별 확률을 출력한다. 후보 승인 시에는 부트스트랩의 90백분위, 별도 장면의 보정량, "
            "f의 예측 오차 반경에 따른 입력 변동을 확률 공간에서 합산·평가했다. 이는 경험적 선별 규칙이다.",
            "",
            "[실험 설계](design.json) · [정책 집계와 탐색적 95% 구간](summary.csv) · "
            "[파지·충돌 확률 검증](prediction_quality.csv) · [같은 상태의 속도 순위 및 추적 오차가 유사한 쌍](within_state_ranking.csv) · "
            "[접촉·파지 라벨 감사](label_audit.csv) · [실제 분기 기록](branches) · [모델별 상태·속도 예측](heldout_predictions.csv)",
        ]
    )
    report = OUT / "RESULTS.md"
    tmp = report.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(report)
    save(
        OUT / "complete.json",
        dict(
            **read(OUT / "collection_complete.json"),
            heldout_scenes=len(scenes),
            heldout_branches=len(test),
            selections=len(selections),
            models=len(protocol["budgets"]) * len(protocol["seeds"]) * len(HEADS),
        ),
    )
    print("evaluation and report complete", flush=True)


if __name__ == "__main__":
    evaluate(read(OUT / "design.json"))
