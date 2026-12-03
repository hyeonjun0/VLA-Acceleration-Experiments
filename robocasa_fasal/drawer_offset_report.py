"""Audit matched placements and compare parent-balanced training with the original g."""

import csv
from collections import Counter, defaultdict

import numpy as np

from .drawer_event_report import forecast
from .drawer_gain_report import (
    geometry,
    highest_gain,
    load_scenes,
    nominal_record,
    pooled_tracker,
    scaled_inputs,
)
from .drawer_offset_sweep import OUT, PREVIOUS
from .drawer_pilot import SPEEDS, save
from .drawer_report import read, write_table


def read_offsets(protocol, original):
    rows, variants = [], []
    for folder in sorted((OUT / "branches").glob("d*/x*")):
        branches = [read(f) for f in sorted(folder.glob("speed*.json"))]
        first = branches[0]
        p, parent = first["placement"], first["demo"]
        if parent not in protocol["train"] or any(
            r["demo"] != parent or r["placement"] != p for r in branches
        ):
            raise ValueError(f"Unmatched placement in {folder}")
        if [r["speed"] for r in branches] != list(SPEEDS):
            raise ValueError(f"Incomplete four-speed sample in {folder}")
        zero = p["dx_mm"] == p["dy_mm"] == 0
        row = dict(
            parent=parent,
            dx_mm=p["dx_mm"],
            dy_mm=p["dy_mm"],
            zero=zero,
            valid=p["valid"],
            actual_dx_mm=p["local_actual_mm"][0],
            actual_dy_mm=p["local_actual_mm"][1],
            actual_dz_mm=p["local_actual_mm"][2],
            xy_error_mm=p["xy_error_mm"],
            linear_mps=p["linear_mps"],
            angular_radps=p["angular_radps"],
            contact=p["contact"],
            inside_xy=p["inside_xy"],
            sha256=None,
            **{f"y{s:.2f}": None for s in SPEEDS},
            rescue105=None,
            loss105=None,
        )
        rows.append(row)
        if not p["valid"]:
            continue
        c = first["context"]
        if any(r["context"] != c for r in branches) or c["pos"] != 0:
            raise ValueError(f"Branches start from distinct states: {folder}")
        y = np.array([int(r["official_success"]) for r in branches])
        row.update(
            sha256=c["sha256"],
            rescue105=int(y[1] > y[0]),
            loss105=int(y[0] > y[1]),
            **{f"y{s:.2f}": int(win) for s, win in zip(SPEEDS, y)},
        )
        if not zero:
            c = dict(c, ref=original[parent]["context"]["ref"])
            variants.append(
                dict(
                    parent=parent,
                    key=folder.name,
                    context=c,
                    geom=geometry(c),
                    y=y,
                    seconds=[r["seconds"] for r in branches],
                    closing_ticks=[r["closing_tick"] - c["tick"] for r in branches],
                )
            )
    return rows, variants


def fit_heads(x, g, y, parent, base):
    # Keep total parent weight at one. Half goes to the unmodified scene and
    # half is divided among its variants to keep the original test distribution represented.
    counts = Counter(parent)
    weight = np.array(
        [
            1 if counts[d] == 1 else (0.5 if initial else 0.5 / (counts[d] - 1))
            for d, initial in zip(parent, base)
        ]
    )
    for d in counts:
        if not np.isclose(weight[parent == d].sum(), 1.0):
            raise ValueError(f"Wrong parent weight for {d}")
    center = np.average(g, axis=0, weights=weight)
    scale = np.sqrt(np.average((g - center) ** 2, axis=0, weights=weight))
    scale[scale < 1e-8] = 1
    features = scaled_inputs(x, g, center, scale, "paired_path")
    heads = []
    for i in range(1, len(SPEEDS)):
        slopes, delta = features[:, i, 1:], y[:, i] - y[:, 0]
        mx, my = np.average(slopes, axis=0, weights=weight), np.average(delta, weights=weight)
        centered = slopes - mx
        wt = centered.T * weight
        w = np.linalg.solve(wt @ centered + np.eye(centered.shape[1]), wt @ (delta - my))
        heads.append(np.r_[my - mx @ w, w])
    return center, scale, np.stack(heads)


def comparison(label, tracker, records, train, test, choices):
    parents = np.array([r["parent"] for r in records])
    base = np.array([r["key"] == "original" for r in records])
    idx_train, idx_test = np.isin(parents, train), np.isin(parents, test)
    if np.any(idx_train & idx_test):
        raise ValueError("Training and evaluation have a common original parent")
    g = np.stack([r["geom"] for r in records])
    y = np.stack([r["y"] for r in records])
    features, costs = [], []
    for r in records:
        plans = [forecast(r["context"], s, tracker) for s in SPEEDS]
        cost = [p["cost"] for p in plans]
        if cost != r["closing_ticks"]:
            raise ValueError(f"Unexpected speed plan duration in parent {r['parent']}")
        costs.append(cost)
        features.append([p["x"][0] for p in plans])
    x = np.array(features)
    gain_sets = {}
    for method, mask in [("original_g", idx_train & base), ("augmented_g", idx_train)]:
        center, scale, heads = fit_heads(x[mask], g[mask], y[mask], parents[mask], base[mask])
        xe = scaled_inputs(x[idx_test], g[idx_test], center, scale, "paired_path")
        gain_sets[method] = np.column_stack(
            [np.zeros(idx_test.sum()), np.einsum("nsf,sf->ns", xe[:, 1:], heads)]
        )
        save(
            OUT / "models" / f"{label}_{method}.json",
            dict(
                parent_train=train,
                parent_test=test,
                n_train=int(mask.sum()),
                geometry_mean=center.tolist(),
                geometry_sd=scale.tolist(),
                weights=heads.tolist(),
            ),
        )
    for j, idx in enumerate(np.flatnonzero(idx_test)):
        r = records[idx]
        split = r.get("split", "offset_group_cv")
        if label.startswith("fold"):
            split = "original_group_cv" if base[idx] else "offset_group_cv"
        picks = {f"fixed_{s:.2f}": i for i, s in enumerate(SPEEDS)}
        for method, gains in gain_sets.items():
            picks[method] = highest_gain(gains[j], costs[idx])
            picks[method + "_two_speeds"] = highest_gain(gains[j, :2], costs[idx][:2])
        for method, i in picks.items():
            ok, nominal = int(y[idx, i]), int(y[idx, 0])
            choices.append(
                dict(
                    split=split,
                    fold=label,
                    parent=r["parent"],
                    variant=r["key"],
                    policy=method,
                    speed=SPEEDS[i],
                    success=ok,
                    nominal=nominal,
                    seconds=r["seconds"][i],
                    rescue=int(ok > nominal),
                    loss=int(ok < nominal),
                )
            )


def summarize(choices):
    groups = defaultdict(list)
    for row in choices:
        groups[row["split"], row["policy"]].append(row)
    totals = []
    for (split, policy), rows in groups.items():
        ok = sum(r["success"] for r in rows)
        by_parent = defaultdict(list)
        for r in rows:
            by_parent[r["parent"]].append(r)
        parent_success = [np.mean([r["success"] for r in v]) for v in by_parent.values()]
        parent_delta = [
            np.mean([r["success"] - r["nominal"] for r in v]) for v in by_parent.values()
        ]
        rng = np.random.default_rng(20261123)
        ci = 100 * np.quantile(
            rng.choice(parent_delta, (5000, len(parent_delta))).mean(axis=1), [0.025, 0.975]
        )
        totals.append(
            dict(
                split=split,
                policy=policy,
                parents=len(by_parent),
                cases=len(rows),
                successes=ok,
                success_pct=100 * ok / len(rows),
                parent_mean_success_pct=100 * np.mean(parent_success),
                parent_delta_vs_nominal_pp=100 * np.mean(parent_delta),
                low95_pp=ci[0],
                high95_pp=ci[1],
                rescues=sum(r["rescue"] for r in rows),
                losses=sum(r["loss"] for r in rows),
                seconds_per_success=sum(r["seconds"] for r in rows) / ok if ok else None,
            )
        )
    return totals


def evaluate(protocol):
    historical = read(PREVIOUS / "design.json")
    original = load_scenes(historical)
    rows, variants = read_offsets(protocol, original)
    write_table(OUT / "placements.csv", rows)
    shams = {r["parent"]: r for r in rows if r["zero"] and r["valid"]}
    parents = []
    for d in protocol["train"]:
        obs = [r for r in rows if r["parent"] == d and r["valid"] and not r["zero"]]
        y = original[d]["y"]
        parents.append(
            dict(
                parent=d,
                base_1=int(y[0]),
                base_105=int(y[1]),
                base_rescue=bool(y[1] > y[0]),
                sham_1=shams[d]["y1.00"] if d in shams else None,
                sham_105=shams[d]["y1.05"] if d in shams else None,
                sham_rescue=shams[d]["rescue105"] if d in shams else None,
                variants=len(obs),
                rescues=sum(r["rescue105"] for r in obs),
                losses=sum(r["loss105"] for r in obs),
            )
        )
    write_table(OUT / "parents.csv", parents)
    by_offset = []
    for radius in sorted({round(float(np.hypot(r["dx_mm"], r["dy_mm"])), 3) for r in rows}):
        at_radius = [r for r in rows if round(float(np.hypot(r["dx_mm"], r["dy_mm"])), 3) == radius]
        usable = [r for r in at_radius if r["valid"]]
        recovered = {r["parent"] for r in usable if r["rescue105"]}
        new = [
            p["parent"]
            for p in parents
            if p["parent"] in recovered and not p["base_rescue"] and p["sham_rescue"] == 0
        ]
        by_offset.append(
            dict(
                radius_mm=radius,
                attempted=len(at_radius),
                valid=len(usable),
                parents_attempted=len({r["parent"] for r in at_radius}),
                parents_valid=len({r["parent"] for r in usable}),
                rescued_positions=sum(r["rescue105"] for r in usable),
                lost_positions=sum(r["loss105"] for r in usable),
                rescued_parents=len(recovered),
                new_parents_vs_original_and_sham=len(new),
                new_parent_ids=" ".join(map(str, new)),
            )
        )
    write_table(OUT / "by_offset.csv", by_offset)
    group = {d: dict(original[d], parent=d, key="original") for d in original}
    training = [group[d] for d in protocol["train"]] + variants
    nominal = {}
    for d in historical["fit"]:
        path = nominal_record(d)
        with np.load(path) as f:
            nominal[d] = f["samples"], read(path.with_suffix(".json"))["success"]
    choices = []
    folds = np.array_split(np.random.default_rng(20261123).permutation(protocol["train"]), 5)
    for i, held in enumerate(folds):
        test = list(map(int, held))
        train = [d for d in protocol["train"] if d not in test]
        tracker = pooled_tracker([d for d in historical["fit"] if d not in test], nominal)
        comparison(f"fold{i}", tracker, training, train, test, choices)
    tracker = pooled_tracker(historical["fit"], nominal)
    comparison(
        "frozen_test",
        tracker,
        training + [group[d] for d in protocol["test"]],
        protocol["train"],
        protocol["test"],
        choices,
    )
    totals = summarize(choices)
    write_table(OUT / "choices.csv", choices)
    write_table(OUT / "summary.csv", totals)
    with (PREVIOUS / "choices.csv").open() as stream:
        expected = {
            int(r["demo"]): float(r["speed"])
            for r in csv.DictReader(stream)
            if r["regime"] == "pooled63" and r["policy"] == "paired_path"
        }
    observed = {
        r["parent"]: r["speed"]
        for r in choices
        if r["fold"] == "frozen_test" and r["policy"] == "original_g"
    }
    if observed != expected:
        raise ValueError("Unaugmented baseline differs from archived four-speed decisions")
    write_report(rows, parents, totals, by_offset)


def write_report(rows, parents, totals, by_offset):
    good = [r for r in rows if not r["zero"] and r["valid"]]
    rescue = [r for r in good if r["rescue105"]]
    new = [r for r in parents if r["rescues"] and not r["base_rescue"]]
    strict = [r for r in new if r["sham_rescue"] == 0]
    loss = sum(r["loss105"] for r in good)
    zeros = [r for r in parents if r["sham_1"] is not None]
    sham_changes = sum((r["sham_1"], r["sham_105"]) != (r["base_1"], r["base_105"]) for r in zeros)
    invalid = sum(not r["valid"] and not r["zero"] for r in rows)
    pilot = read(OUT / "pilot.json")
    lines = [
        "# 서랍 물체 위치 변형 실험",
        "",
        f"학습 원본 {sum(r['variants'] > 0 for r in parents)}개에서 유효한 비영점 위치 {len(good)}개를 네 속도로 비교했다. "
        f"1.00배 실패·1.05배 성공은 {len(rescue)}개, 그 반대는 {loss}개였다. "
        f"결과가 달라진 원본은 회복 기준 {len(set(r['parent'] for r in rescue))}개다.",
        "",
        f"원본에서 회복 사례가 없었는데 새 위치에서 생긴 원본은 {len(new)}개다. "
        f"같은 안정화만 적용한 0 mm 대조군에서도 회복이 없었던 원본은 이 중 {len(strict)}개다. "
        f"해당 원본 번호는 {', '.join(str(r['parent']) for r in strict) or '없음'}이다.",
        "",
        f"첫 5 mm 파일럿에서 성패가 갈린 위치는 {pilot['recoveries'] + pilot['losses']}/{pilot['valid_pairs']}개였다. "
        f"검사한 비영점 위치 중 유효성 검사를 통과하지 못한 위치는 {invalid}개다. "
        f"안정화만 한 0 mm 대조군 {len(zeros)}개 중 {sham_changes}개에서 1.00·1.05배 성패 조합이 원본과 달라졌다. "
        f"유효한 위치 및 대조군에서 작업 전체를 실행한 횟수는 {4 * (len(good) + len(zeros))}회다.",
        "",
        "| 이동 거리 | 원본 수 (시도) | 유효 위치 / 시도 위치 | 1.05배로 되찾음 | 1.05배로 잃음 | 새 회복 원본 수 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for group in by_offset:
        lines.append(
            f"| {group['radius_mm']:g} mm | {group['parents_attempted']} | "
            f"{group['valid']}/{group['attempted']} | {group['rescued_positions']} | {group['lost_positions']} | "
            f"{group['new_parents_vs_original_and_sham']} |"
        )
    lines += [
        "",
        "새 회복 원본은 원본과 0 mm 대조군 모두에서 회복이 없었던 경우다. 같은 원본이 여러 이동 거리에서 나타날 수 있다. "
        "시간 예산 마지막에 실행한 이동 거리는 일부 원본까지만 포함할 수 있다.",
        "",
        "| 구간 | 정책 | 성공 | 되찾음 | 잃음 | 성공 1건당 시간 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = {
        "original_g": "기존 경로 g",
        "augmented_g": "위치 변형 추가 g",
        "fixed_1.00": "고정 1배속",
        "fixed_1.05": "고정 1.05배속",
        "fixed_1.10": "고정 1.10배속",
        "fixed_1.25": "고정 1.25배속",
    }
    for split, title in [("repeat_test", "기존 평가"), ("new_test", "별도 평가")]:
        for r in totals:
            if r["split"] == split and r["policy"] in names:
                duration = (
                    "산출 불가"
                    if r["seconds_per_success"] is None
                    else f"{r['seconds_per_success']:.2f}초"
                )
                lines.append(
                    f"| {title} | {names[r['policy']]} | {r['successes']}/{r['cases']} | "
                    f"{r['rescues']} | {r['losses']} | {duration} |"
                )
    lines += [
        "",
        "## 원본별 5분할 검증",
        "",
        "| 검증 대상 | 정책 | 부모 수 | 속도 선택 수 | 원본별 평균 성공률 | 원본별 1배속 대비 차이 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, title in [("original_group_cv", "원본 위치"), ("offset_group_cv", "변형 위치")]:
        for r in totals:
            if r["split"] == split and r["policy"] in ("fixed_1.00", "original_g", "augmented_g"):
                lines.append(
                    f"| {title} | {names[r['policy']]} | {r['parents']} | {r['cases']} | "
                    f"{r['parent_mean_success_pct']:.1f}% | {r['parent_delta_vs_nominal_pp']:+.1f}%p |"
                )
    lines += [
        "",
        "속도는 접근 전체에 적용하고 운반은 1.25배로 유지했다. 모든 변형은 안정화한 같은 상태에서 분기했다. "
        "이동하지 않은 대조군에도 같은 안정화를 적용했다. 안정화에 실패했거나 서랍 밖이거나 요청 위치의 수평 오차가 "
        "1.5 mm를 초과하면 학습과 평가에서 제외했다. 유효성·실제 이동량·초기 상태 해시는 위치별 기록에 있다.",
        "",
        "최종 모델은 이전 경로 g의 후보, 전이 모델, 학습 목표와 릿지 강도를 사용했다. 한 원본의 총 학습 가중치는 1이다. "
        "변형이 있으면 원본에 절반, 새 변형 전체에 절반을 배분했다. 0 mm 대조군은 진단용이다. "
        "원본별 5분할 검증에서는 원본과 모든 파생 위치가 함께 빠지며 전이 모델에서도 해당 원본을 제외했다. "
        "별도의 이전 평가 40장면은 위치를 옮기거나 재학습에 쓰지 않았다. 시간은 실패를 포함한 총 시뮬레이션 시간의 합을 성공 수로 나눴다.",
        "",
        "[위치별 원자료](placements.csv) · [이동 거리별 집계](by_offset.csv) · [원본별 회복과 손실](parents.csv) · [정책 집계 및 원본별 평균](summary.csv) · "
        "[장면별 선택](choices.csv) · [첫 96회 결과](pilot.json) · [실험 설계](design.json)",
    ]
    tmp = OUT / "RESULTS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "RESULTS.md")
