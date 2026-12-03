"""Evaluate frozen FA-SAL models on the 685 archived nonzero drawer placements."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib

import numpy as np

from .drawer_ablation import snapshot
from .drawer_event_report import choose, forecast
from .drawer_gp import HorizonTracker, confidence_multiplier
from .drawer_offset_sweep import DisplacedEpisode, OUT as OFFSET
from .drawer_pilot import SPEEDS, replay, save
from .drawer_report import read, write_table

OUT = OFFSET.parent / "object_offset_685_fasal"
MODELS = OFFSET.parent / "fasal_horizons"
BUDGETS = (4, 8)
# Last completed four-speed batch used for the 20:10 KST answer.
CUTOFF_NS = 1795432231156062000


def cohort():
    fit = read(OFFSET.parent / "approach_windows_m8" / "design.json")["fit"]
    folders = []
    for folder in (OFFSET / "branches").glob("d*/x*"):
        files = sorted(folder.glob("speed?.json"))
        if len(files) != len(SPEEDS) or max(p.stat().st_mtime_ns for p in files) > CUTOFF_NS:
            continue
        branches = [read(p) for p in files]
        first = branches[0]
        place = first["placement"]
        if not place["valid"] or not (place["dx_mm"] or place["dy_mm"]):
            continue
        for speed, b in zip(SPEEDS, branches):
            if (b["demo"], b["speed"], b["placement"], b["context"]) != (
                first["demo"],
                speed,
                place,
                first["context"],
            ):
                raise ValueError(f"Unmatched archived branches in {folder}")
        folders.append((first["demo"], folder.name, first["context"]["sha256"]))
    if len(folders) != 685:
        raise ValueError(f"Expected 685 placements, found {len(folders)}")
    # Deterministic allocation by placement identity, independent of branch outcomes.
    rng = np.random.default_rng(20261123)
    folders.sort()
    use = Counter()
    cases = []
    for index in rng.permutation(len(folders)):
        demo, key, digest = folders[index]
        seeds = [
            int(s)
            for s, v in fit.items()
            if demo not in v["initial"] + v["additional"][: max(BUDGETS)]
        ]
        seed = min(rng.permutation(seeds).tolist(), key=lambda s: use[s])
        use[seed] += 1
        cases.append(dict(demo=demo, key=key, sha256=digest, seed=seed))
    return cases


@lru_cache(maxsize=20)
def model_weights(seed, budget):
    return snapshot("joint8", seed, budget, MODELS)


def policy(seed, budget):
    history, limits, t = model_weights(seed, budget)
    return HorizonTracker(8, "joint8", "eval", history, limits, t=t)


class PolicyReplay:
    horizon = 8

    def __init__(self, case, budgets, context):
        self.case = case
        self.models = {b: policy(case["seed"], b) for b in budgets}
        self.primary = budgets[0]
        self.context = context
        self.matches = set(budgets)
        self.entry = {}
        self.checked = False

    def reset(self, env, monitor, demo, close, length):
        self.sim = env.sim
        first = self.models[self.primary]
        first.reset(env, monitor, demo, close, length)
        for budget, model in self.models.items():
            if budget != self.primary:
                model.ref, model.close, model.length = first.ref, close, length
                model.reset_log()

    def select(self, obs):
        if not self.checked:
            digest = hashlib.sha256()
            for v in (
                self.sim.get_state().flatten(),
                self.sim.data._data.qacc_warmstart,
                self.sim.data._data.ctrl,
                obs["xyz"],
                obs["velocity"],
                [obs["tick"], obs["pos"]],
            ):
                digest.update(np.ascontiguousarray(v, dtype=np.float64).tobytes())
            if obs["pos"] != 0 or digest.hexdigest() != self.case["sha256"]:
                raise ValueError(f"Initial state mismatch on {self.case}")
            self.checked = True
            for b, model in self.models.items():
                context = dict(self.context, ref=model.ref)
                model.width = confidence_multiplier(model.t, 0.05)
                plans = [forecast(context, s, model) for s in SPEEDS]
                idx, _ = choose(
                    np.array([p["slack"] for p in plans]) >= 0, [p["cost"] for p in plans]
                )
                self.entry[b] = idx
        choices = {b: self.models[b].select(obs) for b in self.matches}
        speed = choices[self.primary]
        self.matches = {b for b in self.matches if choices[b] == speed}
        return speed

    def observe(self, *args):
        for b in self.matches:
            self.models[b].observe(*args)


def evaluate(case):
    folder = OFFSET / "branches" / f"d{case['demo']}" / case["key"]
    output = OUT / "episodes" / folder.parent.name / (folder.name + ".json")
    if output.exists():
        result = read(output)
        if result["case"] != case:
            raise ValueError(f"Checkpoint mismatch at {output}")
        return result
    branches = [read(folder / f"speed{i}.json") for i in range(4)]
    first = branches[0]
    place = first["placement"]
    baseline = dict(success=first["official_success"], seconds=first["seconds"])
    results = {}
    pending = list(BUDGETS)
    while pending:
        wrapper = DisplacedEpisode(place["dx_mm"], place["dy_mm"])
        controller = PolicyReplay(case, pending, first["context"])
        episode = replay(wrapper, case["demo"], controller, carry=True)
        if not controller.checked or wrapper.placement != place:
            raise ValueError(f"Placement mismatch at {folder}")
        for b in controller.matches:
            model = controller.models[b]
            fast = episode["accelerated"][0]
            if not fast and (episode["success"], episode["seconds"]) != (
                baseline["success"],
                baseline["seconds"],
            ):
                raise ValueError(f"Nominal replay differs at {folder}")
            idx = controller.entry[b]
            results[str(b)] = dict(
                success=episode["success"],
                seconds=episode["seconds"],
                fast_commands=fast,
                plans=len(model.starts),
                fallback=model.fallback,
                entry_speed=SPEEDS[idx],
                entry_success=branches[idx]["official_success"],
                entry_seconds=branches[idx]["seconds"],
            )
        pending = [b for b in pending if b not in controller.matches]
    result = dict(case=case, baseline=baseline, budgets=results)
    save(output, result)
    return result


def summarize(records):
    episodes, summary = [], []
    for record in records:
        c = record["case"]
        fixed = record["baseline"]
        for b in BUDGETS:
            r = record["budgets"][str(b)]
            episodes.append(
                dict(
                    **c,
                    budget=b,
                    baseline_success=int(fixed["success"]),
                    baseline_seconds=fixed["seconds"],
                    **r,
                )
            )
    write_table(OUT / "episodes.csv", episodes)
    for b in BUDGETS:
        rows = [r for r in episodes if r["budget"] == b]
        for label, prefix in [("replan", ""), ("entry", "entry_")]:
            outcomes = [int(r[prefix + "success"]) for r in rows]
            deltas = np.array([y - r["baseline_success"] for y, r in zip(outcomes, rows)])
            groups = defaultdict(list)
            for r, d in zip(rows, deltas):
                groups[r["demo"]].append(d)
            groups = list(groups.values())
            ids = np.random.default_rng(20261123).integers(len(groups), size=(5000, len(groups)))
            totals = np.array([sum(g) for g in groups])[ids].sum(axis=1)
            counts = np.array([len(g) for g in groups])[ids].sum(axis=1)
            lo, hi = np.percentile(100 * totals / counts, [2.5, 97.5])
            summary.append(
                dict(
                    policy=label,
                    budget=b,
                    placements=len(rows),
                    successes=sum(outcomes),
                    baseline_successes=sum(r["baseline_success"] for r in rows),
                    gains=int(sum(deltas > 0)),
                    losses=int(sum(deltas < 0)),
                    delta_pp=100 * deltas.mean(),
                    low95_pp=lo,
                    high95_pp=hi,
                    accelerated=sum(
                        (r["fast_commands"] > 0 if label == "replan" else r["entry_speed"] > 1)
                        for r in rows
                    ),
                    seconds_per_success=sum(r[prefix + "seconds"] for r in rows) / sum(outcomes),
                    baseline_seconds_per_success=sum(r["baseline_seconds"] for r in rows)
                    / sum(r["baseline_success"] for r in rows),
                )
            )
    write_table(OUT / "summary.csv", summary)
    write_report(records, summary)
    save(OUT / "complete.json", dict(placements=len(records), parents=len(groups), budgets=BUDGETS))


def write_report(records, summary):
    lines = [
        "# 서랍 물체 위치 685개에서 평가한 FA-SAL",
        "",
        "11월 23일 20:10 KST까지 기록된 유효한 비영점 배치 685개를 사용했다. "
        "원본 장면은 58개다. 접근 1배속과 모든 정책에서 운반은 1.25배속이었다. "
        "성공은 물체를 조리대에 놓고 그리퍼가 물체에서 떨어졌을 때의 공식 판정이다.",
        "",
        "| 방식 | 추가 학습 | 성공 | 1배속 대비 차이 | 차이의 탐색적 95% 구간 | 되찾음 / 잃음 | 가속한 배치 | 성공 1건당 시간 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    first = summary[0]
    lines.append(
        f"| 접근 1배속 | — | {first['baseline_successes']}/685 | — | — | — | 0 | "
        f"{first['baseline_seconds_per_success']:.2f}초 |"
    )
    for row in summary:
        name = "8명령 재계획" if row["policy"] == "replan" else "접근 시작 시 한 번 선택"
        lines.append(
            f"| {name} | {row['budget']}회 | {row['successes']}/685 | {row['delta_pp']:+.1f}%p | "
            f"{row['low95_pp']:+.1f} ~ {row['high95_pp']:+.1f}%p | {row['gains']} / {row['losses']} | "
            f"{row['accelerated']} | {row['seconds_per_success']:.2f}초 |"
        )
    lines += [
        "",
        "되찾음은 1배속 실패와 정책 성공, 잃음은 1배속 성공과 정책 실패를 센 값이다. "
        "시간은 실패를 포함한 총 시뮬레이션 시간을 성공 수로 나눴다. "
        "구간은 원본 장면 단위로 5,000회 재표집해 계산했다.",
        "",
        "## 네 고정 속도에서 성패가 갈린 배치",
        "",
        "| 추가 학습 | 성패가 갈린 배치에서 1배속 성공 | 같은 배치에서 재계획 성공 | "
        "고정 가속으로 회복 가능한 배치에서 재계획 성공 | 네 고정 속도 모두 실패한 배치에서 재계획 성공 |",
        "|---:|---:|---:|---:|---:|",
    ]
    subsets = defaultdict(list)
    for record in records:
        c = record["case"]
        folder = OFFSET / "branches" / f"d{c['demo']}" / c["key"]
        y = [read(folder / f"speed{i}.json")["official_success"] for i in range(4)]
        if len(set(y)) == 2:
            subsets["mixed"].append(record)
        if not y[0]:
            subsets["recoverable" if any(y) else "all_fail"].append(record)
    for budget in BUDGETS:
        values = []
        for group, nominal in [
            ("mixed", True),
            ("mixed", False),
            ("recoverable", False),
            ("all_fail", False),
        ]:
            subset = subsets[group]
            wins = sum(
                (r["baseline"] if nominal else r["budgets"][str(budget)])["success"] for r in subset
            )
            values.append(f"{wins}/{len(subset)}")
        lines.append(f"| {budget}회 | " + " | ".join(values) + " |")
    lines += [
        "",
        "기존 학습 시드 1~10의 m=8 모델을 동결해 평가했다. "
        "각 배치에는 원본 장면을 초기 8회와 추가 8회 학습에 쓰지 않은 모델 중 하나를 배정했다. "
        "두 예산에서 같은 시드를 사용했다. 배치별 시드는 성패와 독립적으로 균형 배정했고 각 시드는 68~69개 배치를 맡았다. "
        "이 결과는 기존 모델을 새 위치에 적용했을 때의 성능이다.",
        "",
        "재계획 정책은 시뮬레이션 중 접근 상태를 관측해 속도를 결정했다. "
        "두 모델이 매 명령에서 동일한 속도를 골랐을 때만 물리 실행을 공유했다. "
        "초기 자세와 시뮬레이터 상태 해시를 원래 배치와 대조했다. "
        "한 번 선택하는 정책은 같은 모델로 접근 시작 시점의 8명령을 예측하고 허용된 고정 속도 중 가장 빠른 후보를 골랐다. "
        "선택 결과는 그 배치와 속도에서 이미 실행한 물리 분기의 공식 성공 및 시간과 연결했다.",
        "",
        "[배치 명단 및 시드](cohort.json) · [배치별 결과](episodes.csv) · [정책 집계](summary.csv)",
    ]
    temp = OUT / "RESULTS.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(OUT / "RESULTS.md")


def run(workers):
    manifest = OUT / "cohort.json"
    cases = read(manifest) if manifest.exists() else cohort()
    if not manifest.exists():
        save(manifest, cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = []
        for job in as_completed([pool.submit(evaluate, c) for c in cases]):
            records.append(job.result())
            if len(records) % 25 == 0:
                print(f"{len(records)}/{len(cases)}", flush=True)
    summarize(sorted(records, key=lambda r: (r["case"]["demo"], r["case"]["key"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
