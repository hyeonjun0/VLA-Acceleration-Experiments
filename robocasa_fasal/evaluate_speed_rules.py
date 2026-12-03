"""Evaluate two deterministic speed rules on the native-50 campaign's first 20 policy scenes."""

import csv
import json
import multiprocessing
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"
CAMPAIGN = ROOT / "phase_safety_native50_metrics_11h"
OUTPUT = ROOT / "native50_speed_rules_20scenes"
PERIODS = {"PickPlaceCabinetToCounter": 50, "PickPlaceDrawerToCounter": 60}
RULES = ("all_1.10x", "carry_1.25x")
SCENES = range(20)


def read_test(task, method, budget=0, seed=None):
    folder = CAMPAIGN / task / f"command_{PERIODS[task]}ms"
    path = folder / ("fixed.sqlite3" if seed is None else f"seed_{seed}.sqlite3")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        config = json.loads(db.execute("SELECT value FROM config WHERE id=1").fetchone()[0])
        assert config["settings"]["protocol"] == "casa-phase-margin-v7-native50"
        rows = db.execute(
            "SELECT scene_index, scene_seed, policy_seed, result FROM episodes "
            "WHERE split='test' AND method=? AND budget=? AND scene_index < ?",
            (method, budget, len(SCENES)),
        )
        selected = {}
        for case, scene_seed, policy_seed, raw in rows:
            r = json.loads(raw)
            assert r["control_ms"] == 50 and r["command_ms"] == PERIODS[task]
            selected[case] = dict(
                case=case,
                demo=r["demo"],
                success=int(r["success"]),
                seconds=r["seconds"],
                scene_seed=scene_seed,
                policy_seed=policy_seed,
            )
        assert set(selected) == set(SCENES)
        return selected


def run_rule(task, rule, ref):
    import pyarrow.parquet as pq
    from .phase_safety import CARRY, PHASES, SPEEDS, PhaseEpisode, models_from
    from .runner import Episode, LearnerState

    adapter = PhaseEpisode(task, 1)
    try:
        demo = int(adapter.test[ref["case"]])
        assert demo == ref["demo"] and demo != adapter.probe_demo
        parquet = next(adapter.folder.glob(f"data/*/episode_{demo:06d}.parquet"))
        length = pq.read_metadata(parquet).num_rows
        req = Episode(
            task,
            PERIODS[task],
            "rule_eval",
            rule,
            0,
            ref["case"],
            ref["scene_seed"],
            ref["policy_seed"],
        )
        phases, speed = ((), 1.10) if rule == RULES[0] else ((CARRY,), 1.25)
        # The fixed-policy branch uses the observed phase. Probe predictions are
        # diagnostics only; no model selects speeds or learns from the rollout.
        result, _, _, _ = adapter.rollout(
            demo,
            req,
            models_from(LearnerState()),
            None,
            policy="fixed",
            interval=(0, length),
            probe_phases=phases,
            intervention_speed=speed,
        )
        hits = 0
        for phase, name in enumerate(PHASES):
            slots = result["phase_speed_slots"][name]
            expected = speed if not phases or phase in phases else 1.0
            assert slots[SPEEDS.index(expected)] == sum(slots)
            if expected != 1.0:
                hits += sum(slots)
        return dict(
            task=task,
            rule=rule,
            case=ref["case"],
            demo=demo,
            success=int(result["success"]),
            seconds=result["seconds"],
            control_ms=result["control_ms"],
            command_ms=req.command_ms,
            grasped=int(result["grasped"]),
            exited=int(result["exited"]),
            commands=result["commands"],
            accelerated_commands=hits,
        )
    finally:
        adapter.close()


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(rows):
    comparisons = []
    for task in PERIODS:
        fixed = read_test(task, "fixed")
        simple = {"fixed": fixed, **{rule: {} for rule in RULES}}
        for row in rows:
            if row["task"] == task:
                case = int(row["case"])
                assert fixed[case]["demo"] == int(row["demo"])
                simple[row["rule"]][case] = dict(
                    success=int(row["success"]), seconds=float(row["seconds"])
                )
        for rule in RULES:
            assert set(simple[rule]) == set(SCENES)
        learned = {
            method: {seed: read_test(task, method, 8, seed) for seed in range(1, 6)}
            for method in ("fa_sal", "safe_random")
        }
        for tests in learned.values():
            for cases in tests.values():
                assert all(
                    (r["demo"], r["scene_seed"]) == (fixed[c]["demo"], fixed[c]["scene_seed"])
                    for c, r in cases.items()
                )
        for method in (*simple, *learned):
            seeds = range(1, 6) if method in learned else (None,)
            references = ("fixed", *RULES, "safe_random") if method == "fa_sal" else ("fixed",)
            for reference in references:
                pairs = []
                for seed in seeds:
                    tested = learned[method][seed] if method in learned else simple[method]
                    base = learned[reference][seed] if reference in learned else simple[reference]
                    pairs.extend((base[case], tested[case]) for case in SCENES)
                successes = sum(r["success"] for _, r in pairs)
                gains = sum(r["success"] and not b["success"] for b, r in pairs)
                losses = sum(b["success"] and not r["success"] for b, r in pairs)
                saved = [
                    b["seconds"] - r["seconds"] for b, r in pairs if b["success"] and r["success"]
                ]
                comparisons.append(
                    dict(
                        task=task,
                        method=method,
                        reference=reference,
                        scenes=len(SCENES),
                        training_seeds=5 if method in learned else 0,
                        collection_budget=8 if method in learned else 0,
                        attempts=len(pairs),
                        successes=successes,
                        success_pct=100 * successes / len(pairs),
                        paired_success_delta_pp=100 * (gains - losses) / len(pairs),
                        gains=gains,
                        losses=losses,
                        joint_successes=len(saved),
                        mean_saved_seconds=sum(saved) / len(saved) if saved else None,
                        simulation_seconds_per_success=sum(r["seconds"] for _, r in pairs)
                        / successes
                        if successes
                        else None,
                    )
                )
    write_table(OUTPUT / "comparison.csv", comparisons)


def main():
    OUTPUT.mkdir(exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        ARROW_NUM_THREADS="1",
        MUJOCO_GL="glfw",
    )
    cores = sorted(os.sched_getaffinity(0))[:10]
    os.sched_setaffinity(0, cores)
    checkpoints = OUTPUT / "rules.csv"
    rows = []
    if checkpoints.exists():
        with checkpoints.open() as stream:
            rows = list(csv.DictReader(stream))
    saved = {(r["task"], r["rule"], int(r["case"])) for r in rows}
    jobs = [
        (task, rule, ref)
        for task in PERIODS
        for ref in read_test(task, "fixed").values()
        for rule in RULES
        if (task, rule, ref["case"]) not in saved
    ]
    with ProcessPoolExecutor(
        max_workers=len(cores), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for future in as_completed([pool.submit(run_rule, *job) for job in jobs]):
            rows.append(future.result())
            rows.sort(key=lambda r: (r["task"], r["rule"], int(r["case"])))
            write_table(checkpoints, rows)
            if len(rows) % 10 == 0:
                print(f"{len(rows)}/80 saved", flush=True)
    assert len(rows) == 80
    summarize(rows)


if __name__ == "__main__":
    main()
