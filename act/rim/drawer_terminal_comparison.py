# =============================================================================
# Module: robust_scheduling.drawer_terminal_comparison
# Purpose: Compare all drawer scenes under identical terminal holding conditions
# =============================================================================
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from drawer_load_aware_retiming import BASE
from drawer_paired_failures import execute
from drawer_broad_retiming import save

OUT = BASE / "drawer_terminal_comparison1"
PROFILES = (0, 1, 5)


def stable_stop(passed, ticks=50):
    """
    Find a causal continuous-success window after the final command finishes.

    Parameters:
        passed: Success bits from endpoint index zero through the terminal probe.
        ticks: Required successful post-endpoint physics samples.
    Returns:
        First eligible stop index, or None when the probe never qualifies.
    """
    count = 0
    # Exclude the zero-time sample so fifty samples mean an additional100ms.
    for index in range(1, len(passed)):
        count = count + 1 if passed[index] else 0
        if count >= ticks:
            return index
    return None


def run(job):
    """
    Replay a complete unchanged native schedule and score common terminal rules.

    Parameters:
        job: Scene seed, profile index and destination directory.
    Returns:
        Reproduction evidence and terminal outcomes, with every added tick charged.
    """
    result = execute(job)
    seed, profile, destination = job
    path = Path(destination) / ("seed%d_profile%d" % (seed, profile))
    with np.load(path / "diagnostics.npz") as archive:
        extension = archive["extension"].copy()
    prefix = result["seconds"]
    rules = {}
    # The primary comparison is fixed500ms, selected before collecting these72 runs.
    for milliseconds in (0, 10, 20, 50, 100, 200, 500, 1000):
        index = milliseconds // 2
        rules["fixed_%dms" % milliseconds] = dict(
            success=bool(extension[index, 2]),
            total_seconds=prefix + milliseconds / 1000,
            extra_seconds=milliseconds / 1000,
            preceding_100ms_all_success=(
                bool(extension[index - 49 : index + 1, 2].all()) if index >= 50 else None
            ),
        )
    # This secondary oracle diagnostic is explicitly not a robot-sensor stopping policy.
    stop = stable_stop(extension[:, 2])
    index = stop if stop is not None else 500
    rules["oracle_stable_100ms"] = dict(
        success=bool(extension[index, 2]),
        stable_qualified=stop is not None,
        extra_seconds=index * 0.002,
        total_seconds=prefix + index * 0.002,
        remains_success_to_probe_end=bool(extension[index:, 2].all()),
    )
    result["rules"] = rules
    save(path / "terminal_result.json", result)
    return result


def aggregate(rows):
    """
    Compute paired success preservation and elapsed time for every common rule.

    Parameters:
        rows: Completed native replay results for all profiles and scene seeds.
    Returns:
        Per-rule aggregates and paired scene identities against both baselines.
    """
    original = {r["seed"] for r in rows if r["profile"] == 0 and r["final"]["task_success"]}
    summary = {}
    for rule in rows[0]["rules"]:
        groups = {p: [r for r in rows if r["profile"] == p] for p in PROFILES}
        native = {r["seed"] for r in groups[0] if r["rules"][rule]["success"]}
        fast = {r["seed"] for r in groups[1] if r["rules"][rule]["success"]}
        native_time = {r["seed"]: r["rules"][rule]["total_seconds"] for r in groups[0]}
        summary[rule] = {}
        # Keep scene pairing explicit; equal aggregate success can hide swapped failures.
        for profile, group in groups.items():
            good = {r["seed"] for r in group if r["rules"][rule]["success"]}
            both = good & native
            speeds = [
                native_time[r["seed"]] / r["rules"][rule]["total_seconds"]
                for r in group
                if r["seed"] in both
            ]
            summary[rule][str(profile)] = dict(
                successes=len(good),
                success_seeds=sorted(good),
                total_seconds_median=float(
                    np.median([r["rules"][rule]["total_seconds"] for r in group])
                ),
                extra_seconds_mean=float(
                    np.mean([r["rules"][rule]["extra_seconds"] for r in group])
                ),
                original_successes_retained=len(good & original),
                lost_original=sorted(original - good),
                gained_original=sorted(good - original),
                lost_same_rule_native=sorted(native - good),
                gained_same_rule_native=sorted(good - native),
                lost_uniform=sorted(fast - good),
                gained_uniform=sorted(good - fast),
                paired_success_count=len(both),
                paired_speedup_median=float(np.median(speeds)) if speeds else None,
            )
    return summary


def main():
    """
    Run the frozen protocol on all24 historical scenes and three timing profiles.

    Parameters:
        None; inputs are the previously completed drawer runthrough archive.
    Returns:
        None; writes72 replays, protocol, summary, source fingerprint and status.
    """
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    seeds = list(range(30019, 30250, 10))
    protocol = dict(
        seeds=seeds,
        profiles=list(PROFILES),
        primary="fixed_500ms",
        fixed_hold_ms=[0, 10, 20, 50, 100, 200, 500, 1000],
        workers=8,
        frozen_sources="drawer_runthrough_grid1; absolute controls and full reset unchanged",
        success="Unchanged final drawer gate: opening>=.15m, abs(speed)<.02m/s, bilateral contact",
        secondary="100ms continuous true task gate after prefix, max1s; privileged oracle diagnostic",
        limitations=[
            "Historical scenes, not untouched evaluation",
            "Experimental violations allowed",
            "Force assumptions are not guarantees; no certified reachability",
            "Hardware servo timing and sensing remain unverified",
        ],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save(OUT / "protocol.json", protocol)
    jobs = [(seed, profile, str(OUT)) for seed in seeds for profile in PROFILES]
    # Bound CPU usage and collect every condition, including failed original scenes.
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(run, jobs))
    save(OUT / "results.json", rows)
    summary = aggregate(rows)
    save(OUT / "summary.json", summary)
    save(
        OUT / "status.json",
        dict(status="completed", runs=len(rows), wall_seconds=time.monotonic() - started),
    )
    print(json.dumps(summary["fixed_500ms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
