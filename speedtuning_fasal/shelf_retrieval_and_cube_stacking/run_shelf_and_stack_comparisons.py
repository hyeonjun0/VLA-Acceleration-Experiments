"""Run paired shelf trials first, then use the remaining clock for stacking."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from collections import Counter

import numpy as np


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results/speedtuning_20261202"
SEEDS = [31, 47, 73]
DEADLINE = float(sys.argv[1])
children = []


def write(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def launch(args, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
    children.append(proc)
    return proc


def stop():
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def report():
    blocks = {}
    for seed in SEEDS:
        file = RESULT / f"seed_{seed}/paired.jsonl"
        if file.exists():
            blocks[seed] = [json.loads(line) for line in file.read_text().splitlines() if line]
    pairs = [p for seed_pairs in blocks.values() for p in seed_pairs]
    if not pairs:
        return
    base = np.array(
        [[r["success"], r["elapsed_s"]] for p in pairs for r in p if r["method"] == "speedtuning"]
    )
    metrics = {}
    # Resample layouts within each of the three training seeds, preserving all treatments per draw.
    rng = np.random.default_rng(707)
    indices = []
    offset = 0
    for items in blocks.values():
        n = len(items)
        if n:
            indices.append(offset + rng.integers(n, size=(1000, n)))
        offset += n
    samples = np.concatenate(indices, axis=1)
    for m in [r["method"] for r in pairs[0]]:
        rows = [r for p in pairs for r in p if r["method"] == m]
        x = np.array([[r["success"], r["elapsed_s"]] for r in rows])
        success, seconds = x.sum(axis=0)
        sb = base[samples].sum(axis=1)
        sx = x[samples].sum(axis=1)
        defined = (sx[:, 0] > 0) & (sb[:, 0] > 0)
        time_ci = None
        if defined.all():
            diff = sx[:, 1] / sx[:, 0] - sb[:, 1] / sb[:, 0]
            time_ci = np.percentile(diff, [2.5, 97.5]).tolist()
        metrics[m] = dict(
            n=len(rows),
            success=int(success),
            success_rate=success / len(rows),
            statuses=dict(Counter(r["status"] for r in rows)),
            refusal_rate=sum(r["status"] == "no_certified_trajectory" for r in rows) / len(rows),
            sim_s_per_attempt=seconds / len(rows),
            sim_s_per_success=seconds / success if success else None,
            paired_success_difference_ci95=np.percentile(
                (sx[:, 0] - sb[:, 0]) / len(rows), [2.5, 97.5]
            ).tolist(),
            paired_sim_s_per_success_difference_ci95=time_ci,
        )
    write(
        RESULT / "summary.json",
        dict(
            cases_per_seed={s: len(v) for s, v in blocks.items()},
            methods=metrics,
            ci="paired layout bootstrap conditional on the observed training seeds",
        ),
    )


def main():
    group = {}
    retries = {seed: 0 for seed in SEEDS}

    def worker(seed):
        folder = RESULT / f"seed_{seed}"
        return launch(
            [sys.executable, "-u", str(HERE / "compare_shelf_speed_policies.py"), str(seed), str(folder)],
            folder / "worker.log",
        )

    for seed in SEEDS:
        group[seed] = worker(seed)
    while time.time() < DEADLINE - 10:
        report()
        done = [s for s in SEEDS if (RESULT / f"seed_{s}/complete.json").is_file()]
        write(
            RESULT / "status.json",
            dict(
                stage="shelf",
                completed_seeds=done,
                deadline_unix=DEADLINE,
                updated_unix=time.time(),
                processes={s: p.poll() for s, p in group.items()},
            ),
        )
        if len(done) == len(SEEDS):
            break
        for s, p in list(group.items()):
            if s not in done and p.poll() is not None:
                if retries[s] >= 1:
                    raise RuntimeError(f"shelf worker {s} stopped twice, see its worker.log")
                retries[s] += 1
                group[s] = worker(s)
        time.sleep(15)
    else:
        stop()
        report()
        write(
            RESULT / "status.json", dict(stage="deadline_during_shelf", finished_unix=time.time())
        )
        return
    if DEADLINE - time.time() > 150:
        target = HERE / "stack_comparison.py"
        folder = RESULT / "stack"
        proc = launch(
            [sys.executable, "-u", str(target), str(folder), str(DEADLINE - 15)],
            folder / "worker.log",
        )
        write(
            RESULT / "status.json", dict(stage="stack", shelf_complete=True, deadline_unix=DEADLINE)
        )
        while proc.poll() is None and time.time() < DEADLINE - 8:
            time.sleep(2)
        stop()
        stage = (
            "stack_finished"
            if proc.returncode == 0
            else "stack_deadline"
            if time.time() >= DEADLINE - 10
            else "stack_failed"
        )
        write(
            RESULT / "status.json",
            dict(
                stage=stage,
                shelf_complete=True,
                stack_exit=proc.returncode,
                finished_unix=time.time(),
            ),
        )
    else:
        write(
            RESULT / "status.json",
            dict(stage="shelf_complete_insufficient_stack_time", finished_unix=time.time()),
        )


if __name__ == "__main__":
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: sys.exit(143))
    try:
        main()
    finally:
        stop()
