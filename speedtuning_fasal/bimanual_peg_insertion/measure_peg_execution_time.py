"""Serial end-to-end host timings with balanced order and cold-model warmup excluded."""

import csv
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import evaluate_peg_speed_policies as run

root = Path(__file__).resolve().parent
run.init()
run.SEEDS["timing"] = 28760000
configs = {"phase": {}, **json.loads((root / "frozen.json").read_text())}
winner = next(k for k in configs if k != "phase")
original = run.task.run
metrics = []


def measured(group, domain, arm, index, *args, **kwargs):
    dest = run.task.file(group, domain, arm, index)
    if dest.exists():
        raise FileExistsError("Serial benchmark requires new episode results")
    wall = perf_counter()
    cpu = process_time()
    original(group, domain, arm, index, *args, **kwargs)
    elapsed = perf_counter() - wall
    cpusec = process_time() - cpu
    data = json.loads(dest.read_text())
    if index >= 4:
        metrics.append(
            dict(
                seed=data["seed"],
                arm=arm,
                initial=data["initial"],
                success=int(data["success"]),
                wall=elapsed,
                cpu=cpusec,
            )
        )


run.task.run = measured
for index in range(100):
    run.scene(("timing", "nominal", index, configs))
with (root / "serial_timing.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=metrics[0])
    writer.writeheader()
    writer.writerows(metrics)
out = {}
for arm in configs:
    rs = sorted([r for r in metrics if r["arm"] == arm], key=lambda r: r["seed"])
    if arm == "phase":
        ids = [r["initial"] for r in rs]
    assert [r["initial"] for r in rs] == ids
    out[arm] = {t: sum(r[t] for r in rs) / sum(r["success"] for r in rs) for t in ("wall", "cpu")}
    out[arm]["n"] = len(rs)
    out[arm]["success"] = sum(r["success"] for r in rs)
(root / "serial_timing.json").write_text(json.dumps(out, indent=2) + "\n")
print(out)
