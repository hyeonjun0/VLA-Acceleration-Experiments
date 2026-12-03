import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
winner = next(iter(json.loads((root / "frozen.json").read_text())))
rows = []
out = {}
for domain in ("nominal", "ood"):
    for arm in ("phase", winner):
        phases = Counter()
        for path in (root / "test" / domain / arm).glob("*.json"):
            d = json.loads(path.read_text())
            if not d["violating_ticks"]:
                continue
            flagged = [t for t in d["trace"] if t["margin"] is not None and t["margin"] < 0]
            phase = "transition" if not flagged else "+".join(sorted({t["phase"] for t in flagged}))
            phases[phase] += 1
            rows.append(
                dict(
                    domain=domain,
                    arm=arm,
                    seed=d["seed"],
                    success=d["success"],
                    ticks=d["violating_ticks"],
                    seconds=d["violating_ticks"] / 50,
                    phase=phase,
                    worst_margin=min((t["margin"] for t in flagged), default=None),
                    max_stage=max(map(int, d["events"])),
                )
            )
        out[domain + "_" + arm] = dict(phases)
with (root / "violations.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(out)
print([r for r in rows if r["domain"] == "nominal" and r["arm"] == winner])
