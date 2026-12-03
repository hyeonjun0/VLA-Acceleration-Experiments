import csv
import json
from pathlib import Path
import evaluate_peg_speed_policies as run

root = Path(__file__).resolve().parent
run.SEEDS["replay"] = 28730000
run.init()
win = next(iter(json.loads((root / "frozen.json").read_text())))
short = json.loads((root / "approach3_followup.json").read_text())["approach3_followup"]
configs = {win: json.loads((root / "frozen.json").read_text())[win], "approach3_followup": short}
cases = [
    row
    for row in csv.DictReader((root / "violations.csv").open())
    if row["domain"] == "nominal" and row["arm"] == win and row["phase"] == "pre"
]
rows = []
for row in cases:
    seed = int(row["seed"])
    run.scene(("replay", "nominal", seed - 28730000, configs))
    original = json.loads((root / f"test/nominal/{win}/{seed}.json").read_text())
    for arm in configs:
        new = json.loads((root / f"replay/nominal/{arm}/{seed}.json").read_text())
        assert original["initial"] == new["initial"]
        if arm == win:
            assert all(
                new[k] == original[k]
                for k in ("trace", "success", "violating_ticks", "ticks", "events")
            )
        rows.append(
            dict(seed=seed, arm=arm, success=new["success"], violating_ticks=new["violating_ticks"])
        )
with (root / "failure_replay.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(rows)
