"""Select a single configuration on completed nominal validation pairs."""

import hashlib
import json
from pathlib import Path
from analyze_paired_peg_trials import load, metrics
from evaluate_peg_speed_policies import CHECKPOINT

root = Path(__file__).resolve().parent
sources = ["validation_base", "validation_round2", "validation_transport", "validation_routes"]
configs = {}
for name in sources:
    path = root / (name + ".json")
    if path.exists():
        configs.update(json.loads(path.read_text()))
seeds = range(28720000, 28720400)
folder = root / "validate/nominal"
base = [load(folder, i, "phase") for i in seeds]
reference = metrics(base)
ranking = {}
for key, config in configs.items():
    if key == "phase":
        continue
    rows = [load(folder, i, key) for i in seeds]
    assert all(
        r["initial"] == b["initial"] and r["physical"] == b["physical"] for r, b in zip(rows, base)
    )
    values = metrics(rows)
    ranking[key] = values
eligible = [
    k
    for k, v in ranking.items()
    if v["success"] >= reference["success"]
    and v["violation"] <= reference["violation"]
    and not v["stops"]
]
winner = min(eligible, key=lambda k: ranking[k]["sec_per_success"])
final = root / "frozen.json"
if final.exists():
    raise RuntimeError("Holdout configuration already frozen")
final.write_text(json.dumps({winner: configs[winner]}, indent=2) + "\n")
paths = [
    root / "evaluate_peg_speed_policies.py",
    root / "transport_model.json",
    root / "wide_model/deployment.json",
    root / "first_lift_guard.json",
    CHECKPOINT,
    root / "peg_contact_dynamics.py",
    final,
]
provenance = {
    p.name if p == CHECKPOINT else str(p.relative_to(root.parents[1])): hashlib.sha256(
        p.read_bytes()
    ).hexdigest()
    for p in paths
}
(root / "selection.json").write_text(
    json.dumps(
        dict(
            primary="nominal",
            sigma="paired percentile bootstrap",
            winner=winner,
            baseline=reference,
            candidates=ranking,
            hashes=provenance,
        ),
        indent=2,
    )
    + "\n"
)
print(winner, reference, ranking[winner])
