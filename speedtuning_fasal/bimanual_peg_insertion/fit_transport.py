"""Fit a lifted-transport transition and safety model using development data only."""

import json
from pathlib import Path
import numpy as np
from speedtuning_fasal.bimanual_peg_insertion import peg_contact_dynamics as task

root = Path(__file__).resolve().parent
data = root / "wide_model"


def observations(group, arm):
    result = []
    for f in sorted((data / group / "nominal" / arm).glob("*.json")):
        trace = json.loads(f.read_text())["trace"]
        lifted = [r for r in trace if r["phase"] == "post" and r["x"][-1] == 0.5]
        result.extend(task.obs({"trace": lifted}, "post", query=group == "acquire"))
    return result


initial = observations("initial", "scout")
acquired = observations("acquire", "active")
calib = observations("final_cal", "scout")
rng = np.random.default_rng(287001)
subset = [initial[i] for i in rng.choice(len(initial), min(240, len(initial)), replace=False)]
model = task.Guard(
    dict(
        observations=subset + acquired,
        multipliers=[1.645] * 6,
        initial=len(subset),
        acquired=len(acquired),
    )
)
model.calibrate(calib)
task.store(root / "transport_model.json", model.spec)
print(len(initial), len(acquired), len(calib), model.mult.tolist())
