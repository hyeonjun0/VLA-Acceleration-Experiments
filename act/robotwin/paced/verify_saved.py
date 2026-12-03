"""Reconstruct every absolute-q reference independently from saved model chunks."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def verify(root):
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "completed":
        raise ValueError("Only completed runs can be certified")
    cfg = status["config"]
    if cfg["action_representation"] != "absolute_q":
        raise ValueError("This independent checker requires an absolute-q checkpoint")
    chunks, origins = {}, {}
    error, count, subsampled, interpolated = 0.0, 0, 0, 0
    with open(root / "events.jsonl") as stream:
        for line in stream:
            r = json.loads(line)
            if r["event"] == "inference_requested":
                i = r["request_id"]
                path = root / "chunks" / ("request_%05d.npy" % i)
                if hashlib.sha256(path.read_bytes()).hexdigest() != r["chunk_hash"]:
                    raise ValueError("Saved model chunk hash mismatch")
                chunks[i] = np.load(path, allow_pickle=False)
                origins[i] = r["origin_tick"]
            elif r["event"] == "command_generated":
                i = r["request_id"]
                a = chunks[i]
                u = (r["tick"] - origins[i]) / cfg["physics_hz"] * cfg["speed"] * cfg["source_hz"]
                m = cfg["rates"]["command"] / (cfg["speed"] * cfg["source_hz"])
                low = cfg["resampling"] == "auto" and m < 1
                if low or cfg["interpolation"] == "zoh":
                    expected = a[math.floor(u)].astype(np.float64)
                    subsampled += int(low)
                else:
                    expected = np.array(
                        [np.interp(u, np.arange(len(a)), a[:, j]) for j in range(a.shape[1])]
                    )
                    interpolated += 1
                error = max(error, float(np.max(np.abs(expected - np.asarray(r["q"])))))
                count += 1
    return {
        "run": root.name,
        "checked_commands": count,
        "checked_chunks": len(chunks),
        "subsampled_commands": subsampled,
        "interpolated_commands": interpolated,
        "max_absolute_error": error,
        "passed": error < 1e-10 and count > 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    results = [verify(path) for path in args.runs]
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(row["passed"] for row in results) else 1)
