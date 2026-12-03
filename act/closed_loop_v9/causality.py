"""Causal boundaries shared by the live runner and tests."""

import math
from pathlib import Path


def command_tick(index, hz):
    return int(math.ceil(index * 500 / hz - 1e-10))


def source_pair(phase, length):
    if not math.isfinite(phase) or phase < 0 or phase >= length:
        raise ValueError("Current chunk exhausted or invalid phase")
    index = int(math.floor(phase + 1e-10))
    if index >= length:
        raise ValueError("Current chunk exhausted")
    return index, min(index + 1, length - 1)


def guarded_open(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
    mode = args[1]
    flags = args[2] if len(args) > 2 else 0
    writing = (isinstance(mode, str) and any(c in mode for c in "wax")) or (flags & 3) == 1
    if writing:
        return
    if path.name in {"actions.json", "controller_goals.json", "trace.npz"} or (
        "raw_chunks" in path.parts and path.name.startswith("chunk_")
    ):
        raise RuntimeError(
            "Causality guard: historical/future trajectory read denied: " + str(path)
        )
