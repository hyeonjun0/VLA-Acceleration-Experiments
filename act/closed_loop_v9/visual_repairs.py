"""Normalize invalid visual-only material values to the documented [0,1] domain."""

import numpy as np


def repair_shininess(model):
    before = model.mat_shininess.copy()
    if not np.isfinite(before).all():
        raise ValueError("Nonfinite material shininess")
    after = np.clip(before, 0.0, 1.0)
    indices = np.flatnonzero(before != after)
    model.mat_shininess[:] = after
    return [
        dict(
            index=int(i),
            name=model.material(int(i)).name,
            before=float(before[i]),
            after=float(after[i]),
        )
        for i in indices
    ]
