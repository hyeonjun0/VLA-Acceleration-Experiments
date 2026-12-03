"""Tune the transition error multiplier with the FA-SAL information objective held fixed."""

import argparse

from . import drawer_mark_grasp_information as reference
from .drawer_mark_grasp_timing import stage, summarize
from .drawer_pilot import save
from .drawer_report import read, write_table

study = reference.study
OUT = reference.OUT / "transition_margin"
SCALES = (1.0, 0.9, 0.75, 0.6, 0.5)
BASE = str(1.0)


def replay(job):
    case, scales = job
    episode = case["episode"]
    dest = OUT / "episodes" / f"{episode:06d}.json"
    batch = read(dest) if dest.exists() else dict(case=case, arms={})
    if batch["case"] != case:
        raise ValueError(f"Scene changed at episode {episode}")
    missing = [scale for scale in scales if str(scale) not in batch["arms"]]
    if missing:
        prior = read(reference.OUT / "episodes" / dest.name)
        fixed = read(study.trial.carry.case_file("target", case))
        if prior["case"] != case or fixed["case"] != case:
            raise ValueError(f"Unmatched reference at {episode}")
        policies = {
            str(scale): study.IsolatedPolicy(
                case,
                "grasp_first",
                horizon=2,
                g_std_scale=0.025,
                selection="information_gain",
                full_horizon=True,
                transition_margin_scale=scale,
            )
            for scale in missing
        }
        study.trial.carry.enable_fast_scene_loading()
        records = study.replay_gp_policies(
            study.trial.target_adapter(), case, fixed["arms"]["fixed_100"], policies
        )
        if BASE in records and records[BASE] != prior["arms"][reference.MAIN]:
            raise ValueError(f"Original information-gain policy mismatch at {episode}")
        batch["arms"].update(records)
        save(dest, batch)
    return batch["arms"]


def metrics(split, batches, scale):
    key = str(scale)
    rows = [b[key] for b in batches]
    base = [b[BASE] for b in batches]
    return dict(
        split=split,
        **summarize(key, rows),
        gains_over_prior=sum(
            r["gp_success"] and not p["gp_success"] for r, p in zip(rows, base, strict=True)
        ),
        losses_from_prior=sum(
            p["gp_success"] and not r["gp_success"] for r, p in zip(rows, base, strict=True)
        ),
    )


def run(workers):
    import robocasa

    split = reference.prepare()
    study.trial.freeze(
        OUT / "design.json",
        dict(
            cases=split,
            scales=list(SCALES),
            horizon=2,
            g_std_scale=0.025,
            model="Same fitted f and g as information_target501. All Eq.13 weights and posterior gains fixed.",
            intervention="Multiply only sqrt(beta_f)*sigma_f in the propagated error by kappa. In this m=2 study, "
            "this multiplies the complete second-step safety penalty. Full horizon and once-only grasp action.",
            selection="Maximum tuning net vs fixed 1x. Keep kappa=1 if no alternative strictly exceeds its net. "
            "Within improved ties select fewest losses, lowest mean duration, then highest kappa. "
            "Only an improved selected arm and the reference proceed to the 263 previously used validation scenes.",
        ),
    )
    for seed in {c["seed"] for cases in split.values() for c in cases}:
        study.gp.grasp_models(seed)

    tuning = stage(workers, replay, [(case, SCALES) for case in split["tuning"]])
    rows = [metrics("tuning", tuning, scale) for scale in SCALES]
    original = rows[0]
    better = [r for r in rows if r["net"] > original["net"]]
    selected = max(
        better,
        key=lambda r: (r["net"], -r["losses"], -r["mean_seconds"], float(r["arm"])),
        default=original,
    )
    study.trial.freeze(OUT / "selection.json", selected)
    write_table(OUT / "summary.csv", rows)
    print("Selected on tuning", selected, flush=True)
    if better:
        locked = (1.0, float(selected["arm"]))
        validation = stage(workers, replay, [(case, locked) for case in split["validation"]])
        for scale in locked:
            rows.extend(
                (
                    metrics("validation", validation, scale),
                    metrics("all", tuning + validation, scale),
                )
            )
        write_table(OUT / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    run(parser.parse_args().workers)
