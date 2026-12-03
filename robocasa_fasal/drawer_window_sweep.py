"""Matched pre-close and full-approach constant-speed interventions on the drawer task."""

from concurrent.futures import ProcessPoolExecutor
import fcntl
from itertools import product

from .drawer_ablation import adapter
from .drawer_event_g import EventBranch, OUT as NEAR, branch_path
from .drawer_pilot import OUT as PILOT, SPEEDS, environment, replay, save
from .drawer_report import read


OUT = PILOT / "approach_windows_m8"


def design():
    previous = read(NEAR / "design.json")
    return dict(
        task=previous["task"],
        heldout=previous["heldout"],
        fit=previous["fit"],
        seeds=previous["seeds"],
        budgets=previous["budgets"],
        speeds=list(SPEEDS),
        forecast_horizon=8,
        carry_speed=1.25,
        other_phases_speed=1.0,
        windows=["preclose", "full_approach"],
        policies=["fixed_1", "fixed_1.25", "tracking_g", "success_g"],
        decision="Choose once on entry and hold constant until first closing command.",
        preclose="Original matched branches from ../event_g_m8. Final approach block, up to eight commands.",
        full_approach="Matched simulations from the start of the approach until the first closing command.",
        models="Frozen historical m=8 tracking f and g. Ridge-logistic success g fit separately for each window, seed and budget with official episode outcomes; four speeds share unit scene weight.",
        selection="Fastest eligible plan. Tracking uses nonnegative minimum slack in the next eight commands and falls back to nominal. Success uses predicted probability at least as high as nominal. Ascending speed breaks duration ties.",
        measures="Official success, all-attempt simulated seconds per success, heldout scenes with discordant fixed-speed outcomes, paired policy differences.",
    )


def full_path(demo, index):
    return OUT / "full_approach" / f"d{demo}" / f"speed{index}.json"


def collect(job):
    demo, index = job
    collect_full_branch(demo, index, full_path(demo, index), branch_path(demo, 0))


def collect_full_branch(demo, index, dest, nominal_reference=None):
    if dest.exists():
        return
    branch = EventBranch(SPEEDS[index], full_approach=True)
    try:
        result = replay(adapter(), demo, branch, carry=True, after_tick=branch.after_tick)
    finally:
        branch.release()
    context = branch.context
    if context is None or context["pos"] != 0 or branch.close_tick is None:
        raise ValueError(f"Incomplete approach in demo {demo}, speed index {index}")
    if context["approach_ends"][-1] != context["close"] or not all(
        pos < context["close"] and speed == SPEEDS[index] for _, pos, speed in branch.command_log
    ):
        raise ValueError(f"Unexpected approach commands in demo {demo}, speed index {index}")
    if index == 0 and nominal_reference is not None:
        near = read(nominal_reference)
        if (result["success"], result["seconds"], branch.close_tick) != (
            near["official_success"],
            near["seconds"],
            near["labels"]["closing_tick"],
        ):
            raise ValueError(f"Nominal controls differ across windows on scene {demo}")
    save(
        dest,
        dict(
            demo=demo,
            speed=SPEEDS[index],
            context=context,
            commands=branch.command_log,
            closing_tick=branch.close_tick,
            official_success=result["success"],
            seconds=result["seconds"],
        ),
    )


def run():
    workers = environment()
    protocol = design()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = OUT / "design.json"
        if manifest.exists() and read(manifest) != protocol:
            raise ValueError("Saved design differs from this run")
        save(manifest, protocol)
        train = {d for split in protocol["fit"].values() for ids in split.values() for d in ids}
        scenes = protocol["heldout"] + sorted(train)
        if len(set(scenes)) != len(scenes):
            raise ValueError("Overlapping evaluation and training scenes")
        jobs = list(product(scenes, range(len(SPEEDS))))
        print(f"Collecting {len(jobs)} full-approach branches", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count, _ in enumerate(pool.map(collect, jobs), 1):
                if count % 20 == 0 or count == len(jobs):
                    print(f"{count}/{len(jobs)}", flush=True)
        from .drawer_window_report import evaluate

        evaluate(protocol)


if __name__ == "__main__":
    run()
