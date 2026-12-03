"""Collect additional full-approach branches and run scene-paired gain experiments."""

from concurrent.futures import ProcessPoolExecutor
import fcntl
from itertools import product

from .casa_episode import DATA
from .drawer_event_g import OUT as NEAR, branch_path
from .drawer_pilot import OUT as PILOT, SPEEDS, TASK, environment, save
from .drawer_report import read
from .drawer_window_sweep import OUT as WINDOWS, collect_full_branch


OUT = PILOT / "paired_gain_m8"


def design():
    previous = read(WINDOWS / "design.json")
    fit = sorted({d for split in previous["fit"].values() for ids in split.values() for d in ids})
    repeat = previous["heldout"]
    # Earlier event-head calibration scenes have never trained these outcome models.
    extra = read(NEAR / "design.json")["calibration"]
    available = {int(p.name.split("_")[-1]) for p in (DATA / TASK / "extras").glob("episode_*")}
    fresh = sorted(available.difference(fit, repeat, extra))
    if list(map(len, (fit, repeat, extra, fresh))) != [43, 20, 20, 20] or len(available) != 103:
        raise ValueError("Unexpected drawer partitions")
    return dict(
        task=TASK,
        fit=fit,
        extra_train=extra,
        repeat_test=repeat,
        new_test=fresh,
        seed_splits=previous["fit"],
        seeds=previous["seeds"],
        budgets=previous["budgets"],
        speeds=list(SPEEDS),
        model_horizon=8,
        carry_speed=1.25,
        decision="One choice at approach entry, held to first gripper close. Other phases follow approach_windows_m8.",
        data="Original 43 and repeat test 20 use existing full-approach branches. All four speeds are run for every additional scene with no filtering by outcome.",
        validation="Leave one of the original 43 scenes out of all fits and scaling. Fit on 43 or 63, then evaluate separately on repeat and new full-approach test groups. Also replay original initial 8 + 4/8 budget and frozen f.",
        estimators="Original binary logistic and tracking policies. Paired ridge on Y(action)-Y(nominal) using the original clipped inputs, a training-scaled distance ablation, then two reference-path features. An additional logistic comparator maximizes predicted success.",
        inputs="Paired models use a separate ridge per accelerated candidate, with intercept and the existing point-forecast inputs. The scaled variant replaces clipped distance coordinates and norm with fold-standardized values. The path variant adds final 20 reference frame increments of relative movement: total length and mean inter-segment turn angle. Geometry is available at entry.",
        objective="Per-speed ridge sum of squared errors + squared slope norm; intercept unpenalized, nominal gain exactly zero. Highest predicted gain wins, then fastest scheduled time, then lower speed. No threshold search.",
        f="Original frozen m=8 snapshots for per-seed evaluations. Pooled comparisons refit f on original nominal trajectories only, excluding the validation scene in each fold. Extra scenes update outcome heads only.",
        primary="Paired rescues and losses versus 1x; net gains/losses, total success, simulated seconds per success, and scene-paired exploratory uncertainty.",
    )


def extra_path(demo, index):
    return OUT / "full_approach" / f"d{demo}" / f"speed{index}.json"


def collect(job):
    demo, index = job
    near = branch_path(demo, 0)
    collect_full_branch(demo, index, extra_path(demo, index), near if near.exists() else None)


def run():
    workers = environment()
    protocol = design()
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = OUT / "design.json"
        if manifest.exists() and read(manifest) != protocol:
            raise ValueError("Saved paired-gain design differs")
        save(manifest, protocol)
        jobs = list(product(protocol["extra_train"] + protocol["new_test"], range(len(SPEEDS))))
        print(f"Collecting {len(jobs)} matched branches", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(collect, jobs), 1):
                if i % 20 == 0:
                    print(f"{i}/{len(jobs)}", flush=True)
        from .drawer_gain_report import evaluate

        evaluate(protocol)


if __name__ == "__main__":
    run()
