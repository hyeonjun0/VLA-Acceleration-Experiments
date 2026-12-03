"""Paired drawer carry-speed experiment using the frozen budget-4 approach."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import product

import numpy as np

from .drawer_ablation import adapter
from .drawer_offset_success_m8 import (
    BUDGETS,
    HORIZON,
    OUT as APPROACH,
    TRACKING,
    WINDOW,
    SuccessPolicy,
    archived_branch,
    fitted_head,
)
from .drawer_offset_sweep import DisplacedEpisode
from .drawer_pilot import SPEEDS, replay, save
from .drawer_report import read

OUT = APPROACH.parent / "object_offset_685_carry_success_m8_b4"
(BUDGET,) = BUDGETS


def experiment():
    cases = read(TRACKING / "cohort.json")
    training = {str(s): fitted_head(s, BUDGET)["fit_scenes"] for s in range(1, 11)}
    if len(cases) != 685 or len({(c["demo"], c["key"]) for c in cases}) != len(cases):
        raise ValueError("Unexpected evaluation cohort")
    splits = read(WINDOW / "design.json")["fit"]
    for s, scenes in training.items():
        if (
            scenes != splits[s]["initial"] + splits[s]["additional"][:BUDGET]
            or len(set(scenes)) != 12
        ):
            raise ValueError(f"Invalid training split for seed {s}")
    if any(c["demo"] in training[str(c["seed"])] for c in cases):
        raise ValueError("Training and evaluation overlap within a seed")
    design = dict(
        task="PickPlaceDrawerToCounter",
        cohort="../object_offset_685_fasal/cohort.json",
        approach="../object_offset_685_success_g_m8/budget_4/design.json",
        additional_scenes=BUDGET,
        horizon=HORIZON,
        speeds=SPEEDS,
        train=training,
        training="Unshifted original scenes; approach and extraction at 1x. Pair four fixed carry speeds from the same carry entry. No replacement for scenes without carry.",
        timing="50 ms control ticks, 60 ms target command period. Only CARRY can differ between arms.",
        models="Ridge transition of slip and ridge-logistic official final success fitted to carry commands. Each reached training scene has total weight one, shared equally by branches.",
        planner="Mixed eight-command plans, allow a rate when its predicted success is at least nominal, minimize elapsed plus remaining at 1.25x, check queued accelerated commands on actual state.",
        comparison="Identical frozen approach, nominal extraction and placement. Fixed carry 1.25x vs adaptive carry. Audit original approach, fixed control, and matched carry-entry state.",
        metrics="All 685 paired; also carry reached, carry success changes, commands, decision times, seconds per success and parent-cluster paired bootstrap.",
    )
    manifest = OUT / "design.json"
    if manifest.exists():
        prior = read(manifest)
        if prior != {**design, "speeds": list(SPEEDS)}:
            raise ValueError("Output folder has another experiment design")
    else:
        save(manifest, design)
    return cases, training


def entry_fingerprint(env, monitor, obs):
    from mujoco import mj_getState, mj_stateSize, mjtState

    sim = env.sim
    spec = mjtState.mjSTATE_INTEGRATION
    st = np.empty(mj_stateSize(sim.model._model, spec))
    mj_getState(sim.model._model, sim.data._data, st, spec)
    digest = hashlib.sha256()
    for value in (
        st,
        obs["xyz"],
        obs["velocity"],
        monitor.grip_origin,
        monitor.relative,
        [obs["pos"], obs["tick"], obs["end"], monitor.lost_ticks, monitor.was_closing],
    ):
        digest.update(np.ascontiguousarray(value, dtype=np.float64).tobytes())
    return dict(sha256=digest.hexdigest(), tick=int(obs["tick"]), frame=float(obs["pos"]))


class CarryRecorder:
    horizon = HORIZON

    def __init__(self, speed):
        self.speed = speed

    def reset(self, env, monitor, demo, close, length):
        self.env, self.monitor = env, monitor
        self.entry = None
        self.rows = []
        self.slip_rate = 0.0
        self.previous = 1.0

    def sample(self, obs):
        if self.entry is None:
            self.entry = entry_fingerprint(self.env, self.monitor, obs)
        self.current = (
            self.monitor.slip,
            self.slip_rate,
            bool(self.monitor.contact.grasped),
            float(obs["pos"]),
            int(obs["tick"]),
            int(obs["end"]),
            int(obs["length"]),
            self.previous,
        )

    def select(self, obs):
        self.sample(obs)
        return self.speed

    def observe(self, obs, speed, after_xyz, after_pos, after_tick):
        duration = int(after_tick - obs["tick"])
        slip = self.monitor.slip
        self.rows.append([*self.current, float(speed), duration, float(slip)])
        self.slip_rate = (slip - self.current[0]) / (0.05 * duration)
        self.previous = speed


def training_file(demo, index):
    return OUT / "training" / f"d{demo}" / f"speed{index}.json"


def collect_branch(job):
    demo, index = job
    dest = training_file(demo, index)
    if dest.exists():
        row = read(dest)
        if (row["demo"], row["index"]) != job:
            raise ValueError(f"Training checkpoint mismatch at {dest}")
        return
    recorder = CarryRecorder(SPEEDS[index])
    r = replay(adapter(), demo, carry_controller=recorder)
    save(
        dest,
        dict(
            demo=demo,
            index=index,
            entry=recorder.entry,
            rows=recorder.rows,
            success=r["success"],
            seconds=r["seconds"],
        ),
    )


def result_path(case, arm):
    return OUT / "episodes" / arm / f"d{case['demo']}" / (case["key"] + ".json")


def run_arm(case, carry_policy):
    base = archived_branch(case, 0)
    pl = base["placement"]
    wrapper = DisplacedEpisode(pl["dx_mm"], pl["dy_mm"])
    approach = SuccessPolicy(case, BUDGET)
    r = replay(wrapper, case["demo"], approach, carry_controller=carry_policy)
    if wrapper.placement != pl or not approach.checked:
        raise ValueError(f"Unmatched placement on {case}")
    counts = [approach.command_counts[round(100 * s)] for s in SPEEDS]
    old = read(APPROACH / "episodes" / f"d{case['demo']}" / f"{case['key']}_b{BUDGET}.json")
    if (old["case"], old["counts"], old["plans"], old["revoked"]) != (
        case,
        counts,
        approach.plans,
        approach.revoked,
    ):
        raise ValueError(f"Approach changed on {case}")
    return r, old


def save_arm(case, arm, policy, result):
    rates = [r[8] for r in policy.rows]
    plans = getattr(policy, "decisions", [])
    save(
        result_path(case, arm),
        dict(
            case=case,
            arm=arm,
            entry=policy.entry,
            success=result["success"],
            seconds=result["seconds"],
            counts=[rates.count(s) for s in SPEEDS],
            carry_ticks=sum(r[9] for r in policy.rows),
            plans=plans,
            revoked=getattr(policy, "revoked", 0),
        ),
    )


def completed(case, arm):
    dest = result_path(case, arm)
    if not dest.exists():
        return False
    row = read(dest)
    if row["case"] != case or row["arm"] != arm:
        raise ValueError(f"Output mismatch at {dest}")
    return True


def fixed_arm(case):
    if completed(case, "fixed"):
        return
    policy = CarryRecorder(1.25)
    r, old = run_arm(case, policy)
    if (r["success"], r["seconds"]) != (old["success"], old["seconds"]):
        raise ValueError(f"Fixed-carry control differs on {case}")
    save_arm(case, "fixed", policy, r)


def stage(workers, func, jobs):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(func, j) for j in jobs]
        try:
            for i, job in enumerate(as_completed(futures), 1):
                job.result()
                if i % 100 == 0 or i == len(futures):
                    print(f"{func.__name__} {i}/{len(futures)}", flush=True)
        except BaseException:
            for job in futures:
                job.cancel()
            raise


def run(workers):
    cases, training = experiment()
    demos = sorted({d for scenes in training.values() for d in scenes})
    stage(workers, collect_branch, product(demos, range(len(SPEEDS))))
    from .drawer_carry_policy import fit_models, adaptive_arm

    fit_models(training)
    stage(workers, fixed_arm, cases)
    stage(workers, adaptive_arm, cases)
    from .drawer_carry_report import summarize

    summarize(cases, training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
