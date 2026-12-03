"""Train the carry success head with one matched, single-command intervention per parent."""

import argparse
from itertools import product

import numpy as np

from .drawer_ablation import adapter
from .drawer_carry_experiment import (
    BUDGET,
    HORIZON,
    OUT as ARCHIVE,
    CarryRecorder,
    entry_fingerprint,
    experiment,
    stage,
    training_file,
)
from .drawer_carry_policy import features, model
from .drawer_event_report import logistic_fit
from .drawer_pilot import SPEEDS, replay, save
from .drawer_report import read


OUT = ARCHIVE.parent / "carry_single_command_target"
SITE_SEED = 20261124


def branch_site(demo):
    nominal = read(training_file(demo, 0))
    # Only pre-command state and the scheduled duration determine eligibility.
    eligible = [i for i, row in enumerate(nominal["rows"]) if row[5] - row[3] >= 1.25 * row[9]]
    if not eligible:
        return None
    rng = np.random.default_rng([SITE_SEED, int(demo)])
    return int(rng.choice(eligible))


class SingleCommand(CarryRecorder):
    def __init__(self, rate, index):
        super().__init__(rate)
        self.index = index
        self.fork = None
        self.next_tick = None

    def select(self, obs):
        self.sample(obs)
        if len(self.rows) == self.index:
            self.fork = entry_fingerprint(self.env, self.monitor, obs)
            return self.speed
        return 1.0

    def observe(self, obs, speed, after_xyz, after_pos, after_tick):
        if len(self.rows) == self.index:
            self.next_tick = dict(tick=after_tick, frame=after_pos, xyz=after_xyz.tolist())
        super().observe(obs, speed, after_xyz, after_pos, after_tick)


def branch_file(demo, index):
    return OUT / "training" / f"d{demo}" / f"speed{index}.json"


def collect(job):
    demo, index = job
    path = branch_file(demo, index)
    if path.exists():
        existing = read(path)
        if (existing["demo"], existing["speed"]) != (demo, SPEEDS[index]):
            raise ValueError(f"Mismatched training branch {job}")
        return
    site = branch_site(demo)
    nominal = read(training_file(demo, 0))
    policy = SingleCommand(SPEEDS[index], site)
    result = replay(adapter(), demo, carry_controller=policy)
    if policy.entry != nominal["entry"] or (policy.fork is None) != (site is None):
        raise ValueError(f"Unmatched nominal prefix in {job}")
    if site is not None and (
        policy.rows[:site] != nominal["rows"][:site]
        or policy.rows[site][:8] != nominal["rows"][site][:8]
    ):
        raise ValueError(f"Intervention states differ from the nominal trace in {job}")
    if any(r[8] != (policy.speed if i == site else 1.0) for i, r in enumerate(policy.rows)):
        raise ValueError(f"Unexpected speed outside the intervention in {job}")
    if index == 0 or site is None:
        if (result["success"], result["seconds"], policy.rows) != (
            nominal["success"],
            nominal["seconds"],
            nominal["rows"],
        ):
            raise ValueError(f"Nominal control did not reproduce in {job}")
    save(
        path,
        dict(
            demo=demo,
            speed=policy.speed,
            site=site,
            entry=policy.entry,
            fork=policy.fork,
            state=policy.rows[site][:8] if site is not None else None,
            after=policy.next_tick,
            success=result["success"],
            seconds=result["seconds"],
        ),
    )


def fit(training):
    parent_rows = []
    for demo in sorted({d for demos in training.values() for d in demos}):
        branches = [read(branch_file(demo, i)) for i in range(len(SPEEDS))]
        first = branches[0]
        if any(
            b["speed"] != rate
            or any(b[k] != first[k] for k in ("demo", "site", "entry", "fork", "state"))
            for rate, b in zip(SPEEDS, branches)
        ):
            raise ValueError(f"Unequal training branch states at {demo}")
        parent_rows.append(
            dict(
                demo=demo,
                site=first["site"],
                reached=first["entry"] is not None,
                labels=[int(b["success"]) for b in branches],
                distinct_end_frames=len({b["after"]["frame"] for b in branches if b["after"]}),
            )
        )
    save(OUT / "training_pairs.json", parent_rows)
    for seed, demos in training.items():
        xs, ys, weights, sites = [], [], [], []
        for demo in demos:
            for i, rate in enumerate(SPEEDS):
                branch = read(branch_file(demo, i))
                if branch["state"] is None:
                    continue
                if i == 0:
                    sites.append(demo)
                slip, velocity, grasped, pos, tick, end, length, previous = branch["state"]
                xs.append(
                    features(
                        round(pos * 100),
                        end * 100,
                        length,
                        slip,
                        velocity,
                        grasped,
                        round(100 * rate),
                    )
                )
                ys.append(int(branch["success"]))
                weights.append(1 / len(SPEEDS))
        original = model(int(seed))
        if not sites or original["fit_scenes"] != demos or len(demos) != 8 + BUDGET:
            raise ValueError(f"Training roster mismatch or no states for seed {seed}")
        g = logistic_fit(np.array(xs), np.array(ys), np.array(weights))
        save(
            OUT / "models" / f"s{seed}.json",
            dict(
                seed=int(seed),
                fit_scenes=demos,
                sampled=sites,
                labels=ys,
                g=g.tolist(),
                f=original["f"],
            ),
        )


def train(workers):
    _, training = experiment()
    demos = sorted({d for group in training.values() for d in group})
    sites = {str(d): branch_site(d) for d in demos}
    design = dict(
        seed=SITE_SEED,
        train=training,
        sites=sites,
        speeds=list(SPEEDS),
        horizon=HORIZON,
        additional=BUDGET,
        prefix_and_suffix=1.0,
        intervention="Exactly one native carry command",
        test="Official target human split, every available original once, native unshifted placements; "
        "seed-balanced deterministic assignment, six frozen-policy arms, no outcome filtering.",
        primary="Paired final success new vs archived g; also total simulated seconds per success. "
        "Four fixed carry speeds on identical starts. No tuning on evaluation outcomes.",
    )
    path = OUT / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Different design already recorded")
    save(path, design)
    stage(workers, collect, product(demos, range(len(SPEEDS))))
    fit(training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    train(parser.parse_args().workers)
