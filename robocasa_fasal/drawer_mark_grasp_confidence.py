"""Fine joint tuning of both GP confidence widths and the m=2 transition margin."""

import argparse
from collections import defaultdict
from itertools import product
from math import sqrt
from statistics import mean
from time import monotonic

import numpy as np

from . import drawer_mark_grasp_information as reference
from . import drawer_mark_grasp_margin as margin
from .drawer_mark_grasp_timing import stage
from .drawer_pilot import save
from .drawer_report import read, write_table

study = reference.study
gp, trial = study.gp, study.trial
OUT = reference.OUT / "fine_confidence_m2"
ALPHAS = tuple(i / 10000 for i in range(150, 351, 25))
KAPPAS = tuple(i / 1000 for i in range(900, 1101, 25))
BETA_SCALES = (0.81, 0.9025, 1.0, 1.1025, 1.21)
GRID = tuple(product(ALPHAS, KAPPAS, BETA_SCALES))
CONTROLS = tuple((0.025, 1 / sqrt(b), b) for b in BETA_SCALES if b != 1.0)
SETTINGS = GRID + CONTROLS
BASE = SETTINGS.index((0.025, 1.0, 1.0))


class GridProbe(gp.GraspGPPolicy):
    """Compare settings on the common 1x prefix before their sole accelerated command."""

    def __init__(self, seed, indices, *, settings=SETTINGS):
        super().__init__(seed, horizon=2, g_std_scale=0.025, selection="information_gain")
        alpha, kappa, beta = np.asarray([settings[i] for i in indices]).T
        self.g_widths = alpha * self.width
        self.f_widths = np.sqrt(beta) * self.width
        self.error_widths = kappa * self.f_widths
        self.g_weights, self.f_weights = gp.acquisition_weights(
            self.g.mean_lipschitz, self.g_widths, self.f_widths, 2
        )
        self.commands = [None] * len(indices)
        self.pending = np.arange(len(indices))

    def choose(self, obs, measured, drift, grasped):
        pending = self.pending
        if not len(pending):
            return 1.0
        # Any candidate reaching the second command used its entire first hold.
        holds = gp.plan_control_ticks(obs["tick"], gp.PERIOD, 2)
        frame = round(obs["pos"] * 100)
        fits = frame + self.rates * holds[0] < obs["end"] * 100
        rates = self.rates[fits]
        if not np.any(rates > 100):
            return 1.0
        first = gp.inputs(
            measured, drift, grasped, frame / 100.0, obs["end"], obs["length"], rates, holds[0]
        )
        mu1, sd1 = self.g.predict(first)
        gw = self.g_widths[pending, None]
        feasible = mu1 - gw * sd1 >= 0.0
        if not np.any(feasible[:, rates > 100]):
            return 1.0

        after, sigma = self.f.predict(first)
        after = np.maximum(0.0, after)
        next_frame = (frame + rates * holds[0]) / 100.0
        second = gp.inputs(
            after,
            4.0 * (after - measured) / holds[0],
            grasped,
            next_frame,
            obs["end"],
            obs["length"],
            100,
            holds[1],
        )
        mu2, sd2 = self.g.predict(second)
        error = self.error_widths[pending, None] * sigma
        radius = np.hypot(error, 4.0 * error / holds[0])
        feasible &= mu2 - gw * sd2 >= (self.g.mean_lipschitz + gw) * radius
        if not np.any(feasible[:, rates > 100]):
            return 1.0

        used = feasible.any(axis=0)
        paths = np.stack((first[used], second[used]), axis=1)
        ig_g = self.g.path_information_gain(paths)
        ig_f = self.f.path_information_gain(paths)
        scores = self.g_weights[pending, None] * np.sqrt(ig_g) + self.f_weights[
            pending, None
        ] * np.sqrt(ig_f)
        allowed = feasible[:, used]
        selected = rates[used][np.argmax(np.where(allowed, scores, -np.inf), axis=1)]
        fast = allowed.any(axis=1) & (selected > 100)
        for i, rate in zip(pending[fast], selected[fast], strict=True):
            self.commands[i] = (int(obs["tick"]), int(rate))
        self.pending = pending[~fast]
        return 1.0


def native_command(row):
    action = row["first_fast"]
    return None if action is None else (action["tick"], round(100 * action["rate"]))


def evaluate(job, *, settings=SETTINGS, output=OUT):
    case, indices = job
    ep = case["episode"]
    path = output / "episodes" / f"{ep:06d}.json"
    if path.exists():
        batch = read(path)
        if batch["case"] != case or batch["indices"] != list(indices):
            raise ValueError(f"Incompatible checkpoint for scene {ep}")
        return batch

    fixed_record = read(trial.carry.case_file("target", case))
    if fixed_record["case"] != case:
        raise ValueError(f"Fixed control scene mismatch: {ep}")
    fixed = fixed_record["arms"]["fixed_100"]
    trial.carry.enable_fast_scene_loading()
    simulator = trial.target_adapter()
    nominal = study.IsolatedPolicy(case, "grasp_first")
    probe = GridProbe(case["seed"], indices, settings=settings)
    nominal.policies[study.EXTRACT] = probe
    result = trial.replay_to_mark(simulator, ep, None, phase_controller=nominal)
    if any(result[k] != fixed[k] for k in trial.SCORE_KEYS):
        raise ValueError(f"Unmatched nominal simulator path: {ep}")

    groups = defaultdict(list)
    for index, command in zip(indices, probe.commands, strict=True):
        groups[command].append(index)
    # Simulate a canonical policy for every distinct command (also for 1x).
    # All other configurations in the group execute the same physical action stream.
    policies = {}
    for members in groups.values():
        alpha, kappa, beta = settings[members[0]]
        policies[members[0]] = study.IsolatedPolicy(
            case,
            "grasp_first",
            horizon=2,
            g_std_scale=alpha,
            transition_margin_scale=kappa,
            f_beta_scale=beta,
            full_horizon=True,
            selection="information_gain",
        )
    records = study.replay_gp_policies(simulator, case, fixed, policies)
    outcomes = []
    outcome_ids = {}
    for command, members in groups.items():
        row = records[members[0]]
        if native_command(row) != command:
            raise ValueError(
                f"Scalar and batched policies disagree at {ep} for {settings[members[0]]}"
            )
        outcome_ids[command] = len(outcomes)
        outcomes.append(
            dict(
                command=command,
                success=row["gp_success"],
                seconds=row["gp_seconds"],
                representative=members[0],
            )
        )

    batch = dict(
        case=case,
        fixed_success=fixed["mark_success"],
        fixed_seconds=fixed["seconds"],
        indices=list(indices),
        choices=[outcome_ids[c] for c in probe.commands],
        outcomes=outcomes,
    )
    archived = read(reference.OUT / "episodes" / path.name)
    if archived["case"] != case:
        raise ValueError(f"Original GP scene mismatch: {ep}")
    controls = {settings.index((0.025, 1.0, 1.0)): archived["arms"][reference.MAIN]}
    margin_path = margin.OUT / "episodes" / path.name
    margin_setting = (0.025, 0.9, 1.0)
    if margin_setting in settings and margin_path.exists():
        old_margin_index = settings.index(margin_setting)
        if old_margin_index in indices:
            controls[old_margin_index] = read(margin_path)["arms"]["0.9"]
    for index, previous in controls.items():
        if index in indices:
            outcome = outcomes[batch["choices"][indices.index(index)]]
            if (outcome["command"], outcome["success"], outcome["seconds"]) != (
                native_command(previous),
                previous["gp_success"],
                previous["gp_seconds"],
            ):
                raise ValueError(f"Archived reference mismatch at {ep} for {settings[index]}")
    save(path, batch)
    return batch


def metrics(label, batches, indices):
    rows = []
    for offset, index in enumerate(indices):
        alpha, kappa, beta = SETTINGS[index]
        prior_success = [b["fixed_success"] for b in batches]
        outcomes = [b["outcomes"][b["choices"][offset]] for b in batches]
        gains = sum(
            out["success"] and not old for out, old in zip(outcomes, prior_success, strict=True)
        )
        losses = sum(
            old and not out["success"] for out, old in zip(outcomes, prior_success, strict=True)
        )
        rows.append(
            dict(
                split=label,
                index=index,
                alpha_g=alpha,
                kappa=kappa,
                f_beta_scale=beta,
                effective_margin=kappa * sqrt(beta),
                n=len(batches),
                success=sum(o["success"] for o in outcomes),
                mean_seconds=mean(o["seconds"] for o in outcomes),
                gains=gains,
                losses=losses,
                net=gains - losses,
                accelerated=sum(o["command"] is not None for o in outcomes),
                fixed_success=sum(prior_success),
                fixed_mean_seconds=mean(b["fixed_seconds"] for b in batches),
                total_ticks=sum(round(20 * o["seconds"]) for o in outcomes),
            )
        )
    return rows


def run(workers):
    import robocasa

    start = monotonic()
    split = reference.prepare()
    design = dict(
        cases=split,
        grid=dict(alpha=list(ALPHAS), kappa=list(KAPPAS), f_beta_scale=list(BETA_SCALES)),
        settings=list(map(list, SETTINGS)),
        reference=BASE,
        horizon=2,
        f_beta="Multiply beta_f itself by s; use sqrt(s)*sqrt(beta_f) in both transition error and Eq.13 acquisition.",
        control="Four supplementary kappa*sqrt(s)=1 controls at alpha_g=.025, in addition to the reference.",
        procedure="Use fixed original exact GPs, original observations and official marked success. One accelerated grasp command per case. Group identical (first accelerated native tick, rate) on the all-nominal path. Verify one full scalar policy per distinct command in native physics.",
        selection="Maximize tuning (gains-losses) vs fixed 1x. Keep original if none beats +1. Among improving ties minimize losses then total native ticks then distance in grid increments to reference then index. Freeze before the previously used 263-scene validation.",
    )
    trial.freeze(OUT / "design.json", design)
    for seed in {c["seed"] for cases in split.values() for c in cases}:
        gp.grasp_models(seed)
    indices = tuple(range(len(SETTINGS)))
    tuning = stage(workers, evaluate, [(c, indices) for c in split["tuning"]])
    rows = metrics("tuning", tuning, indices)
    base = rows[BASE]
    if (base["n"], base["gains"], base["losses"]) != (238, 1, 0):
        raise ValueError("Original reference did not reproduce")

    def rank(row):
        distance = (
            abs(row["alpha_g"] - 0.025) / 0.0025
            + abs(row["kappa"] - 1) / 0.025
            + abs(sqrt(row["f_beta_scale"]) - 1) / 0.05
        )
        return -row["net"], row["losses"], row["total_ticks"], distance, row["index"]

    improved = [r for r in rows if r["net"] > base["net"]]
    selected = min(improved, key=rank) if improved else base
    winner = selected["index"]
    trial.freeze(OUT / "selection.json", selected)
    write_table(OUT / "tuning.csv", rows)
    print("Selected before validation", selected, flush=True)
    locked = (BASE, winner) if winner != BASE else (BASE,)
    summary = [rows[i] for i in locked]
    cohorts = [("tuning", tuning, indices)]
    if improved:
        validation = stage(workers, evaluate, [(c, locked) for c in split["validation"]])
        summary.extend(metrics("validation", validation, locked))
        tuning_locked = [dict(b, choices=[b["choices"][i] for i in locked]) for b in tuning]
        summary.extend(metrics("all", tuning_locked + validation, locked))
        cohorts.append(("validation", validation, locked))
    write_table(OUT / "summary.csv", summary)
    pairs = []
    for label, batches, order in cohorts:
        for b in batches:
            for index in locked:
                out = b["outcomes"][b["choices"][order.index(index)]]
                tick, rate = out["command"] or (None, 100)
                pairs.append(
                    dict(
                        split=label,
                        episode=b["case"]["episode"],
                        index=index,
                        success=out["success"],
                        seconds=out["seconds"],
                        fixed_success=b["fixed_success"],
                        fixed_seconds=b["fixed_seconds"],
                        tick=tick,
                        rate=rate / 100.0,
                    )
                )
    write_table(OUT / "paired.csv", pairs)
    print("Completed in wall seconds", round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
