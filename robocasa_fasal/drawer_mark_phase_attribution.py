"""Paired GP grasp interventions and the archived regression study on the 10 cm task."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import traceback

import numpy as np

from . import drawer_mark_all_phases_eval as evaluation
from . import drawer_mark_all_phases as trial
from . import drawer_mark_grasp_gp as gp
from .drawer_pilot import save
from .drawer_report import read
from .phase_safety import APPROACH, EXTRACT

OUT = trial.OUT.parent / "mark_phase_attribution"
ARMS = {
    "fixed": (None, False),
    "approach_first": (APPROACH, True),
    "approach_repeat": (APPROACH, False),
    "grasp_first": (EXTRACT, True),
    "grasp_repeat": (EXTRACT, False),
}


class Nominal:
    def reset(self, *args):
        pass

    def select(self, obs):
        return 1.0

    def observe(self, *args):
        pass


class IsolatedPolicy(evaluation.PhasePolicy):
    def __init__(
        self,
        case,
        arm,
        *,
        legacy_regression=False,
        horizon=None,
        g_std_scale=None,
        selection=gp.DEFAULT_SELECTION,
        full_horizon=None,
        models=None,
        transition_margin_scale=1.0,
        g_elapsed_ticks=False,
        f_beta_scale=1.0,
    ):
        self.active, self.once = ARMS[arm]
        self.g_elapsed_ticks = g_elapsed_ticks
        self.nominal = Nominal()
        if self.active is None or (self.active == EXTRACT and not legacy_regression):
            self.report_rates = trial.RATES
            self.once_per_phase = False
            self.policies = dict.fromkeys(range(len(trial.PHASES)), self.nominal)
            if self.active == EXTRACT:
                self.policies[EXTRACT] = gp.GraspGPPolicy(
                    case["seed"],
                    horizon=horizon,
                    g_std_scale=g_std_scale,
                    selection=selection,
                    full_horizon=full_horizon,
                    models=models,
                    transition_margin_scale=transition_margin_scale,
                    g_elapsed_ticks=g_elapsed_ticks,
                    f_beta_scale=f_beta_scale,
                )
        else:
            super().__init__(case, "dense")
            for phase in self.policies:
                if phase != self.active:
                    self.policies[phase] = self.nominal

    def reset(self, *args):
        super().reset(*args)
        self.monitor = args[1]
        self.close = None
        self.first_fast = None

    def select(self, obs):
        if self.close is None and obs["closing"]:
            self.close = dict(
                tick=obs["tick"],
                frame=obs["pos"],
                xyz=obs["xyz"].tolist(),
                distance=float(self.monitor.contact.gripper_distance),
            )
        if self.once and self.first_fast is not None:
            self.policies[self.active] = self.nominal
        if self.g_elapsed_ticks and obs["phase"] == EXTRACT:
            if self.close is None:
                raise ValueError("Missing observed first close at grasp entry")
            obs = dict(obs, first_close_tick=self.close["tick"])
        rate = super().select(obs)
        if rate > 1 and self.first_fast is None:
            self.first_fast = dict(tick=obs["tick"], frame=obs["pos"], rate=rate)
        return rate

    def result(self, score):
        return dict(
            **super().result(score),
            first_close=self.close,
            first_fast=self.first_fast,
            grasped=self.monitor.grip_origin is not None,
            exited=bool(self.monitor.exited),
        )


class SharedReplay:
    """Fork when policies first request different actions, including within child groups."""

    horizon = 8

    def __init__(self, case, *, policies=None):
        self.group = (
            {name: IsolatedPolicy(case, name) for name in ARMS} if policies is None else policies
        )
        self.child = False

    def reset(self, *args):
        for policy in self.group.values():
            policy.reset(*args)

    def select(self, obs):
        groups = defaultdict(dict)
        for name, policy in self.group.items():
            groups[policy.select(obs)][name] = policy
        choices = list(groups.items())
        for rate, group in choices[1:]:
            pid = os.fork()
            if pid == 0:
                self.child = True
                self.group = group
                return rate
            _, status = os.waitpid(pid, 0)
            if status:
                raise RuntimeError(
                    f"Intervention replay failed for {list(group)} at {obs['tick']}, status {status}"
                )
        rate, self.group = choices[0]
        return rate

    def observe(self, *args):
        for policy in self.group.values():
            policy.observe(*args)


def evaluate(case):
    dest = OUT / "episodes" / f"{case['episode']:06d}.json"
    model_hash = evaluation.load_seed(case["seed"])[1]
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["model_hash"] != model_hash or set(row["arms"]) != set(ARMS):
            raise ValueError(f"Invalid checkpoint {dest}")
        return
    trial.carry.enable_fast_scene_loading()
    base = trial.target_adapter()
    recorder = SharedReplay(
        case, policies={n: IsolatedPolicy(case, n, legacy_regression=True) for n in ARMS}
    )
    with TemporaryDirectory(prefix="phase_attribution_") as temp:
        try:
            score = trial.replay_to_mark(base, case["episode"], None, phase_controller=recorder)
            for name, policy in recorder.group.items():
                save(Path(temp) / f"{name}.json", policy.result(score))
            if recorder.child:
                os._exit(0)
            arms = {name: read(Path(temp) / f"{name}.json") for name in ARMS}
        except BaseException:
            if recorder.child:
                traceback.print_exc()
                os._exit(1)
            raise

    archived = read(trial.carry.case_file("target", case))
    full = read(evaluation.dest_for("target", case))
    if (
        archived["case"] != case
        or full["case"] != case
        or full["model_hash"] != model_hash
        or any(arms["fixed"][k] != archived["arms"]["fixed_100"][k] for k in trial.SCORE_KEYS)
    ):
        raise ValueError("Archived nominal or trained model mismatch")
    identical = {}
    for name, (phase, once) in ARMS.items():
        result = arms[name]
        counts = [sum(c[1:]) for c in result["counts"]]
        if (
            result["goal_xy"] != arms["fixed"]["goal_xy"]
            or any(n for i, n in enumerate(counts) if i != phase)
            or (once and sum(counts) > 1)
        ):
            raise ValueError(f"Invalid intervention {case}/{name}")
        if name.startswith("grasp") and result["first_close"] != arms["fixed"]["first_close"]:
            raise ValueError("Pre-grasp nominal prefix changed")
        if result["trace"] in identical and result != identical[result["trace"]]:
            raise ValueError("Identical actions produced different outcomes")
        identical[result["trace"]] = result
    for prefix in ("approach", "grasp"):
        if arms[prefix + "_first"]["first_fast"] != arms[prefix + "_repeat"]["first_fast"]:
            raise ValueError("Single and repeated policies differ before first accelerated command")
    if case["episode"] == 0:
        for name in ARMS:
            policy = IsolatedPolicy(case, name, legacy_regression=True)
            score = trial.replay_to_mark(base, case["episode"], None, phase_controller=policy)
            if policy.result(score) != arms[name]:
                raise ValueError(f"Independent replay mismatch for {name}")
    save(dest, dict(case=case, model_hash=model_hash, arms=arms))


def run_legacy(workers):
    import robocasa

    cases = evaluation.evaluation_cases()["target"]
    trial.freeze(
        OUT / "design.json",
        dict(
            cases=cases,
            arms=ARMS_AS_JSON,
            source=trial.OUT.name,
            rates=list(trial.RATES),
            command_ms=60,
            control_ms=50,
            horizon=8,
            comparison="Frozen 11-rate heads. Change only approach or only grasp/extraction and run the rest at 1x. Compare one versus all selected fast commands in the same phase.",
            first_command="First command for which the frozen policy selects a speed above 1x.",
            diagnostics="First closing hand-object vector and distance, measured grasp and drawer exit, official placement and radial target success.",
        ),
    )
    trial.carry.exact_plan(
        0, 0, 0.0, 0.0, 100, 1, True, 60, np.asarray(trial.RATES), np.zeros(12), np.zeros(12), 8
    )
    trial.stage(workers, evaluate, cases)
    from .drawer_mark_phase_attribution_report import summarize

    summarize()


ARMS_AS_JSON = {k: list(v) for k, v in ARMS.items()}


def gp_record(case, result, fixed, policy, model):
    demo = case["episode"]
    if result["goal_xy"] != fixed["goal_xy"]:
        raise ValueError(f"Unmatched placement target for episode {demo}")
    if policy.first_fast is None and any(result[k] != fixed[k] for k in trial.SCORE_KEYS):
        raise ValueError(f"Nominal replay mismatch for episode {demo}")
    distance = policy.close["distance"] if policy.close else None
    gate = distance is not None and distance >= 0.05
    if policy.first_fast and (not policy.close or policy.first_fast["tick"] < policy.close["tick"]):
        raise ValueError("Distance gate must precede any intervention")
    extra = (
        dict(
            competitive_decisions=model.competitive_decisions,
            nonfastest_decisions=model.nonfastest_decisions,
            first_fast_acquisition=model.first_fast_acquisition,
        )
        if model.selection == "information_gain"
        else {}
    )
    return dict(
        episode=demo,
        seed=case["seed"],
        initial_sha256=case["initial_sha256"],
        first_close_distance_m=distance,
        first_fast=policy.first_fast,
        checked_commands=model.checked_commands,
        fast_passed_first_step=model.fast_passed_first_step,
        max_first_step_fast_lcb=model.max_first_step_fast_lcb,
        fixed_success=fixed["mark_success"],
        gp_success=result["mark_success"],
        gated_gp_success=(result if gate else fixed)["mark_success"],
        fixed_seconds=fixed["seconds"],
        gp_seconds=result["seconds"],
        **extra,
    )


def evaluate_gp(job):
    """Evaluate the default single policy and return the original episode record."""
    split, case = job
    return evaluate_gp_horizons((split, case, (gp.HORIZON,)))[gp.HORIZON]


def evaluate_gp_horizons(
    job,
    *,
    g_std_scale=None,
    selection=gp.DEFAULT_SELECTION,
    f_beta_scale=1.0,
    transition_margin_scale=1.0,
):
    split, case, horizons = job
    demo = case["episode"]
    if split == "mark_holdout" and demo in gp.grasp_models(case["seed"])[2]:
        raise ValueError(f"Training overlap at {split}/{demo}")
    trial.carry.enable_fast_scene_loading()
    base = trial.target_adapter() if split == "target" else trial.adapter()
    reference = read(trial.carry.case_file(split, case))
    if case != reference["case"]:
        raise ValueError(f"Unmatched episode {split}/{demo}")
    fixed = reference["arms"]["fixed_100"]
    policies = {
        m: IsolatedPolicy(
            case,
            "grasp_first",
            horizon=m,
            g_std_scale=g_std_scale,
            selection=selection,
            f_beta_scale=f_beta_scale,
            transition_margin_scale=transition_margin_scale,
        )
        for m in horizons
    }
    return replay_gp_policies(base, case, fixed, policies)


def replay_gp_policies(base, case, fixed, policies, *, record=gp_record):
    demo = case["episode"]
    models = {m: p.policies[EXTRACT] for m, p in policies.items()}
    if len(policies) == 1:
        (m,) = policies
        result = trial.replay_to_mark(base, demo, None, phase_controller=policies[m])
        return {m: record(case, result, fixed, policies[m], models[m])}

    # Share physics while every controller sends the same command. SharedReplay
    # forks the complete simulator and controller state at the first different rate.
    group = SharedReplay(case, policies=policies)
    with TemporaryDirectory(prefix="grasp_gp_horizons_") as temporary:
        try:
            result = trial.replay_to_mark(base, demo, None, phase_controller=group)
            for m, policy in group.group.items():
                save(Path(temporary) / f"{m}.json", record(case, result, fixed, policy, models[m]))
            if group.child:
                os._exit(0)
            return {m: read(Path(temporary) / f"{m}.json") for m in policies}
        except BaseException:
            if group.child:
                traceback.print_exc()
                os._exit(1)
            raise


def run(
    workers,
    split="target",
    horizons=None,
    *,
    g_std_scale=None,
    selection=gp.DEFAULT_SELECTION,
    f_beta_scale=1.0,
    transition_margin_scale=1.0,
):
    from concurrent.futures import ProcessPoolExecutor
    import robocasa

    default_horizon, default_scale = gp.default_parameters(selection)
    horizons = (default_horizon,) if horizons is None else horizons
    g_std_scale = default_scale if g_std_scale is None else g_std_scale
    cohorts = evaluation.evaluation_cases()
    selected = cohorts if split == "all" else {split: cohorts[split]}
    out = OUT.with_name("mark_grasp_gp")
    if selection != "fastest":
        out = out / selection
    # Fit before forking so the workers share the read-only posterior factors.
    seeds = sorted({case["seed"] for cases in selected.values() for case in cases})
    for seed in seeds:
        gp.grasp_models(seed)
    paths = {m: out if m == gp.LEGACY_HORIZON else out / f"m{m}" for m in horizons}
    settings = dict(gp.SETTINGS)
    if selection == "fastest":
        settings["objective"] = gp.FASTEST_OBJECTIVE
    elif selection == "best_lcb":
        settings["objective"] = (
            "Highest feasible first-command safety LCB strictly above nominal; 1x fallback"
        )
    if g_std_scale != 1.0:
        paths = {m: path / f"g_std_{g_std_scale}" for m, path in paths.items()}
        settings["g_std_scale"] = g_std_scale
    for name, value in (
        ("f_beta_scale", f_beta_scale),
        ("transition_margin_scale", transition_margin_scale),
    ):
        if value != 1.0:
            paths = {m: path / f"{name}_{value}" for m, path in paths.items()}
            settings[name] = value
    for m, path in paths.items():
        trial.freeze(
            path / "design.json",
            dict(
                settings,
                horizon=m,
                cohorts=cohorts,
                gate_m=0.05,
                training=read(trial.OUT / "design.json")["training"],
            ),
        )
    evaluator = partial(
        evaluate_gp_horizons,
        g_std_scale=g_std_scale,
        selection=selection,
        f_beta_scale=f_beta_scale,
        transition_margin_scale=transition_margin_scale,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, cases in selected.items():
            rows = {m: [] for m in horizons}
            for count, scores in enumerate(
                pool.map(evaluator, ((name, case, horizons) for case in cases)), 1
            ):
                for m, record in scores.items():
                    rows[m].append(record)
                if count % 50 == 0:
                    print(f"{name} {count}/{len(cases)}", flush=True)
            for m, records in rows.items():
                summary = {}
                for arm in ("gp_success", "gated_gp_success"):
                    summary[arm] = dict(
                        success=sum(r[arm] for r in records),
                        gains=sum(r[arm] and not r["fixed_success"] for r in records),
                        losses=sum(r["fixed_success"] and not r[arm] for r in records),
                    )
                bounds = [r["max_first_step_fast_lcb"] for r in records if r["checked_commands"]]
                summary.update(
                    n=len(records),
                    fixed_success=sum(r["fixed_success"] for r in records),
                    accelerated=sum(r["first_fast"] is not None for r in records),
                    checked_commands=sum(r["checked_commands"] for r in records),
                    fast_passed_first_step=sum(r["fast_passed_first_step"] for r in records),
                    max_first_step_fast_lcb=max(bounds, default=None),
                )
                save(paths[m] / f"{name}.json", dict(summary=summary, episodes=records))
                print(name, m, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--split", choices=("all", "target", "mark_holdout"), default=None)
    parser.add_argument(
        "--selection",
        choices=("information_gain", "fastest", "best_lcb"),
        default=gp.DEFAULT_SELECTION,
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        metavar="M",
        help="GP lookahead lengths in commands (information gain: 2; older rules: 8).",
    )
    parser.add_argument(
        "--g-std-scale",
        type=float,
        help="Safety GP SD multiplier (information gain: 0.025; older rules: 1).",
    )
    parser.add_argument(
        "--f-beta-scale",
        type=float,
        default=1.0,
        help="Multiplier on beta_f in the rollout and acquisition.",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=1.0,
        help="Extra multiplier on the transition error in the safety check.",
    )
    parser.add_argument(
        "--legacy-regression",
        action="store_true",
        help="Reproduce the archived ridge/logistic phase attribution study.",
    )
    args = parser.parse_args()
    if args.horizons and (
        any(m < 1 for m in args.horizons) or len(set(args.horizons)) != len(args.horizons)
    ):
        parser.error("--horizons requires distinct positive integers")
    if args.g_std_scale is not None and (not np.isfinite(args.g_std_scale) or args.g_std_scale < 0):
        parser.error("--g-std-scale must be finite and nonnegative")
    if any(not np.isfinite(x) or x < 0 for x in (args.f_beta_scale, args.kappa)):
        parser.error("--f-beta-scale and --kappa must be finite and nonnegative")
    if args.legacy_regression and (args.f_beta_scale, args.kappa) != (1.0, 1.0):
        parser.error("--f-beta-scale and --kappa apply to the GP study")
    if args.legacy_regression and args.g_std_scale not in (None, 1.0):
        parser.error("--g-std-scale applies to the GP study")
    if args.legacy_regression and args.horizons not in (None, [gp.LEGACY_HORIZON]):
        parser.error("--horizons applies to the GP study")
    if args.legacy_regression:
        if args.split not in (None, "all"):
            parser.error("--split applies to the GP study")
        run_legacy(args.workers)
    else:
        run(
            args.workers,
            args.split or "target",
            args.horizons,
            g_std_scale=args.g_std_scale,
            selection=args.selection,
            f_beta_scale=args.f_beta_scale,
            transition_margin_scale=args.kappa,
        )
