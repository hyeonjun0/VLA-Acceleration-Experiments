"""Paired cabinet-to-counter pilot with the GP settings selected on the drawer."""

import argparse
from functools import lru_cache
from time import monotonic

import numpy as np

from . import drawer_mark_grasp_tradeoff as drawer
from .casa_episode import DATA, CasaEpisode
from .drawer_carry_target import originals
from .drawer_mark_grasp_timing import stage
from .drawer_pilot import save
from .drawer_report import read, write_table

trial, study, gp = drawer.trial, drawer.study, drawer.gp
TASK = "PickPlaceCabinetToCounter"
OUT = trial.OUT.parents[1] / "cabinet_mark_grasp_pilot"
ARMS = ("fixed", "drawer_gp", "cabinet_gp", "cabinet_gp_2pp")


@lru_cache(maxsize=1)
def adapter():
    trial.carry.enable_fast_scene_loading()
    return CasaEpisode(TASK, 1)


def split_cases():
    cases = originals(DATA / TASK)
    if len({c["initial_sha256"] for c in cases}) != len(cases):
        raise ValueError("Duplicate original cabinet state")
    kitchens = sorted({(c["layout"], c["style"]) for c in cases})
    order = np.random.default_rng(20261125).permutation(len(kitchens))
    train_keys = {kitchens[i] for i in order[:20]}
    training, evaluation = [], []
    for c in cases:
        if (c["layout"], c["style"]) in train_keys:
            training.append(c)
        else:
            evaluation.append(dict(c, seed=1 + len(evaluation) % 10))
    return training, evaluation


def nominal_path(ep):
    return OUT / "training" / f"{ep:06d}" / "nominal.json"


def branch_path(ep, rate):
    return nominal_path(ep).with_name(f"rate_{rate}.json")


def nominal(case):
    ep = case["episode"]
    path = nominal_path(ep)
    if path.exists():
        if read(path)["case"] != case:
            raise ValueError("Nominal scene mismatch")
        return
    p = trial.Recorder()
    score = trial.replay_to_mark(adapter(), ep, None, phase_controller=p)
    idx = trial.choose_sites(p.trace, ep).get(str(study.EXTRACT))
    save(path, dict(case=case, rows=p.trace, site=idx, score=score))


class TrainingPulse(trial.Recorder):
    def __init__(self, idx, rate, rows):
        self.idx, self.rate, self.rows = idx, rate, rows

    def select(self, obs):
        super().select(obs)
        i = len(self.trace)
        if i <= self.idx and self.current != self.rows[i][:8]:
            raise ValueError("Physical prefix changed before cabinet intervention")
        return self.rate / 100 if i == self.idx else 1.0


def branch(job):
    case, rate = job
    ep = case["episode"]
    path = branch_path(ep, rate)
    if path.exists():
        return
    original = read(nominal_path(ep))
    idx = original["site"]
    p = TrainingPulse(idx, rate, original["rows"])
    score = trial.replay_to_mark(adapter(), ep, None, phase_controller=p)
    if (
        len(p.trace) <= idx
        or p.trace[idx][0] != study.EXTRACT
        or score["goal_xy"] != original["score"]["goal_xy"]
        or any(row[8] != (rate if i == idx else 100) for i, row in enumerate(p.trace))
    ):
        raise ValueError(f"Cabinet training intervention mismatch at {ep}, {rate}")
    save(path, dict(row=p.trace[idx], score=score))


@lru_cache(maxsize=2)
def cabinet_models(fn, gn):
    xf, yf, xg, yg = [], [], [], []
    demos = []
    for case in read(OUT / "design.json")["training"]:
        ep = case["episode"]
        origin = read(nominal_path(ep))
        idx = origin["site"]
        if idx is None:
            continue
        demos.append(ep)
        for r in origin["rows"]:
            if r[0] == study.EXTRACT:
                xf.append(gp.training_input(r))
                yf.append(r[10] / 0.02)
        for rate in trial.RATES:
            out = (
                dict(row=origin["rows"][idx], score=origin["score"])
                if rate == 100
                else read(branch_path(ep, rate))
            )
            row = out["row"]
            if row[:8] != origin["rows"][idx][:8] or row[8] != rate:
                raise ValueError("Mismatched cabinet GP example")
            x = gp.training_input(row)
            xg.append(x)
            yg.append(float(out["score"]["mark_success"]) - 0.5)
            if rate > 100:
                xf.append(x)
                yf.append(row[10] / 0.02)
    return gp.ExactGP(xf, yf, fn), gp.ExactGP(xg, yg, gn), tuple(demos)


def record(case, score, fixed, policy, model):
    out = study.gp_record(case, score, fixed, policy, model)
    counts = policy.result(score)["counts"]
    if (
        any(sum(c[1:]) for phase, c in enumerate(counts) if phase != study.EXTRACT)
        or sum(counts[study.EXTRACT][1:]) > 1
    ):
        raise ValueError("Expected at most one accelerated grasp/extraction command")
    return dict(
        success=score["mark_success"],
        official=score["official_success"],
        seconds=score["seconds"],
        command=out["first_fast"],
        checks=model.checked_commands,
    )


def evaluate(case):
    ep = case["episode"]
    path = OUT / "evaluation" / f"{ep:06d}.json"
    if path.exists():
        if read(path)["case"] != case:
            raise ValueError("Evaluation checkpoint mismatch")
        return
    settings = read(OUT / "design.json")["settings"]
    main, speed = (drawer.Setting(*settings[k]) for k in ("primary", "speed"))
    fixed = trial.replay_to_mark(
        adapter(), ep, None, phase_controller=study.IsolatedPolicy(case, "fixed")
    )
    policies = {"drawer_gp": drawer.build(case, main)}
    for name, s in (("cabinet_gp", main), ("cabinet_gp_2pp", speed)):
        policies[name] = study.IsolatedPolicy(
            case,
            "grasp_first",
            horizon=s.m,
            g_std_scale=s.alpha,
            transition_margin_scale=s.kappa,
            f_beta_scale=s.beta,
            models=cabinet_models(s.f_noise, s.g_noise),
            selection="information_gain",
            full_horizon=True,
        )
    results = study.replay_gp_policies(adapter(), case, fixed, policies, record=record)
    results["fixed"] = dict(
        success=fixed["mark_success"],
        official=fixed["official_success"],
        seconds=fixed["seconds"],
        command=None,
        checks=0,
    )
    save(path, dict(case=case, arms=results))


def run(workers):
    import robocasa

    start = monotonic()
    train, test = split_cases()
    locked = read(drawer.OUT / "selection.json")["winners"]

    def setting(cap):
        m, *parameters = locked[cap].split("-")
        return [int(m), *map(float, parameters)]

    settings = dict(primary=setting("1.0"), speed=setting("2.0"))
    trial.freeze(
        OUT / "design.json",
        dict(
            task=TASK,
            training=train,
            evaluation=test,
            settings=settings,
            arms=list(ARMS),
            method="No cabinet hyperparameter tuning. Split disjoint kitchen layout/style pairs before scoring. "
            "Physical reconstruction from unique original states. Same 60ms average command, 50ms physics control, "
            "11 speeds and at most one accelerated grasp/extraction command as the drawer. "
            "Native cabinet placement on the designated counter and within 5 cm of the recorded final object XY. "
            "Fit separate exact f/g on nominal transitions and 11 single-command outcomes at a registered grasp site per training scene.",
        ),
    )
    print("Cabinet training and evaluation", len(train), len(test), flush=True)
    stage(workers, nominal, train)
    usable = [c for c in train if read(nominal_path(c["episode"]))["site"] is not None]
    stage(workers, branch, [(c, r) for c in usable for r in trial.RATES if r > 100])
    for s in settings.values():
        cabinet_models(*s[-2:])
    stage(workers, evaluate, test)
    paired, summary = [], []
    for c in test:
        batch = read(OUT / "evaluation" / f"{c['episode']:06d}.json")
        for name in ARMS:
            r = batch["arms"][name]
            cmd = r["command"] or {}
            paired.append(
                dict(
                    episode=c["episode"],
                    arm=name,
                    success=int(r["success"]),
                    seconds=r["seconds"],
                    official=int(r["official"]),
                    fixed_success=int(batch["arms"]["fixed"]["success"]),
                    fixed_seconds=batch["arms"]["fixed"]["seconds"],
                    fast_tick=cmd.get("tick"),
                    fast_rate=cmd.get("rate"),
                    checked_commands=r["checks"],
                )
            )
    write_table(OUT / "paired.csv", paired)
    for name in ARMS:
        subset = [r for r in paired if r["arm"] == name]
        total = sum(round(r["seconds"] * 20) for r in subset)
        saved = [round(r["fixed_seconds"] * 20) - round(r["seconds"] * 20) for r in subset]
        summary.append(
            dict(
                arm=name,
                n=len(subset),
                success=sum(r["success"] for r in subset),
                mean_seconds=total / (20 * len(subset)),
                mean_ms_saved=50 * sum(saved) / len(subset),
                official=sum(r["official"] for r in subset),
                gained=sum(r["success"] and not r["fixed_success"] for r in subset),
                lost=sum(r["fixed_success"] and not r["success"] for r in subset),
                accelerated=sum(r["fast_tick"] is not None for r in subset),
            )
        )
    write_table(OUT / "summary.csv", summary)
    save(
        OUT / "completed.json",
        dict(
            training_scenes_used=len(usable),
            evaluation_scenes=len(test),
            wall_seconds=monotonic() - start,
        ),
    )
    print("Cabinet results", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    run(parser.parse_args().workers)
