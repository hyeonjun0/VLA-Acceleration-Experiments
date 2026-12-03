"""Wall-clock-budgeted GP FA-SAL hyperparameter experiment on the official 501 originals."""

import argparse
import os
import signal
import subprocess
import sys
import time
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.stats import qmc

from . import drawer_mark_grasp_time_sweep as previous
from .drawer_mark_grasp_timing import stage
from .drawer_pilot import save
from .drawer_report import read, write_table

ref = previous.ref
study, gp, trial = ref.study, ref.study.gp, ref.study.trial
OUT = ref.OUT / "grasp_time_tradeoff_380min"
MINUTES = 380
VALIDATION_MINUTES = 45
CAPS = (0.5, 1.0, 2.0)
DRAW_SEED = 20261125
WIDTH = 8


class Setting(NamedTuple):
    m: int
    alpha: float
    kappa: float
    beta: float
    f_noise: float
    g_noise: float

    @property
    def key(self):
        return "-".join(map(str, self))


def standard(m, alpha, kappa=1.0, beta=1.0):
    return Setting(m, float(alpha), float(kappa), float(beta), 0.03, 0.5)


REFERENCE = standard(2, 0.075, 0.5, 0.25)
ORIGINAL = standard(2, 0.025)


@lru_cache(maxsize=48)
def noise_model(seed, name, noise):
    f, g, demos = gp.grasp_models(seed)
    model = f if name == "f" else g
    return (
        model
        if noise == (gp.SETTINGS["f_noise_sd"] if name == "f" else gp.SETTINGS["g_noise_sd"])
        else gp.ExactGP(model.x, model.y, noise)
    )


def build(case, setting):
    seed = case["seed"]
    models = (
        noise_model(seed, "f", setting.f_noise),
        noise_model(seed, "g", setting.g_noise),
        gp.grasp_models(seed)[2],
    )
    return study.IsolatedPolicy(
        case,
        "grasp_first",
        horizon=setting.m,
        g_std_scale=setting.alpha,
        transition_margin_scale=setting.kappa,
        f_beta_scale=setting.beta,
        models=models,
        selection="information_gain",
        full_horizon=True,
    )


def archive_row(row):
    cmd = row["command"]
    return [int(row["success"]), round(20 * row["seconds"]), list(cmd) if cmd else None]


def old_best(case):
    b = read(previous.OUT / "episodes" / f"{case['episode']:06d}.json")
    if b["case"] != case:
        raise ValueError("Previous GP original differs")
    offset = b["indices"].index(previous.SETTINGS.index(tuple(REFERENCE[1:4])))
    return archive_row(b["outcomes"][b["choices"][offset]])


def compact(case, score, fixed, policy, model):
    row = study.gp_record(case, score, fixed, policy, model)
    counts = policy.result(score)["counts"]
    if (
        any(sum(c[1:]) for i, c in enumerate(counts) if i != study.EXTRACT)
        or sum(counts[study.EXTRACT][1:]) > 1
    ):
        raise ValueError("Grasp-only intervention contract changed")
    return archive_row(
        dict(
            success=row["gp_success"],
            seconds=row["gp_seconds"],
            command=previous.confidence.native_command(row),
        )
    )


def evaluate(job):
    case, configs, directory = job
    path = OUT / directory / f"{case['episode']:06d}.json"
    if path.exists():
        b = read(path)
        if b["case"] != case or set(b["arms"]) != {s.key for s in configs}:
            raise ValueError(f"Invalid checkpoint at {path}")
        return
    fixed = read(trial.carry.case_file("target", case))
    if fixed["case"] != case:
        raise ValueError("Fixed control does not match scene")
    trial.carry.enable_fast_scene_loading()
    arms = study.replay_gp_policies(
        trial.target_adapter(),
        case,
        fixed["arms"]["fixed_100"],
        {s.key: build(case, s) for s in configs},
        record=compact,
    )
    if REFERENCE.key in arms and arms[REFERENCE.key] != old_best(case):
        raise ValueError(f"Reference did not reproduce in {path}")
    save(path, dict(case=case, arms=arms))


def begin():
    split = ref.prepare()
    trial.freeze(
        OUT / "design.json",
        dict(
            cases=split,
            minutes=MINUTES,
            validation_reserve_minutes=VALIDATION_MINUTES,
            scopes="Official 501, original fixed human path, maximum one accelerated command in grasp/extraction. Two exact GPs on original training observations. Same 11 actions and Eq.13. No intervention in other phases.",
            reference=REFERENCE._asdict(),
            loss_caps_pct_points=list(CAPS),
            primary_cap=1.0,
            policy="Minimize paired mean native seconds including failures subject to absolute success-rate loss versus the fastest published 466/501 GP. Floor the allowed integer loss on each split. Additional sensitivity at 0.5 and 2 points. Within ties prefer more successes, less common-success time, then deterministic configuration key. Retain reference if no time improvement.",
            schedule="Start with the 2366 archived m=2 confidence settings and previous horizon controls. New native batches use m=1 through 4, confidence scales and GP likelihood standard deviations. Batches complete on all 238 or do not enter ranking. Lock a tuning-ranked shortlist once, then evaluate it in order on the previously used 263; no reselection from validation. Partial batches excluded. More ranked runners-up serve as sensitivity checks while time remains.",
            designs="Fixed anchor panel, then seeded scrambled Sobol exploration in log space over original controls and around the timing frontier; every third post-anchor batch refines the current tuning leaders. Likelihood changes refit the same squared-exponential GP on identical training observations.",
            training=read(trial.OUT / "design.json")["training"],
            seed=DRAW_SEED,
        ),
    )
    timepath = OUT / "clock.json"
    if not timepath.exists():
        start = time.time()
        save(
            timepath,
            dict(
                start_epoch=start,
                deadline_epoch=start + 60 * MINUTES,
                validation_epoch=start + 60 * (MINUTES - VALIDATION_MINUTES),
            ),
        )
    return split, read(timepath)


ANCHORS = (
    REFERENCE,
    ORIGINAL,
    standard(1, 0.025),
    standard(3, 0.025),
    standard(4, 0.025),
    standard(2, 0.02, 0.35, 0.25),
    Setting(2, 0.04, 0.35, 0.5, 0.015, 0.25),
    Setting(3, 0.05, 0.16, 0.25, 0.015, 0.35),
)


def native_panel(workers, split, settings, directory):
    trial.freeze(OUT / directory / "settings.json", [list(s) for s in settings])
    stage(workers, evaluate, [(c, settings, directory) for c in split])
    trial.freeze(OUT / directory / "complete.json", dict(scenes=len(split), settings=len(settings)))


def initialize(workers):
    import robocasa

    split, clock = begin()
    print("Experiment clock", clock, flush=True)
    for seed in sorted({c["seed"] for c in split["tuning"]}):
        gp.grasp_models(seed)
    native_panel(workers, split["tuning"], ANCHORS, "tuning/b0000")


def load_archives(cases):
    """Read deterministic single-command outcomes for the pre-existing tuning grids."""
    settings = [standard(2, *s) for s in previous.SETTINGS]
    data = {s: [] for s in settings}
    extra = [(standard(m, a), f"ig_m{m}_a{a}") for m, a in ref.GRID]
    for s, _ in extra:
        data.setdefault(s, [])
    for case in cases:
        fname = f"{case['episode']:06d}.json"
        b = read(previous.OUT / "episodes" / fname)
        old = read(ref.OUT / "episodes" / fname)
        if b["case"] != case or old["case"] != case or b["indices"] != list(range(len(settings))):
            raise ValueError("Archive population mismatch")
        for i, choice in enumerate(b["choices"]):
            out = b["outcomes"][choice]
            data[settings[i]].append((int(out["success"]), round(20 * out["seconds"])))
        for s, name in extra:
            row = old["arms"][name]
            out = (int(row["gp_success"]), round(20 * row["gp_seconds"]))
            if s in settings:
                if data[s][-1] != out:
                    raise ValueError(f"Archive mismatch for {s}")
            else:
                data[s].append(out)
    return {s: np.asarray(v, dtype=int) for s, v in data.items()}


def read_panel(directory, cases):
    path = OUT / directory
    configs = [Setting(*v) for v in read(path / "settings.json")]
    data = {s: [] for s in configs}
    if read(path / "complete.json") != dict(scenes=len(cases), settings=len(configs)):
        raise ValueError("Incomplete panel")
    for case in cases:
        b = read(path / f"{case['episode']:06d}.json")
        if b["case"] != case:
            raise ValueError(f"Mismatched case in {path}")
        for s in configs:
            data[s].append(b["arms"][s.key][:2])
    return {s: np.asarray(v, dtype=int) for s, v in data.items()}


def merge(data, new):
    for s, v in new.items():
        if s in data and not np.array_equal(data[s], v):
            raise ValueError(f"Native and archived outcomes differ at {s}")
        data[s] = v


def measure(label, setting, arr, base):
    ref_ok, ref_ticks = base.T
    ok, ticks = arr.T
    common = (ref_ok == 1) & (ok == 1)
    saved = ref_ticks - ticks
    n = len(arr)
    return dict(
        split=label,
        setting=setting.key,
        **setting._asdict(),
        n=n,
        success=int(ok.sum()),
        mean_seconds=float(ticks.mean() / 20),
        delta_success_pp=float(100 * (ok - ref_ok).mean()),
        saved_ticks=int(saved.sum()),
        mean_ms_saved=float(saved.mean() * 50),
        gained=int(((ok == 1) & (ref_ok == 0)).sum()),
        lost=int(((ok == 0) & (ref_ok == 1)).sum()),
        common_success=int(common.sum()),
        common_ms_saved=float(saved[common].mean() * 50),
        faster=int((saved > 0).sum()),
        slower=int((saved < 0).sum()),
    )


def select_candidates(rows, cap, nbase, *, faster_only=True):
    eligible = [
        r
        for r in rows
        if r["success"] >= nbase - int(cap * r["n"] / 100)
        and (not faster_only or r["saved_ticks"] >= 0)
    ]
    return sorted(
        eligible,
        key=lambda r: (
            -r["saved_ticks"],
            -r["success"],
            -r["common_ms_saved"],
            r["setting"] != REFERENCE.key,
            r["setting"],
        ),
    )


def log_sample(x, lower, upper):
    return float(f"{lower * (upper / lower) ** x:.5g}")


def propose(index, known, leaders):
    sampler = qmc.Sobol(8, scramble=True, seed=DRAW_SEED)
    sampler.fast_forward(128 * index)
    configs = []
    for v in sampler.random(128):
        m = (1, 2, 2, 3, 4)[min(int(v[0] * 5), 4)]
        a = log_sample(v[1], 0.002, 0.8)
        k = log_sample(v[2], 0.015, 1.8)
        b = log_sample(v[3], 0.04, 4.0)
        fn, gn = (
            (0.03, 0.5)
            if v[7] < 0.30
            else (log_sample(v[4], 0.005, 0.15), log_sample(v[5], 0.10, 1.5))
        )
        if index % 3 == 0:
            lead = leaders[min(int(v[6] * len(leaders)), len(leaders) - 1)]
            m = lead.m
            a, k, b, fn, gn = [
                float(f"{np.clip(base * 2 ** ((2 * x - 1) * 1.5), lo, hi):.5g}")
                for base, x, lo, hi in zip(
                    lead[1:],
                    v[1:6],
                    (0.002, 0.015, 0.04, 0.005, 0.1),
                    (0.8, 1.8, 4.0, 0.15, 1.5),
                    strict=True,
                )
            ]
        if m == 1:
            k, b, fn = 1.0, 1.0, 0.03  # With one step only safety-GP information contributes.
        s = Setting(m, a, k, b, fn, gn)
        if s not in known and s not in configs:
            configs.append(s)
        if len(configs) == WIDTH:
            return configs
    raise RuntimeError("Could not generate a full batch")


def timed_panel(label, index, configs, workers, cutoff):
    directory = f"{label}/b{index:04d}"
    path = OUT / directory
    trial.freeze(path / "settings.json", [list(s) for s in configs])
    if (path / "complete.json").exists():
        return True
    remaining = cutoff - time.time()
    if remaining <= 0:
        return False
    with (path / "run.log").open("a", buffering=1) as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                __package__ + ".drawer_mark_grasp_tradeoff",
                "--mode",
                "panel",
                "--directory",
                directory,
                "--workers",
                str(workers),
            ],
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            returncode = proc.wait(timeout=max(0.01, cutoff - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return (path / "complete.json").exists()
    if returncode or not (path / "complete.json").exists():
        raise RuntimeError(f"Native panel failed with code {returncode}; see {path}/run.log")
    return True


def lock_order(rows, lookup, tune, base_success):
    ranks = {
        str(cap): select_candidates(rows, cap, base_success, faster_only=False) for cap in CAPS
    }
    selected = {str(cap): select_candidates(rows, cap, base_success)[0]["setting"] for cap in CAPS}
    queue = list(dict.fromkeys([REFERENCE.key, ORIGINAL.key, *selected.values()]))
    # Test alternative physically distinct tuning outcomes after the three primary choices.
    signatures = {tune[lookup[key]].tobytes() for key in queue}
    for rank in range(max(len(v) for v in ranks.values())):
        for values in ranks.values():
            if rank >= len(values):
                continue
            key = values[rank]["setting"]
            signature = tune[lookup[key]].tobytes()
            if signature not in signatures:
                signatures.add(signature)
                queue.append(key)
    # Tied tuning trajectories can diverge on other kitchens. Keep these secondary checks last.
    queued = set(queue)
    for rank in range(max(len(v) for v in ranks.values())):
        for values in ranks.values():
            if rank < len(values):
                key = values[rank]["setting"]
                if key not in queued:
                    queue.append(key)
                    queued.add(key)
    return dict(winners=selected, validation_order=queue)


def report(tune, valid, split, arms, frozen):
    summary = []
    paired = []
    all_base = np.concatenate([tune[REFERENCE], valid[REFERENCE]])
    for s in arms:
        for label, current, base in [
            ("tuning", tune[s], tune[REFERENCE]),
            ("validation", valid[s], valid[REFERENCE]),
            ("all", np.concatenate([tune[s], valid[s]]), all_base),
        ]:
            row = measure(label, s, current, base)
            row["selected_caps"] = ",".join(
                cap for cap, key in frozen["winners"].items() if key == s.key
            )
            summary.append(row)
            if label == "all":
                continue
            for case, (success, ticks), (ref_ok, ref_ticks) in zip(
                split[label], current, base, strict=True
            ):
                paired.append(
                    dict(
                        split=label,
                        episode=case["episode"],
                        setting=s.key,
                        success=int(success),
                        seconds=ticks / 20,
                        reference_success=int(ref_ok),
                        reference_seconds=ref_ticks / 20,
                    )
                )
    write_table(OUT / "summary.csv", summary)
    write_table(OUT / "paired.csv", paired)
    return summary


def validation_intervals(valid, cases, frozen):
    """Paired kitchen-cluster bootstrap on validation for the three locked choices."""
    kitchens = sorted({(c["layout"], c["style"]) for c in cases})
    group = np.array([kitchens.index((c["layout"], c["style"])) for c in cases])
    draws = np.random.default_rng(DRAW_SEED).integers(len(kitchens), size=(4000, len(kitchens)))
    total = np.bincount(group)[draws].sum(axis=1)
    ref_ok, ref_ticks = valid[REFERENCE].T
    rows = []
    for s, v in valid.items():
        caps = [cap for cap, key in frozen["winners"].items() if key == s.key]
        if not caps:
            continue
        ok, ticks = v.T

        def interval(delta):
            means = np.bincount(group, weights=delta)[draws].sum(axis=1) / total
            return np.quantile(means, [0.025, 0.975]).tolist()

        success_lo, success_hi = interval(100 * (ok - ref_ok))
        time_lo, time_hi = interval(50 * (ref_ticks - ticks))
        rows.append(
            dict(
                setting=s.key,
                selected_caps=",".join(caps),
                kitchens=len(kitchens),
                draws=len(draws),
                success_delta_pp_lo=success_lo,
                success_delta_pp_hi=success_hi,
                mean_ms_saved_lo=time_lo,
                mean_ms_saved_hi=time_hi,
            )
        )
    write_table(OUT / "validation_intervals.csv", rows)


def controller(workers):
    split, clock = begin()
    tune = load_archives(split["tuning"])
    previous_n = len(tune)
    index = 0
    while True:
        path = OUT / f"tuning/b{index:04d}"
        if (path / "complete.json").exists():
            merge(tune, read_panel(path.relative_to(OUT), split["tuning"]))
            index += 1
            continue
        rows = [measure("tuning", s, v, tune[REFERENCE]) for s, v in tune.items()]
        write_table(OUT / "tuning.csv", rows)
        lookup = {s.key: s for s in tune}
        nbase = int(tune[REFERENCE][:, 0].sum())
        leaders = [lookup[select_candidates(rows, cap, nbase)[0]["setting"]] for cap in CAPS]
        if (OUT / "selection.json").exists() or time.time() >= clock["validation_epoch"]:
            break
        configs = (
            [Setting(*v) for v in read(path / "settings.json")]
            if (path / "settings.json").exists()
            else propose(index, tune, leaders)
            if index
            else list(ANCHORS)
        )
        print(
            "Tuning panel",
            index,
            "complete settings",
            len(tune),
            "leaders",
            [s.key for s in leaders],
            flush=True,
        )
        if not timed_panel("tuning", index, configs, workers, clock["validation_epoch"]):
            break
    frozen = lock_order(rows, lookup, tune, nbase)
    trial.freeze(OUT / "selection.json", frozen)
    valid = {}
    queue = [lookup[key] for key in frozen["validation_order"]]
    print("Locked on 238 tuning scenes:", frozen["winners"], flush=True)
    # Primary choices get a dedicated first panel and are ready even if time expires mid-sensitivity batch.
    count = len(set([REFERENCE.key, ORIGINAL.key, *frozen["winners"].values()]))
    panels = [queue[:count]] + [queue[i : i + WIDTH] for i in range(count, len(queue), WIDTH)]
    for j, configs in enumerate(panels):
        if not timed_panel("validation", j, configs, workers, clock["deadline_epoch"]):
            break
        merge(valid, read_panel(f"validation/b{j:04d}", split["validation"]))
        report(tune, valid, split, list(valid), frozen)
        print("Validation panel", j, "complete settings", len(valid), flush=True)
    if not all(lookup[key] in valid for key in frozen["winners"].values()):
        raise RuntimeError("Incomplete primary validation at deadline")
    validation_intervals(valid, split["validation"], frozen)
    save(
        OUT / "completed.json",
        dict(
            start_epoch=clock["start_epoch"],
            end_epoch=time.time(),
            deadline_epoch=clock["deadline_epoch"],
            tuning_settings=len(tune),
            archived_settings=previous_n,
            completed_tuning_panels=index,
            validated_settings=len(valid),
            winners=frozen["winners"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--mode", choices=("initialize", "run", "panel"), default="initialize")
    parser.add_argument("--directory")
    args = parser.parse_args()
    if args.mode == "initialize":
        initialize(args.workers)
    elif args.mode == "run":
        controller(args.workers)
    else:
        import robocasa

        split = read(OUT / "design.json")["cases"]
        configs = [Setting(*v) for v in read(OUT / args.directory / "settings.json")]
        native_panel(args.workers, split[args.directory.split("/")[0]], configs, args.directory)
