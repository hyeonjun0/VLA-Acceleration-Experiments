"""Four versus six admissible carry rates with the same six-rate training rollouts and models."""

import argparse
import hashlib
import json
import tarfile
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from . import drawer_mark_fasal as marked
from .casa_episode import CasaEpisode, DATA
from .drawer_ablation import adapter
from .drawer_carry_experiment import CarryRecorder, stage
from .drawer_carry_policy import CarryPolicy, fit_models
from .drawer_carry_target import originals, target_adapter
from .drawer_mark_geometry import freeze
from .drawer_offset_sweep import settle, InvalidPlacement
from .drawer_pilot import CONTROL_MS, PERIOD, SPEEDS, TASK, save
from .drawer_report import read


OUT = marked.OUT.parent / "carry_mark_rates"
SIX = (1.0, 1.05, 1.10, 1.15, 1.20, 1.25)
ADDED = (1.15, 1.20)
MG_FOLDER = DATA.parent / "drawer_mimicgen" / "lerobot"
MG_SEED = 2026112406
MODELS = ("old", "four", "six")


def prepare():
    design = read(marked.OUT / "design.json")
    previous = {s: marked.marked_model(int(s))[1] for s in design["train"]}
    if (
        previous != design["model_sha256"]
        or design["horizon"] != 8
        or design["extra_train_parents"] != 4
        or design["radius_m"] != 0.05
        or CONTROL_MS != 50
        or PERIOD != 60
        or tuple(design["speeds"]) != SPEEDS
    ):
        raise ValueError("Unexpected reference design")
    # Official LeRobot meta/info.json has 3,626 demos. Selection uses no poses or outcomes.
    selected = np.random.default_rng(MG_SEED).permutation(3626)[:500]
    selection = [dict(episode=int(ep), seed=1 + i % 10) for i, ep in enumerate(selected)]
    freeze(OUT / "prospective_selection.json", selection)
    freeze(
        OUT / "design.json",
        dict(
            train=design["train"],
            baseline_sha256=previous,
            train_rates=list(SIX),
            planning_arms={"four": list(SPEEDS), "six": list(SIX)},
            extra_train_parents=4,
            control_ms=50,
            command_ms=60,
            horizon=8,
            radius_m=0.05,
            models="Fit f and g once per seed to six fixed-speed trajectories on the same 12 human originals. "
            "One unit weight per carry-reaching original, divided equally across rates then commands. "
            "Use identical frozen model coefficients, acceptance and planning objective in both arms.",
            baseline="Previously trained four-rate FA-SAL and fixed 1x. Human target also gets all six fixed speeds.",
            human="All 501 official target originals; exploratory because their results motivated 1.15x and 1.20x.",
            prospective="Before scoring, select the first 500 of a seeded permutation of the 3626 public MimicGen "
            "drawer originals. Balanced frozen model seed assignment. Audit initial-state overlap. "
            "Evaluate four and six candidates, historical FA-SAL, fixed 1x; keep pre-carry failures.",
            metrics="Primary paired marked success and total simulated seconds per marked success (six minus four); "
            "also per-attempt time, gains/losses, timing on common successes and added rates actually used.",
            fallback="If official synthetic episodes lack the required replay states, preselect one fresh drawer-local "
            "4 mm shift per human target original. Angle drawn uniformly using seed 2026112406 on ordered episode IDs. "
            "Exclude only physically invalid starts before execution, report all such exclusions separately.",
        ),
    )
    return design["train"]


def new_training_path(demo, speed):
    return OUT / "training" / f"d{demo}" / f"{round(speed * 100)}.json"


def collect(job):
    demo, speed = job
    dest = new_training_path(demo, speed)
    if dest.exists():
        if read(dest)["speed"] != speed:
            raise ValueError("Wrong saved training rate")
        return
    base = adapter()
    policy = CarryRecorder(speed)
    result = marked.mark.replay_to_mark(base, demo, policy)
    nominal = read(marked.mark.path_for(demo, 0))
    if policy.entry != nominal["entry"] or result["goal_xy"] != nominal["goal_xy"]:
        raise ValueError("New training rate changed the entry or target")
    save(
        dest,
        dict(
            demo=demo,
            index=SIX.index(speed),
            speed=speed,
            rows=policy.rows,
            entry=policy.entry,
            success=result["mark_success"],
            **result,
        ),
    )


def training_branch(demo, index):
    speed = SIX[index]
    if speed in ADDED:
        return read(new_training_path(demo, speed))
    return {**marked.marked_branch(demo, SPEEDS.index(speed)), "index": index}


def train(workers):
    training = prepare()
    manifest_path = OUT / "shared_models.json"
    shared_model.cache_clear()
    if manifest_path.exists():
        expected = read(manifest_path)
        if expected != {s: shared_model(int(s))[1] for s in training}:
            raise ValueError("Saved shared model differs from the frozen training result")
        return
    demos = sorted(set(sum(training.values(), [])))
    stage(workers, collect, product(demos, ADDED))
    fit_models(training, read_branch=training_branch, output=OUT, speeds=SIX)
    shared_model.cache_clear()
    manifest = {}
    for s, parents in training.items():
        fit, digest = shared_model(int(s))
        prior = marked.marked_model(int(s))[0]
        if (
            fit["fit_scenes"] != parents
            or len(set(parents)) != 12
            or fit["reached_scenes"] != prior["reached_scenes"]
        ):
            raise ValueError("Changed parent budget or carry prefix")
        manifest[s] = digest
    freeze(manifest_path, manifest)


@lru_cache(maxsize=10)
def shared_model(seed):
    path = OUT / "models" / f"s{seed}.json"
    return read(path), hashlib.sha256(path.read_bytes()).hexdigest()


def expanded(row):
    counts = dict(zip(SPEEDS, row["counts"], strict=True))
    return {**row, "counts": [counts.get(s, 0) for s in SIX]}


def run_arm(scene, case, arm, initial_transform=None):
    if arm.startswith("fixed_"):
        speed = int(arm.split("_")[-1]) / 100
        policy = CarryRecorder(speed)
        allowed = (speed,)
    elif arm == "old":
        policy, allowed = marked.marked_policy(case), SPEEDS
    else:
        if arm not in ("four", "six"):
            raise ValueError(f"Unknown arm {arm}")
        allowed = SPEEDS if arm == "four" else SIX
        rates = tuple(round(s * 100) for s in allowed)
        policy = CarryPolicy(case["seed"], ("evaluation", case["episode"]), rates=rates)
        fit, _ = shared_model(case["seed"])
        policy.f, policy.g = np.asarray(fit["f"]), np.asarray(fit["g"])
    return marked.run_policy(
        scene, case, policy, allowed, speeds=SIX, initial_transform=initial_transform
    )


@lru_cache(maxsize=1)
def synthetic_adapter():
    return CasaEpisode(TASK, 1, folder=MG_FOLDER)


def record_path(split, case):
    return OUT / "episodes" / split / f"{case['episode']:06d}.json"


def prepare_synthetic(archive):
    selection = read(OUT / "prospective_selection.json")
    needed = {"meta/info.json", "meta/modality.json", "extras/dataset_meta.json"}
    for c in selection:
        ep = c["episode"]
        name = f"episode_{ep:06d}"
        needed.add(f"data/chunk-{ep // 1000:03d}/{name}.parquet")
        needed.update(
            f"extras/{name}/{part}" for part in ("ep_meta.json", "model.xml.gz", "states.npz")
        )
    with tarfile.open(archive, "r:") as data:
        members = {m.name.removeprefix("lerobot/"): m for m in data if m.isfile()}
        missing = sorted(needed - members.keys())
        if missing:
            return (
                [],
                f"{len(missing)} required files absent from the official archive, e.g. {missing[0]}",
            )
        if json.load(data.extractfile(members["meta/info.json"]))["total_episodes"] != 3626:
            raise ValueError("Unexpected official MimicGen release")
        for key in sorted(needed):
            dest = MG_FOLDER / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data.extractfile(members[key]).read())
    known = {r["initial_sha256"] for r in originals(DATA / TASK) + read(marked.OUT / "cohort.json")}
    cases = []
    for c in selection:
        folder = MG_FOLDER / "extras" / f"episode_{c['episode']:06d}"
        with np.load(folder / "states.npz") as data:
            states = data["states"]
            if states.ndim != 2 or len(states) < 2:
                return (
                    [],
                    "Archive lacks a time series with an initial state and a demonstrated final placement",
                )
            key = hashlib.sha256(states[0].tobytes()).hexdigest()
        if key in known:
            raise ValueError(f"Duplicate initial state in MimicGen selection at {c}")
        known.add(key)
        meta = read(folder / "ep_meta.json")
        cases.append(
            dict(**c, initial_sha256=key, layout=meta["layout_id"], style=meta["style_id"])
        )
    freeze(OUT / "mimicgen_cohort.json", cases)
    return cases, None


def prospective(archive):
    path = OUT / "prospective.json"
    if path.exists():
        record = read(path)
        return record["split"], read(OUT / (record["split"] + "_cohort.json"))
    if archive is None:
        raise ValueError(
            "Supply --archive with the official drawer MimicGen tar to prepare the prospective cohort"
        )
    cases, reason = prepare_synthetic(archive)
    split = "mimicgen"
    if reason is not None:
        split = "shifted"
        rng = np.random.default_rng(MG_SEED)
        cases = []
        for c in sorted(read(marked.OUT / "cohort.json"), key=lambda row: row["episode"]):
            angle = rng.uniform(0, 2 * np.pi)
            cases.append(dict(**c, dx_mm=4 * np.cos(angle), dy_mm=4 * np.sin(angle)))
        freeze(OUT / "shifted_cohort.json", cases)
    freeze(
        path,
        dict(
            split=split,
            reason=reason,
            n=len(cases),
            source="official RoboCasa PickPlaceDrawerToCounter MimicGen 2025-08-20",
            public_url="https://utexas.box.com/s/hsj0kdc9fnel7dwqs3t9bj57v03r1jdu",
        ),
    )
    return split, cases


class ShiftPlacement:
    def __init__(self, case):
        self.case = case
        self.placement = None
        self.initial_sha256 = None

    def __call__(self, env):
        from mujoco import mj_getState, mj_stateSize, mjtState

        placement = settle(env, self.case["dx_mm"], self.case["dy_mm"])
        spec = mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj_stateSize(env.sim.model._model, spec))
        mj_getState(env.sim.model._model, env.sim.data._data, state, spec)
        digest = hashlib.sha256(state.tobytes()).hexdigest()
        if self.placement is not None and (
            placement != self.placement or digest != self.initial_sha256
        ):
            raise ValueError("Paired policies did not start from the same displaced scene")
        self.placement, self.initial_sha256 = placement, digest
        if not placement["valid"]:
            raise InvalidPlacement


def audit(case, arms):
    nominal = arms["fixed_100"]
    observed = {}
    for name, r in arms.items():
        err = np.linalg.norm(np.subtract(r["final_xy"], r["goal_xy"]))
        if (
            r["entry"] != nominal["entry"]
            or r["goal_xy"] != nominal["goal_xy"]
            or not np.isclose(err, r["distance_m"], atol=1e-12, rtol=0)
            or r["mark_success"] != (r["official_success"] and err <= 0.05)
        ):
            raise ValueError(f"Unpaired physical entry or placement score at {case}/{name}")
        key = r["trace_sha256"]
        if key in observed and r != observed[key]:
            raise ValueError("Same carry trace gave different results")
        observed[key] = r
        for i, speed in enumerate(SIX):
            fixed = arms.get(f"fixed_{round(100 * speed)}")
            if fixed is not None and sum(r["counts"]) == r["counts"][i] and r != fixed:
                raise ValueError(f"Constant applied speed failed to reproduce at {case}/{name}")


def evaluate(job):
    split, case = job
    dest = record_path(split, case)
    _, digest = shared_model(case["seed"])
    if dest.exists():
        row = read(dest)
        if row["case"] != case or row["shared_sha256"] != digest:
            raise ValueError(f"Wrong evaluation checkpoint at {dest}")
        return
    shift = None
    if split == "human":
        ref = read(marked.case_file(case))
        if ref["case"] != case or ref["model_sha256"] != marked.marked_model(case["seed"])[1]:
            raise ValueError("Wrong human reference")
        arms = {k: expanded(v) for k, v in ref["arms"].items() if k.startswith("fixed_")}
        arms["old"] = expanded(ref["arms"]["fasal"])
        names = ("fixed_115", "fixed_120", "four", "six")
        scene = (
            marked.RepeatedScene(target_adapter(), case["episode"])
            if ref["reset_method"] == "matched_scene_reset"
            else target_adapter()
        )
    elif split in ("mimicgen", "shifted"):
        scene = synthetic_adapter() if split == "mimicgen" else target_adapter()
        shift = ShiftPlacement(case) if split == "shifted" else None
        try:
            nominal = run_arm(scene, case, "fixed_100", shift)
        except InvalidPlacement:
            save(
                dest,
                dict(
                    case=case,
                    shared_sha256=digest,
                    placement=shift.placement,
                    initial_sha256=shift.initial_sha256,
                ),
            )
            return
        arms = {"fixed_100": nominal}
        names = MODELS
    else:
        raise ValueError(f"Unknown split {split}")
    control = arms["fixed_100"]
    for name in names:
        arms[name] = control if control["entry"] is None else run_arm(scene, case, name, shift)
    audit(case, arms)
    info = (
        dict(placement=shift.placement, initial_sha256=shift.initial_sha256)
        if shift is not None
        else {}
    )
    save(dest, dict(case=case, shared_sha256=digest, arms=arms, **info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    train(args.workers)
    split, cases = prospective(args.archive)
    stage(
        args.workers,
        evaluate,
        [(split, c) for c in cases] + [("human", c) for c in read(marked.OUT / "cohort.json")],
    )
    from .drawer_mark_rates_report import summarize

    summarize()
