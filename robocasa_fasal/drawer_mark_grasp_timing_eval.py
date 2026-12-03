"""One-shot evaluation of the development-selected grasp policy on independent GR00T originals."""

import argparse
from functools import lru_cache
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

from . import drawer_mark_grasp_timing as timing
from .casa_episode import ActionPath, CasaEpisode, DATA
from .drawer_carry_target import TARGET
from .drawer_pilot import TASK, save
from .drawer_report import read, write_table

OUT = timing.OUT
FOLDER = DATA.parent / "grasp_timing_groot" / "lerobot"
SOURCE = "https://huggingface.co/datasets/infope/robocasa"
REVISION = "e09d38e4ac7d94ac156e896b45dcb91d1500d1d2"
trial = timing.trial


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare():
    # Ignore the simulator clock when checking for the same physical start.
    known = set()
    for folder in (DATA / TASK, TARGET):
        for file in (folder / "extras").glob("episode_*/states.npz"):
            with np.load(file) as st:
                known.add(digest(st["states"][0, 1:]))
    cases, excluded, seen = [], [], set()
    manifest = [
        json.loads(line) for line in (FOLDER / "meta/episodes.jsonl").read_text().splitlines()
    ]
    for row in sorted(manifest, key=lambda r: r["episode_index"]):
        if row["source"] != "rollout" or not row["is_success"]:
            continue
        ep = row["episode_index"]
        stem = f"episode_{ep:06d}"
        with np.load(FOLDER / "extras" / stem / "states.npz") as st:
            states = st["states"]
        table = pq.read_table(
            FOLDER / "data" / "chunk-000" / (stem + ".parquet"), columns=["next.success", "action"]
        )
        flags = table["next.success"]
        # The GR00T source stores binary gripper and mode in {0,1}; RoboCasa's
        # PandaOmronKeyConverter maps them to +/-1 before sending robot actions.
        with np.load(FOLDER / "extras" / stem / "actions.npz") as action_data:
            raw = action_data["actions"]
        if not np.isin(raw[:, [6, 11]], [0.0, 1.0]).all():
            raise ValueError(f"Unexpected policy action encoding at {ep}")
        raw[:, [6, 11]] = np.where(raw[:, [6, 11]] >= 0.5, 1.0, -1.0)
        if not np.array_equal(raw, np.asarray(table["action"].to_pylist())[:, adapter().columns]):
            raise ValueError(f"Packed and controller-decoded actions disagree at {ep}")
        if len(flags) != len(states) or len(flags) != row["length"] or len(flags) < 2:
            raise ValueError(f"Incomplete reference episode {ep}")
        key = digest(states[0, 1:])
        if not (flags[-2].as_py() and flags[-1].as_py()):
            excluded.append(
                dict(
                    episode=ep,
                    reason="reference placement not retained at the final recorded target",
                )
            )
            continue
        if key in known or key in seen:
            excluded.append(dict(episode=ep, reason="repeated physical start"))
            continue
        seen.add(key)
        cases.append(
            dict(
                episode=ep,
                initial_sha256=digest(states[0]),
                physical_sha256=key,
                layout=row["layout_id"],
                style=row["style_id"],
                source_policy=row["policy"],
            )
        )
    if not cases:
        raise ValueError("No independent replayable GR00T demonstration")
    for i, idx in enumerate(np.random.default_rng(2026112421).permutation(len(cases))):
        cases[idx]["seed"] = 1 + i % 10
    selection = read(OUT / "selection.json")
    protocol = dict(
        source=SOURCE,
        revision=REVISION,
        release_folder="pretrain_atomic/PickPlaceDrawerToCounter/lerobot",
        source_rollouts=sum(r["source"] == "rollout" for r in manifest),
        source_demonstrations=sum(
            r["source"] == "rollout" and bool(r["is_success"]) for r in manifest
        ),
        known_physical_starts=len(known),
        excluded=excluded,
        cases=cases,
        selected_arm=selection["arm"],
        control="Fixed 1x replay of the same commands, native 20 Hz. Rebuild from saved scene XML and full initial state for both arms. Verify gripper and mode conversion and send canonical commands through the live rollout controller part indices.",
        eligibility="Recorded GR00T demonstration reached and retained an official placement at the final reference frame; final two next.success flags true. Exclude repeated physical starts, smallest eligible episode ID retained. No filtering on paired replay outcomes.",
        metric="First native official placement within 5 cm horizontally of the final recorded object position; count every eligible episode. One locked rule versus fixed 1x, report gains, losses and time per attempt.",
    )
    trial.freeze(OUT / "fresh_design.json", protocol)
    return cases, selection["arm"]


class RolloutActionPath(ActionPath):
    """Retain canonical gripper/mode columns for planning; route each control part at execution."""

    def __init__(self, actions, parts):
        super().__init__(actions)
        canonical = dict(right=range(6), right_gripper=[6], base=range(7, 10), torso=[10])
        if set(parts) != set(canonical):
            raise ValueError(f"Unexpected live controller parts: {parts}")
        order = np.full(12, -1, dtype=int)
        order[-1] = 11
        for name, (start, end) in parts.items():
            order[start:end] = canonical[name]
        if sorted(order) != list(range(12)):
            raise ValueError(f"Incomplete live action mapping: {parts}")
        self.order = order

    def action(self, pos, end):
        return super().action(pos, end)[self.order]


class RolloutEpisode(CasaEpisode):
    def reset(self, demo):
        path = super().reset(demo)
        parts = self.env.robots[0].composite_controller._action_split_indexes
        return RolloutActionPath(path.actions, parts)


@lru_cache(maxsize=1)
def adapter():
    # The release combines human and rollout records. Use the generating rollout controller configuration.
    base = RolloutEpisode(TASK, 1, folder=FOLDER)
    base.config = read(FOLDER / "extras/dataset_meta.json")["rollout_env_args"]
    return base


def evaluate(job):
    case, arm = job
    ep = case["episode"]
    name = f"{ep:06d}.json"
    path = OUT / "fresh" / name
    if path.exists():
        obj = read(path)
        if obj["case"] != case or obj["arm"] != arm:
            raise ValueError(f"Incompatible checkpoint at {path}")
        return obj
    trial.carry.enable_fast_scene_loading()
    base = adapter()
    # The reference is an achieved placement in the native task. Check that the saved
    # last physical state also satisfies the native criterion in this simulator.
    base.reset(ep)
    with np.load(FOLDER / "extras" / f"episode_{ep:06d}" / "states.npz") as st:
        states = st["states"]
    if digest(states[0]) != case["initial_sha256"]:
        raise ValueError(f"Different source initial state for {ep}")
    env = base.env
    env.sim.set_state_from_flattened(states[-1])
    env.sim.forward()
    env.update_state()
    source_native_success = bool(env._check_success())
    if not source_native_success:
        raise ValueError(f"Source placement cannot be verified in the restored simulator for {ep}")
    target_position = env.sim.data.body_xpos[env.obj_body_id["obj"], :2].copy()
    fixed = trial.replay_to_mark(
        base, ep, None, phase_controller=timing.study.IsolatedPolicy(case, "fixed")
    )
    p = timing.policy(case, arm)
    model = p.policies[timing.study.EXTRACT]
    result = trial.replay_to_mark(base, ep, None, phase_controller=p)
    record = timing.study.gp_record(case, result, fixed, p, model)
    if not np.allclose(fixed["goal_xy"], target_position, atol=1e-10, rtol=0):
        raise ValueError(f"Target changes between restored source and reset for {ep}")
    obj = dict(
        case=case,
        arm=arm,
        source_native_final_placement=source_native_success,
        fixed=fixed,
        selected=result,
        paired=record,
    )
    save(path, obj)
    return obj


def run(workers):
    cases, arm = prepare()
    for seed in sorted({c["seed"] for c in cases}):
        if arm.startswith("adjacent_"):
            timing.adjacent_models(seed)
        else:
            timing.gp.grasp_models(seed)
    outputs = timing.stage(workers, evaluate, [(c, arm) for c in cases])
    rows = [x["paired"] for x in outputs]
    write_table(OUT / "fresh_summary.csv", [timing.summarize(arm, rows)])
    pairs = []
    for x in outputs:
        r = x["paired"]
        cmd = r["first_fast"] or {}
        pairs.append(
            dict(
                episode=r["episode"],
                seed=r["seed"],
                fixed_success=r["fixed_success"],
                selected_success=r["gp_success"],
                fixed_seconds=r["fixed_seconds"],
                selected_seconds=r["gp_seconds"],
                first_fast_tick=cmd.get("tick"),
                rate=cmd.get("rate"),
                fixed_error_m=x["fixed"]["distance_m"],
                selected_error_m=x["selected"]["distance_m"],
            )
        )
    write_table(OUT / "fresh_paired.csv", pairs)
    print("Fresh evaluation", timing.summarize(arm, rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    import robocasa

    run(args.workers)
