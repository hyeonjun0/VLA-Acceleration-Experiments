"""Replay a published paired drawer/cabinet evaluation from its recorded starting state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .casa_episode import CasaEpisode
from .drawer_carry_placement import replay_to_mark
from .drawer_mark_grasp_gp import ExactGP
from .drawer_mark_phase_attribution import IsolatedPolicy

FROZEN = Path(__file__).with_name("frozen")
TASKS = {"drawer": "PickPlaceDrawerToCounter", "cabinet": "PickPlaceCabinetToCounter"}


def load_models(name, setting, artifacts=FROZEN):
    """Refit the two posteriors using exactly the input/label arrays from the study."""
    with np.load(artifacts / f"{name}.npz", allow_pickle=False) as data:
        transition = ExactGP(data["fx"], data["fy"], setting["f_noise"])
        safety = ExactGP(data["gx"], data["gy"], setting["g_noise"])
        return transition, safety, tuple(data["demos"])


def evaluate(task, folder, split, index, artifacts=FROZEN):
    cohorts = json.loads((artifacts / "cases.json").read_text())[task]
    if split not in cohorts or not 0 <= index < len(cohorts[split]):
        raise ValueError(f"Choose a case index in the requested split: {list(cohorts)}")
    case = cohorts[split][index]
    episode = case["episode"]
    with np.load(folder / "extras" / f"episode_{episode:06d}" / "states.npz") as archive:
        fingerprint = hashlib.sha256(archive["states"][0].tobytes()).hexdigest()
    if fingerprint != case["initial_sha256"]:
        raise ValueError(f"Initial state differs from the recorded evaluation episode {episode}")
    setting = json.loads((artifacts / "setting.json").read_text())
    arms = {"fixed": None, "drawer_gp": f"drawer_{case['seed']}"}
    if task == "cabinet":
        arms["cabinet_gp"] = "cabinet"
    result = {}
    adapter = CasaEpisode(TASKS[task], 1, folder=folder)
    try:
        for arm, model in arms.items():
            policy = (
                IsolatedPolicy(case, "fixed")
                if model is None
                else IsolatedPolicy(
                    case,
                    "grasp_first",
                    horizon=setting["m"],
                    g_std_scale=setting["alpha"],
                    transition_margin_scale=setting["kappa"],
                    f_beta_scale=setting["beta"],
                    selection="information_gain",
                    full_horizon=True,
                    models=load_models(model, setting, artifacts),
                )
            )
            score = replay_to_mark(adapter, episode, None, phase_controller=policy)
            result[arm] = {**score, "first_fast": policy.first_fast}
    finally:
        adapter.close()
    return {"task": task, "split": split, "case": case, "arms": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument(
        "dataset", type=Path, help="LeRobot split directory containing meta/, data/ and extras/"
    )
    parser.add_argument("--split", choices=("tuning", "validation", "evaluation"))
    parser.add_argument(
        "--index", type=int, default=0, help="Zero-based position within the archived split"
    )
    parser.add_argument("--artifacts", type=Path, default=FROZEN, help="Directory with cases.json, setting.json and fitted GP input/label archives")
    args = parser.parse_args()
    split = args.split or ("validation" if args.task == "drawer" else "evaluation")
    print(json.dumps(evaluate(args.task, args.dataset, split, args.index, args.artifacts), indent=2))
