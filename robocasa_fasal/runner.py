"""Episode-boundary checkpoints for the CPU RoboCasa FA-SAL experiment."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, closing
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import sqlite3
from typing import Callable

import numpy as np


TASKS = ("PickPlaceCabinetToCounter", "PickPlaceDrawerToCounter")
COMMAND_MS = (50, 100, 200)
METHODS = ("safe_random", "fa_sal")
CHECK_BUDGETS = (8, 24)
SUCCESS_TOLERANCE = 0.05  # maximum loss in success rate relative to fixed 1x


@dataclass
class LearnerState:
    """The adapter supplies all persistent learner state, separate from the scene."""

    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def encode(self):
        arrays = {name: np.asarray(value) for name, value in self.arrays.items()}
        if any(array.dtype.hasobject for array in arrays.values()):
            raise ValueError("checkpoint arrays must have non-object dtypes")
        # Store arrays by index so that model parameter names never become filenames.
        header = json.dumps([list(arrays), self.metadata], allow_nan=False).encode()
        buf = io.BytesIO()
        np.savez(buf, np.frombuffer(header, dtype=np.uint8), *arrays.values())
        return buf.getvalue()

    @classmethod
    def decode(cls, blob):
        if blob is None:
            return cls()
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            names, metadata = json.loads(data["arr_0"].tobytes())
            arrays = {name: data[f"arr_{i}"] for i, name in enumerate(names, 1)}
        return cls(arrays, metadata)


@dataclass(frozen=True)
class Episode:
    task: str
    command_ms: int
    split: str
    method: str
    budget: int
    case: int
    scene_seed: int
    policy_seed: int


# The adapter resets the environment from scene_seed at each call. It updates
# the supplied state only during initialization/training and returns JSON metrics.
PlayEpisode = Callable[[Episode, LearnerState], dict]


def derived_seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


@contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


@contextmanager
def journal(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, isolation_level=None, timeout=120)) as db:
        db.execute("PRAGMA synchronous=FULL")
        encoded = json.dumps(config, sort_keys=True, allow_nan=False)
        # Resuming a shared fixed-speed journal only requires a reader unless the
        # schema is new. A different seed may be writing a long simulation here.
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='episodes'").fetchone():
            if db.execute("SELECT value FROM config WHERE id=1").fetchone()[0] != encoded:
                raise ValueError(f"Experiment configuration differs from checkpoint: {path}")
            yield db
            return
        with transaction(db):
            db.execute(
                "CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (encoded,))
            if db.execute("SELECT value FROM config WHERE id=1").fetchone()[0] != encoded:
                raise ValueError(f"Experiment configuration differs from checkpoint: {path}")
            db.execute("""CREATE TABLE IF NOT EXISTS episodes (
                split TEXT NOT NULL, method TEXT NOT NULL, budget INTEGER NOT NULL,
                scene_index INTEGER NOT NULL, scene_seed INTEGER NOT NULL, policy_seed INTEGER NOT NULL,
                result TEXT NOT NULL, learner BLOB,
                PRIMARY KEY (split, method, budget, scene_index))""")
        yield db


def commit_episode(db, episode, prior, play):
    """Advance one episode, or return its previously committed posterior."""
    key = (episode.split, episode.method, episode.budget, episode.case)
    lookup = (
        "SELECT learner FROM episodes WHERE split=? AND method=? AND budget=? AND scene_index=?"
    )
    saved = db.execute(lookup, key).fetchone()
    if saved is not None:
        return saved[0]
    # One database per condition (and one per shared baseline). A second worker
    # on the same condition rechecks under the lock before invoking the adapter.
    with transaction(db):
        saved = db.execute(lookup, key).fetchone()
        if saved is not None:
            return saved[0]
        state = LearnerState.decode(prior)
        result = json.dumps(play(episode, state), allow_nan=False)
        posterior = None if episode.split in ("test", "probe") else state.encode()
        db.execute(
            "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (*key, episode.scene_seed, episode.policy_seed, result, posterior),
        )
        return posterior


def run_condition(
    out,
    task,
    command_ms,
    seed,
    play: PlayEpisode,
    *,
    settings,
    through_budget=24,
    test_cases=20,
    final_test_cases=None,
    test_seed=8401,
    paired_probe=None,
):
    """Run/resume one training seed. settings identifies the adapter, code and model config.

    Evaluation counts and through_budget can be increased on restart. The first eight
    fixed-speed initialization episodes are shared by both acquisition methods.
    """
    allowed_ms = set(COMMAND_MS)
    task_periods = settings.get("command_ms_by_task", {})
    if task in task_periods:
        allowed_ms.add(task_periods[task])
    valid_period = (
        isinstance(command_ms, int) and command_ms >= settings["min_command_ms"]
        if "min_command_ms" in settings
        else command_ms in allowed_ms
    )
    if task not in TASKS or not valid_period or seed not in range(1, 11):
        raise ValueError("Unknown task, command duration or training seed")
    if final_test_cases is None:
        final_test_cases = test_cases
    check_budgets = settings.get("check_budgets", CHECK_BUDGETS)
    if (
        through_budget not in check_budgets
        or test_cases < 1
        or test_seed < 0
        or final_test_cases < test_cases
    ):
        raise ValueError(
            f"Expected a budget in {check_budgets}, positive test count and nonnegative test seed"
        )
    if "policy_cases" in settings and final_test_cases > settings["policy_cases"]:
        raise ValueError("Policy evaluation would overlap reserved diagnostic scenes")
    base = Path(out) / task / f"command_{command_ms}ms"
    config = dict(
        version=1,
        task=task,
        command_ms=command_ms,
        test_seed=test_seed,
        horizon=4,
        initial_cases=8,
        settings=settings,
    )

    score_reference = getattr(play, "score_reference", None)

    def play_and_score(req, state):
        result = play(req, state)
        if score_reference is not None and req.method in METHODS:
            (raw,) = fixed.execute(
                "SELECT result FROM episodes WHERE split='test' AND method='fixed' "
                "AND budget=0 AND scene_index=?",
                (req.case,),
            ).fetchone()
            reference = json.loads(raw)
            if reference["demo"] != result["demo"]:
                raise ValueError(
                    "Reference and policy evaluations must use the same held-out demonstration"
                )
            result["fixed_reference_scores"] = score_reference(state, reference["metric_reference"])
        return result

    def evaluate(db, method, budget, snapshot, count):
        for case in range(count):
            scene_seed = derived_seed(test_seed, 2, case)
            policy_seed = derived_seed(test_seed, 3, case)
            if score_reference is not None and method in METHODS:
                fixed_request = Episode(
                    task, command_ms, "test", "fixed", 0, case, scene_seed, policy_seed
                )
                commit_episode(fixed, fixed_request, None, play)
            request = Episode(
                task, command_ms, "test", method, budget, case, scene_seed, policy_seed
            )
            commit_episode(db, request, snapshot, play_and_score)

    with (
        journal(base / "fixed.sqlite3", config) as fixed,
        journal(base / f"seed_{seed}.sqlite3", dict(config, seed=seed)) as db,
    ):
        initial = None
        for case in range(config["initial_cases"]):
            request = Episode(
                task,
                command_ms,
                "init",
                "fixed",
                0,
                case,
                derived_seed(seed, 0, case),
                derived_seed(seed, 4, case),
            )
            initial = commit_episode(db, request, initial, play)
        if paired_probe is not None:
            request = Episode(
                task,
                command_ms,
                "probe",
                settings.get("probe_method", "paired_1x_1.25x"),
                0,
                0,
                derived_seed(seed, 6),
                derived_seed(seed, 7),
            )
            commit_episode(db, request, initial, paired_probe)
        states = dict.fromkeys(METHODS, initial)
        for budget in range(1, through_budget + 1):
            case = budget - 1
            for method_id, method in enumerate(METHODS):
                request = Episode(
                    task,
                    command_ms,
                    "train",
                    method,
                    budget,
                    case,
                    derived_seed(seed, 1, case),
                    derived_seed(seed, 5, case, method_id),
                )
                states[method] = commit_episode(db, request, states[method], play)
            if budget in check_budgets:
                count = final_test_cases if budget == check_budgets[-1] else test_cases
                for method in METHODS:
                    evaluate(db, method, budget, states[method], count)
        # Independent seeds can train concurrently before meeting at the shared baseline.
        if score_reference is None:
            evaluate(
                fixed,
                "fixed",
                0,
                None,
                final_test_cases if through_budget == check_budgets[-1] else test_cases,
            )


def show_status(out):
    """Read committed results even while workers are writing."""
    files = sorted(Path(out).glob("*/command_*ms/*.sqlite3"))
    if not files:
        print("저장된 RoboCasa 체크포인트가 없습니다.")
    for path in files:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='episodes'").fetchone():
                continue  # A worker is initializing this journal for the first time.
            counts = db.execute("""SELECT split, method,
                CASE WHEN split='test' THEN budget ELSE 0 END AS checkpoint, COUNT(*)
                FROM episodes GROUP BY split, method, checkpoint ORDER BY split, method, checkpoint""")
            for split, method, budget, n in counts:
                print(
                    path.relative_to(out),
                    split,
                    method,
                    f"budget={budget}" if split == "test" else "",
                    n,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show saved RoboCasa episode counts")
    parser.add_argument("out", type=Path, help="experiment result directory")
    show_status(parser.parse_args().out)
