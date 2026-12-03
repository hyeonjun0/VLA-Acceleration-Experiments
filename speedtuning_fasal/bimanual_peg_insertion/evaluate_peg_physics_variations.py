"""Independent one-factor stress checks with the frozen treatment and baseline."""

import json
import multiprocessing as mp
from pathlib import Path
import evaluate_peg_speed_policies as run

root = Path(__file__).resolve().parent
configs = {"phase": {}, **json.loads((root / "frozen.json").read_text())}


def init():
    run.SEEDS["stress"] = 28770000
    run.init()


def scene(job):
    index, domain = job
    factory = run.task.create_speed_env

    def make(*args, **kwargs):
        env = factory(*args, **kwargs)
        reset = env.reset

        def reset_and_shift():
            obs = reset()
            physics = env.env.physics
            if domain == "mass_only":
                for name in ("peg", "socket"):
                    physics.named.model.body_mass[name] *= 1.5
                    physics.named.model.body_inertia[name] *= 1.5
            elif domain == "friction_only":
                for geom in run.task.GEOMS:
                    physics.named.model.geom_friction[geom, 0] *= 0.5
            else:
                raise ValueError(domain)
            physics.forward()
            return obs

        env.reset = reset_and_shift
        return env

    run.task.create_speed_env = make
    try:
        run.scene(("stress", domain, index, configs))
    finally:
        run.task.create_speed_env = factory


if __name__ == "__main__":
    with mp.get_context("fork").Pool(10, initializer=init) as pool:
        pool.map(
            scene,
            [(i, domain) for i in range(800) for domain in ("mass_only", "friction_only")],
            chunksize=2,
        )
