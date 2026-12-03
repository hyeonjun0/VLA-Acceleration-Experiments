"""Rebuild the three stacking baselines at the training budgets retained for the talk."""

from pathlib import Path
import stack_comparison as stack


if __name__ == "__main__":
    stack.torch.set_num_threads(1)
    stack.OUT = Path(__file__).resolve().parent / "results/speedtuning_20261202/stack"
    stack.OUT.mkdir(parents=True, exist_ok=True)
    world = stack.World()
    try:
        for seed in (131, 147, 173):
            folder = stack.OUT / f"seed_{seed}"
            if (folder / "complete.json").exists():
                continue
            if folder.exists():
                raise FileExistsError(
                    f"Incomplete training run in {folder}. Choose a fresh working copy before retrying."
                )
            stack.compare(world, seed, 0.0, [0.4] * 4, 800, 96)
    finally:
        world.close()
