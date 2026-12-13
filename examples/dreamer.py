"""Train a categorical world model, checkpoint it, and imagine a fixed action tape."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import AutoModelForWorldModeling, DreamerConfig
from coai.rl import DreamerTrainer, DreamerTrainingConfig


def main():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    config = DreamerConfig(
        3, observation_shape=(2,), hidden_dim=32, deterministic_dim=32,
        categories=4, classes=8, bins=51, support=6.,
    )
    model = AutoModelForWorldModeling.from_config(config)
    trainer = DreamerTrainer(model, DreamerTrainingConfig(horizon=5, max_starts=8))
    # A one-dimensional walker gets closer to a fixed goal by moving right.
    actions = torch.randint(3, (4, 8))
    positions = torch.nn.functional.pad((actions.float() - 1).cumsum(1), (1, 0))
    observations = torch.stack((positions, 3 - positions), dim=-1)
    rewards = -(positions[:, 1:] - 3).abs()
    terminated = torch.zeros_like(actions, dtype=torch.bool)
    args = observations, actions, rewards, terminated
    print(trainer.step(*args))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "training.pt"
        trainer.save_checkpoint(path)
        restored = DreamerTrainer.from_checkpoint(path)
        reference = trainer.step(*args)
        resumed = restored.step(*args)
        if reference != resumed:
            raise RuntimeError("Training continuation diverged")
    start = model.observe_step(observations[:, 0])
    rollout = model.imagine(start, actions.size(1), actions=actions, sample=False)
    print("Imagined rewards", rollout.rewards[0].tolist())
    print("Discounted survival", rollout.weights[0].tolist())


if __name__ == "__main__":
    main()
