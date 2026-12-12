"""Run a small, fully local world-model learning experiment on synthetic episodes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import AutoModelForWorldModeling, DiamondConfig, DiamondPlanner
from coai.models.diamond import PlannerConfig, SamplingConfig, evaluate_forecast
from coai.rl import DiamondReplay, DiamondTrainer, DiamondTrainingConfig, Episode


def trajectory(start: int, actions: list[int]) -> Episode:
    """Render a moving square. Actions move it left, hold or move right."""
    x = start
    frames = []
    rewards = []
    for t in range(len(actions) + 1):
        image = torch.zeros(1, 12, 16, dtype=torch.uint8)
        image[:, 4:7, x:x + 3] = 255
        frames.append(image)
        if t < len(actions):
            x = min(13, max(0, x + actions[t] - 1))
            rewards.append(float(x >= 8))
    ended = torch.zeros(len(actions), dtype=torch.bool)
    timeout = ended.clone()
    timeout[-1] = True
    return Episode(torch.stack(frames), torch.tensor(actions), torch.tensor(rewards), ended, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=["unet", "dit"], default="dit")
    parser.add_argument("--objective", choices=["edm", "flow"], default="flow")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = DiamondConfig(
        num_actions=3, channels=1, history=3, widths=(8, 16),
        condition_dim=32, hidden_dim=32, transformer_layers=2,
        transformer_dim=32, heads=2, kv_heads=1, patch_size=4,
        backbone=args.backbone, objective=args.objective,
    )
    model = AutoModelForWorldModeling.from_config(config)
    replay = DiamondReplay(config, capacity=128)
    for start in range(1, 8):
        replay.add(trajectory(start, [2, 2, 1, 2, 0, 2, 2, 2]))

    sampling = SamplingConfig(steps=2, solver="heun")
    settings = DiamondTrainingConfig(
        batch_size=3, predictions=3, horizon=4, feedback=0.25, sampling=sampling,
    )
    trainer = DiamondTrainer(model, replay, settings, seed=13)
    print("Warm-up", trainer.train_world())
    print("Joint training", trainer.step())

    # Resume in a new trainer and compare the next sampled update.
    with TemporaryDirectory() as root:
        path = Path(root) / "training.pt"
        trainer.save_checkpoint(path)
        restored = DiamondTrainer.from_checkpoint(path)
        assert trainer.step() == restored.step()
        print("Checkpoint replay reproduced the next update")

    # Compare the same action and noise sequences under the two context rules.
    batch = trajectory(5, [2, 0, 1, 2, 2]).as_batch().prepare(config)
    noise = torch.randn(1, 3, 1, 12, 16)
    with trainer.averaged_world():
        for teacher in (True, False):
            forecast = evaluate_forecast(
                model, batch, teacher_forcing=teacher, noise=noise, options=sampling,
            )
            print("Teacher" if teacher else "Open loop", forecast.rows()[-1])

        state = model.reset(*batch.prefix(config.history))
        planner = DiamondPlanner(
            model,
            PlannerConfig(horizon=3, population=6, elites=2, iterations=2, particles=2),
            sampling,
        )
        plan = planner.plan(state, generator=torch.Generator().manual_seed(23))
        print("Selected actions", plan.actions.tolist(), "estimated score", plan.score.tolist())


if __name__ == "__main__":
    main()
