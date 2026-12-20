"""Train, forecast and plan at two temporal resolutions on a synthetic trajectory."""

import torch

from coai.models.jepa.hjepa import (
    Episode, EpisodeClips, HJEPAConfig, HJEPAModel, WorldTrainer, evaluate_forecasts,
)


def main():
    torch.manual_seed(11)
    config = HJEPAConfig(
        observation_dim=2, action_dim=2, dim=16, hidden_dim=32, heads=2,
        strides=(2,), windows=(2,), level_history=(4, 2), rollout_n=3,
        predictor_layers=1, rollout_loss_weight=.5, projections=8,
    )
    actions = torch.randn(4, 24, 2) * .1
    positions = torch.cat((torch.zeros(4, 1, 2), actions.cumsum(1)), dim=1)
    replay = EpisodeClips([Episode(x, a) for x, a in zip(positions, actions)], config)
    model = HJEPAModel(config)
    trainer = WorldTrainer(model, torch.optim.AdamW(model.parameters(), lr=.001))
    step = trainer.train_step(replay, batch_size=4)
    print("Training frames", config.training_frames, "loss", step.loss)
    model.eval()
    for context in (1, (2, "train"), "train"):
        forecasts = evaluate_forecasts(model, [Episode(positions, actions)], horizon=4,
                                       predictor_context=context)
        plan = model.plan(
            positions[:, 0], positions[:, -1], predictor_context=context,
            horizon=4, subgoals=2, candidates=12, elites=3, iterations=2, chunk_size=4,
            generator=torch.Generator().manual_seed(20),
        )
        print("History", config.contexts(context), "final forecast MSE",
              [round(float(x.open_loop[-1]), 5) for x in forecasts])
        print("First control", plan.actions[0, 0].tolist())


if __name__ == "__main__":
    main()
