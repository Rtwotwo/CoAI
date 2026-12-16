"""One training step and a small goal-conditioned planning example.

References
----------
https://arxiv.org/abs/2603.19312
https://arxiv.org/abs/2610.12818
"""

import argparse

import torch

from coai import AutoModelForWorldModeling
from coai.harness import JEPAHarness, JEPASettings
from coai.models.jepa import LeWMConfig, LeWAMConfig


def train(config, batch):
    model = AutoModelForWorldModeling.from_config(config).to(batch["actions"].device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    harness = JEPAHarness(model, optimizer, JEPASettings(total_updates=1))
    report = harness.step(batch)
    print(config.model_type, report)
    return model.eval()


def demo(device="cpu"):
    torch.manual_seed(17)
    # Three actions connect four consecutive observations in LeWM.
    frames = torch.randn(3, 4, 3, 64, 64, device=device)
    actions = torch.randn(3, 4, 2, device=device)
    wm = train(LeWMConfig(image_size=64, patch_size=8, dim=24, encoder_layers=1,
                          predictor_dim=32, predictor_heads=4, predictor_layers=2,
                          projection_dim=64, projections=16),
               {"frames": frames, "actions": actions[:, :3]})
    with torch.no_grad():
        initial = wm.encoder(frames[:, :1])[:, 0]
        print("LeWM rollout", wm.rollout(initial, actions).shape)

    # Supply two history observations and a separate target K steps ahead.
    # A policy predicts C raw actions, of which only the first K enter dynamics.
    config = LeWAMConfig(dim=32, stem_width=8, keypoints=8, condition_dim=64,
                         layers=2, projections=16, frameskip=2, chunk_size=4, integration_steps=3)
    batch = dict(history=frames[:, :2], target=frames[:, 2], goal=frames[:, 3],
                 actions=actions, remaining=actions.new_ones(len(actions)))
    wam = train(config, batch)
    with torch.no_grad():
        history = wam.encode(batch["history"])
        goal = wam.encoder(batch["goal"])
    plan = wam.plan(history, goal, horizon=4, candidates=3, updates=2)
    print("First action chunk", plan.actions[:, :config.frameskip].shape)
    print("Best goal error per iteration", plan.trace.cpu().tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    demo(parser.parse_args().device)
