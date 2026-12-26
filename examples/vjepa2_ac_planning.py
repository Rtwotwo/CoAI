"""Offline V-JEPA 2-AC planning on synthetic tensors. https://arxiv.org/abs/2506.09985"""

import torch

from coai.models.jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from coai.models.jepa.vjepa2_ac.planning import plan_vjepa2_ac


def main():
    torch.manual_seed(7)
    cfg = VJEPA2ACConfig()
    model = VJEPA2ACModel(cfg).eval()
    start, next_observation, goal = torch.randn(3, 1, cfg.patches, cfg.dim)
    state, next_state = torch.randn(2, 1, cfg.action_dim)

    # Addition is a synthetic transition rule for these arbitrary coordinates.
    search = dict(horizon=3, motion_model=torch.add, candidates=24, elites=4,
                  iterations=3, chunk_size=5)
    plan = model.plan(start, goal, state, seed=11, **search)
    print("Synthetic first action", plan.actions[0, 0].tolist())
    print("Terminal latent MAE with random weights", plan.cost.item())

    # Use another supplied observation, keeping only a shifted proposal mean.
    revised = plan_vjepa2_ac(model, next_observation, goal, next_state, seed=12,
                             initial_mean=plan.shifted_mean(), **search)
    print("Replanned trajectory shape", tuple(revised.predictions.shape))


if __name__ == "__main__":
    main()
