"""Train and roll out V-JEPA 2-AC on synthetic features. https://arxiv.org/abs/2506.09985"""

import torch

from coai.models.jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel


def main():
    torch.manual_seed(7)
    config = VJEPA2ACConfig()
    model = VJEPA2ACModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
    latents = torch.randn(2, 5, config.patches, config.dim)
    states = torch.randn(2, 5, config.action_dim)
    actions = states.diff(dim=1)
    report = model(latents=latents, actions=actions, states=states)
    report.loss.backward()
    optimizer.step()
    print(f"Teacher forcing {report.teacher_forcing_loss.item():.5f}, rollout {report.rollout_loss.item():.5f}")

    model.eval()
    with torch.no_grad():
        future = model.rollout(latents[:, 0], actions, states[:, :-1])
    print("Forecast shape", tuple(future.shape))


if __name__ == "__main__":
    main()
