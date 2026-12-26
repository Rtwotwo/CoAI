"""One tiny Wan update and a guided RGB clip from synthetic text features."""

import torch

from coai import AutoConfig, AutoModelForVideoGeneration


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("wan")
    model = AutoModelForVideoGeneration.from_config(config)
    text = torch.randn(1, 8, config.transformer.text_dim)
    clip = torch.rand(1, 3, 9, 32, 48) * 2 - 1
    optimizer = torch.optim.AdamW(model.transformer.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss = model.training_loss(clip, text)
    loss.loss.backward()
    optimizer.step()
    result = model.generate(
        text, frames=9, height=32, width=48, steps=4, solver="heun",
        negative=torch.zeros_like(text), guidance=2, batch_guidance=True,
        generator=torch.Generator().manual_seed(53),
    )
    assert result.frames.shape == clip.shape and result.frames.isfinite().all()
    print("Velocity loss", float(loss.loss.detach()))
    print("Normalized latents", tuple(result.latents.shape))
    print("RGB clip", tuple(result.frames.shape), "Transformer calls", result.evaluations)


if __name__ == "__main__":
    main()
