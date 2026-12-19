"""Train tiny masked and block diffusion LMs with identical corruption replays.

References
----------
https://arxiv.org/abs/2502.09992
https://arxiv.org/abs/2503.09573
"""

import argparse

import torch

from coai import AutoModelForMaskedLM, BD3LMConfig, LLaDAConfig
from coai.losses import MaskedDiffusionLoss


def train_step(family, device):
    """Compare both objective paths, then update the model with tiled gradients."""
    dims = dict(vocab_size=257, mask_token_id=256, dim=32, heads=4, hidden_dim=64, layers=2)
    tokens = torch.randint(256, (3, 13), device=device)
    if family == "llada":
        config = LLaDAConfig(**dims, kv_heads=2)
        # Only the completion is eligible. Last-row padding is invisible.
        tokens[-1, -2:] = -1
        prefix = torch.tensor([1, 5, 3], device=device)
        positions = torch.arange(tokens.size(1), device=device)
        options = dict(eligible=positions >= prefix[:, None], valid=tokens >= 0,
                       probabilities=torch.tensor([.2, .7, 1.], device=device))
    else:
        config = BD3LMConfig(**dims, block_size=4, tiled=True)
        # Four blocks including the single final token.
        options = dict(time=torch.tensor([[.2, .6, .8, 1.]], device=device).expand(3, -1))

    model = AutoModelForMaskedLM.from_config(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = torch.Generator(device=device).manual_seed(101)
    before = rng.get_state()
    original = model.training_objective(tokens, generator=rng, **options)
    original.loss.backward()
    expected = [p.grad.detach().clone() for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)

    # Reset only the corruption RNG. The tiled objective owns no weights.
    rng.set_state(before)
    policy = MaskedDiffusionLoss(token_chunk_size=8, vocab_chunk_size=64)
    result = model.training_objective(tokens, generator=rng, projection_loss=policy, **options)
    result.loss.backward()
    assert torch.equal(result.selected, original.selected)
    torch.testing.assert_close(result.loss, original.loss, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close([p.grad for p in model.parameters()], expected, rtol=2e-4, atol=1e-5)
    optimizer.step()
    print(f"{family} selected={result.selected.sum().item()} loss={result.loss.item():.6f} gradients=ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(73)
    for family in ("llada", "bd3lm"):
        train_step(family, args.device)


if __name__ == "__main__":
    main()
