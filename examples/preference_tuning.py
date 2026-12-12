"""Tune a weight-only INT4 decoder on small synthetic preference pairs."""

from copy import deepcopy

import torch

from coai import CausalLM, DecoderConfig
from coai.optim import build_optimizer
from coai.rl import PreferenceBatch, preference_loss
from coai.tuning import add_adapters, merge_adapters, quantize_linears


def main() -> None:
    """Compare preference rules at initialization and optimize a fixed DPO batch."""
    torch.manual_seed(19)
    torch.set_num_threads(1)
    config = DecoderConfig(
        vocab_size=64, dim=64, heads=4, kv_heads=2, hidden_dim=96, layers=2,
        patterns=("window", "dense"), window=8,
    )
    policy = CausalLM(config)
    quantize_linears(policy, bits=4, group_size=32)
    reference = deepcopy(policy).requires_grad_(False).eval()
    paths = add_adapters(policy, targets=("query", "value"), rank=4, alpha=8)
    optimizer = build_optimizer(policy, "adafactor", lr=0.01, weight_decay=0.0)
    prompts = torch.randint(config.vocab_size, (4, 5))
    chosen = torch.cat((prompts, torch.tensor([[9, 8, 7, 1]]).expand(4, -1)), dim=1)
    rejected = torch.cat((prompts, torch.tensor([[2, 3, 1, 0]]).expand(4, -1)), dim=1)
    columns = torch.arange(chosen.size(1)).expand_as(chosen)
    responses = columns >= prompts.size(1)
    batch = PreferenceBatch(chosen, rejected, responses, responses & (rejected != 0))

    print(f"Adapted projections: {len(paths)}")
    for method in ("dpo", "ipo", "simpo"):
        baseline = None if method == "simpo" else reference
        result = preference_loss(policy, batch, reference=baseline, method=method, beta=0.5)
        print(f"{method}: {result.loss.item():.5f}")
    for step in range(6):
        optimizer.zero_grad(set_to_none=True)
        result = preference_loss(policy, batch, reference=reference, beta=0.5)
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"step={step} loss={result.loss.item():.5f} margin={result.margin.mean().item():.5f}")
    policy.eval()
    with torch.no_grad():
        adapted = policy(chosen)
        merge_adapters(policy)
        torch.testing.assert_close(adapted, policy(chosen), atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    main()
