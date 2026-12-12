"""Run a small supervised step followed by a grouped policy update on CPU."""

import torch

from coai import CausalLM, DecoderConfig
from coai.rl import group_advantages, ppo_loss, token_log_probs


def main() -> None:
    """Train on synthetic IDs; the toy reward favors higher final token IDs."""
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = DecoderConfig(
        vocab_size=64, dim=32, hidden_dim=64, layers=4, heads=4, kv_heads=2,
        patterns=("sink", "csa", "csa_reuse", "kda"), window=4, block_size=2, top_k=2,
    )
    model = CausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tokens = torch.randint(config.vocab_size, (2, 16))
    loss = model.loss(tokens)
    loss.backward()
    optimizer.step()
    print(f"Language loss: {loss.item():.4f}")

    # Each prompt has four independent, on-policy completions.
    prompts = tokens[:, :8].repeat_interleave(4, dim=0)
    samples = model.generate(prompts, max_new_tokens=4, temperature=1.0)
    with torch.no_grad():
        previous = token_log_probs(model(samples), samples)
        rewards = samples[:, -1].reshape(2, 4)
        advantages = group_advantages(rewards).reshape(-1, 1).expand_as(previous)
        response = torch.zeros_like(previous, dtype=torch.bool)
        response[:, prompts.size(1) - 1:] = True

    optimizer.zero_grad(set_to_none=True)
    current = token_log_probs(model(samples), samples)
    policy = ppo_loss(current, previous, advantages, response)
    policy.backward()
    # The initial centered surrogate can be zero despite a nonzero gradient.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    print(f"Policy gradient norm: {norm.item():.4f}")


if __name__ == "__main__":
    main()
