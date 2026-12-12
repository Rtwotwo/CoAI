"""Compare a grouped language model update with a separate off-policy trajectory."""

import torch

from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer, vtrace, vtrace_loss


def reward(prompts: torch.Tensor, replies: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Reward matching the parity of the final prompt token on each valid action."""
    matches = replies.remainder(2) == prompts[:, -1:].remainder(2)
    return (matches & valid).sum(1).float() / valid.sum(1)


def main() -> None:
    """Run independent examples with no checkpoint or external reward service."""
    torch.manual_seed(31)
    torch.set_num_threads(1)
    model = CausalLM(CoAIConfig(
        vocab_size=32, dim=32, hidden_dim=64, heads=4, layers=2,
        patterns=("rwkv", "dilated"), window=4,
    ))
    options = GRPOConfig(
        group_size=4, importance="sequence", baseline="standardize",
        max_new_tokens=6, epochs=2, clip_low=0.002, clip_high=0.003,
    )
    trainer = GRPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=0.0001), options)
    metrics = trainer.step(torch.randint(32, (2, 4)), reward)
    print(f"Grouped policy update {metrics}")

    # The first trajectory truncates after two actions. Its critic bootstrap
    # is 3. The second trajectory ends at the third action with no bootstrap.
    logits = torch.randn(2, 3, 4, requires_grad=True)
    current = logits.log_softmax(-1)[..., 0]
    behavior = current.detach() - 0.1
    rewards = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    done = torch.tensor([[False, False, False], [False, False, True]])
    values = torch.tensor([[0., 0., 3., 0.], [0., 0., 0., 0.]], requires_grad=True)
    targets = vtrace(current, behavior, rewards, values, done, valid=valid, gamma=0.5)
    torch.testing.assert_close(targets.values, torch.tensor([[1.75, 1.5, 0.], [0.25, 0.5, 1.]]))
    loss = vtrace_loss(current, values, targets, valid)
    loss.backward()
    print(f"Off-policy critic targets {targets.values.tolist()}")


if __name__ == "__main__":
    main()
