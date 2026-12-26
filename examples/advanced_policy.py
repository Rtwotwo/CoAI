"""Train a tiny CoAI decoder with TAPO (https://arxiv.org/pdf/2610.13020v2)."""

import torch
from torch import Tensor

from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer
from coai.rl.grouped.advanced_policy import TAPOConfig, tapo_loss
from coai.rl.rollout import evaluate_actions


def reward(prompts: Tensor, responses: Tensor, mask: Tensor) -> Tensor:
    """Score a response by whether its last sampled token matches prompt parity."""
    last = responses.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
    return (last % 2 == prompts[:, -1] % 2).float()


def main() -> None:
    torch.manual_seed(31)
    torch.set_num_threads(1)
    # Keep dropout disabled during sampling and rescoring. Autograd stays on.
    actor = CausalLM(CoAIConfig(32, dim=16, heads=2, hidden_dim=32, layers=1)).eval()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=3e-4)
    sampling = GRPOConfig(group_size=8, max_new_tokens=8, eos_token_id=0)
    collector = GRPOTrainer(actor, optimizer, sampling)
    options = TAPOConfig(per_sequence=False, dual_clip=True)
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])
    batch = collector.collect(prompts, reward, generator=torch.Generator().manual_seed(17))

    # Hold the behavior policy scores and standardized group advantages fixed.
    # The second pass exercises prefix corrections after the first update.
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        current, _, _ = evaluate_actions(
            actor, batch.tokens, batch.prompt_length, sampling.temperature, mask=batch.mask,
        )
        result = tapo_loss(current, batch.old_log_probs, batch.advantages, batch.mask, config=options)
        result.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"step={step + 1} loss={result.loss.item():.6f} "
              f"clip_fraction={result.clip_fraction.item():.3f} grad_norm={norm.item():.4f}")


if __name__ == "__main__":
    main()
