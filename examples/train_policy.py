"""Train small PPO and GRPO policies using a synthetic response-level reward."""

from copy import deepcopy

import torch
from torch import Tensor

from coai import CausalLM, DecoderConfig
from coai.optim import build_optimizer
from coai.rl import ActorCritic, GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer


def reward(prompts: Tensor, responses: Tensor, mask: Tensor) -> Tensor:
    """Prefer response IDs close to the last prompt ID, ignoring padding after EOS."""
    distance = (responses - prompts[:, -1:]).abs().float()
    return 1 - (distance * mask).sum(1) / (mask.sum(1) * 31)


def main() -> None:
    """Run value-based and group-relative training on independent policies."""
    torch.set_num_threads(1)
    torch.manual_seed(11)
    config = DecoderConfig(
        vocab_size=32, layers=2, heads=4, dim=32, hidden_dim=64, patterns=("kda", "mla"),
        delta_chunk_size=4, latent_rank=16,
    )
    prompts = torch.randint(32, (4, 8))
    actor = ActorCritic(CausalLM(config))
    trainer = PPOTrainer(
        actor, build_optimizer(actor, "adamw"),
        PPOConfig(max_new_tokens=8, eos_token_id=0, batch_size=2, epochs=2),
    )
    print("PPO:", trainer.step(prompts, reward))

    policy = CausalLM(config)
    reference = deepcopy(policy).requires_grad_(False).eval()
    grouped = GRPOTrainer(
        policy, build_optimizer(policy, "lion", lr=1e-4),
        GRPOConfig(group_size=4, max_new_tokens=8, batch_size=4, eos_token_id=0, kl_coef=0.02),
        reference=reference,
    )
    print("GRPO:", grouped.step(prompts, reward))


if __name__ == "__main__":
    main()
