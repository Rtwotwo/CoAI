"""Compare objective implementations on tiny synthetic trajectories and pairs."""

from copy import deepcopy

import torch

from coai import CausalLM, CoAIConfig
from coai.optim import build_optimizer
from coai.rl import GRPOConfig, GRPOTrainer, POLICY_LOSSES, PreferenceBatch, preference_loss
from coai.rl.preference import OBJECTIVES, REFERENCE_FREE


def reward(prompts, responses, mask):
    """Give higher scores to responses with a larger mean token ID."""
    total = responses.float().masked_fill(~mask, 0).sum(-1)
    return total / mask.sum(-1) / 32


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    original = CausalLM(CoAIConfig(32, dim=16, heads=2, hidden_dim=32, layers=1))
    reference = deepcopy(original).eval().requires_grad_(False)
    prompts = torch.tensor([[1, 2], [3, 4]])

    for name in POLICY_LOSSES:
        # Reinitialize policy, optimizer and random stream for every comparison.
        actor = deepcopy(original)
        generator = torch.Generator().manual_seed(23)
        options = GRPOConfig(
            loss_type=name, max_new_tokens=5, group_size=4, batch_size=8, epochs=2,
            clip_high=0.28 if name == "dapo" else 0.2, kl_coef=0.01, eos_token_id=0,
        )
        trainer = GRPOTrainer(actor, build_optimizer(actor, "adamw"), options, reference=reference)
        if name == "dapo":
            selected = trainer.collect_dynamic(
                [prompts, prompts + 4, prompts + 8], reward, target_groups=2,
                max_batches=3, generator=generator,
            )
            stats = trainer.update(selected.rollout, generator=generator)
        else:
            stats = trainer.step(prompts, reward, generator=generator)
        print(f"{name:10} updates={stats['updates']:.0f} gradient_norm={stats['gradient_norm']:.5f}")

    # Only response tokens contribute to the pair objective.
    chosen = torch.tensor([[1, 2, 8, 9], [3, 4, 6, 7]])
    rejected = torch.tensor([[1, 2, 4, 3], [3, 4, 2, 1]])
    mask = torch.tensor([[False, False, True, True]]).expand_as(chosen)
    pairs = PreferenceBatch(chosen, rejected, mask, mask)
    for name in OBJECTIVES:
        actor = deepcopy(original)
        optimizer = build_optimizer(actor, "adamw")
        baseline = None if name in REFERENCE_FREE else reference
        result = preference_loss(actor, pairs, method=name, reference=baseline)
        result.loss.backward()
        optimizer.step()
        print(f"{name:10} loss={result.loss.item():.5f}")


if __name__ == "__main__":
    main()
