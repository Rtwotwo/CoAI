"""Check reward baselines and the token-to-sequence aggregation boundary."""

import math

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer, gspo_loss, relative_advantages, sequence_log_ratio


def test_group_baselines():
    rewards = torch.tensor([[1., 2., 6.], [3., 3., 3.]], requires_grad=True)
    loo = relative_advantages(rewards, "leave_one_out")
    assert not loo.requires_grad
    torch.testing.assert_close(loo, torch.tensor([[-3., -1.5, 4.5], [0., 0., 0.]]))
    centered = relative_advantages(rewards, "center")
    torch.testing.assert_close(centered, rewards - rewards.mean(-1, keepdim=True))
    standardized = relative_advantages(rewards)
    torch.testing.assert_close(standardized[0].square().mean(), torch.tensor(1.))
    assert standardized[1].count_nonzero() == 0


def test_sequence_clipping_after_length_normalization():
    # The first two likelihood changes cancel. Independent token clipping
    # would produce a different loss and erase one of the two gradients.
    current = torch.tensor([[math.log(2), -math.log(2)], [1., math.nan], [-1., math.nan]],
                           requires_grad=True)
    behavior = torch.zeros_like(current, requires_grad=True)
    mask = torch.tensor([[True, True], [True, False], [True, False]])
    rewards = torch.tensor([1., 1., -1.], requires_grad=True)
    result = gspo_loss(current, behavior, rewards, mask, clip_low=0.1, clip_high=0.2)
    torch.testing.assert_close(result.loss, torch.tensor(-(1 + 1.2 - 0.9) / 3))
    torch.testing.assert_close(result.clip_fraction, torch.tensor(2 / 3))
    result.loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[-1/6, -1/6], [0., 0.], [0., 0.]]))
    assert rewards.grad is None and behavior.grad is None


def test_repeated_action_invariance_and_empty_response():
    a, b = torch.randn(2, 3, 4)
    valid = torch.ones_like(a, dtype=torch.bool)
    base = sequence_log_ratio(a, b, valid)
    torch.testing.assert_close(
        base, sequence_log_ratio(a.repeat(1, 3), b.repeat(1, 3), valid.repeat(1, 3)),
    )
    valid[0] = False
    with pytest.raises(ValueError):
        sequence_log_ratio(a, b, valid)


def test_sequence_trainer_updates_policy():
    model = CausalLM(CoAIConfig(19, dim=16, heads=2, hidden_dim=32, layers=1))
    cfg = GRPOConfig(
        max_new_tokens=4, group_size=3, epochs=1, batch_size=6,
        importance="sequence", baseline="leave_one_out", clip_low=0.002, clip_high=0.003,
    )
    trainer = GRPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=1e-3), cfg)
    before = model.embedding.weight.detach().clone()
    prompts = torch.randint(19, (2, 4))
    stats = trainer.step(prompts, lambda p, r, m: torch.arange(r.size(0)).float())
    assert stats["updates"] == 1 and stats["gradient_norm"] > 0
    assert not torch.equal(before, model.embedding.weight)
    with pytest.raises(ValueError):
        GRPOConfig(importance="sequence", per_sequence=False)
