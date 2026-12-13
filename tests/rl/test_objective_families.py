"""Gradient and integration oracles for group and preference optimization."""

from copy import deepcopy

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai.rl import (
    GRPOConfig, GRPOTrainer, POLICY_LOSSES, PreferenceBatch, grouped_policy_loss,
    overlength_penalty, preference_loss,
)
from coai.rl.preference import OBJECTIVES, REFERENCE_FREE, pairwise_terms


def actor():
    return CausalLM(CoAIConfig(13, dim=16, heads=2, hidden_dim=24, layers=1))


@pytest.mark.parametrize("method", POLICY_LOSSES)
def test_valid_policy_gradients_and_detached_behavior(method):
    scores = torch.tensor([[-0.5, -1.0], [-0.1, float("nan")]], requires_grad=True)
    previous = scores.detach().clone().requires_grad_()
    mask = torch.tensor([[True, True], [True, False]])
    advantage = torch.tensor([1., -1.], requires_grad=True)
    result = grouped_policy_loss(scores, previous, advantage, mask, method=method, horizon=4)
    result.loss.backward()
    if method in ("dapo", "cispo", "vespo", "bilateral_dgpo"):
        expected = [-1 / 3, 1 / 3]
    elif method == "dr_grpo":
        expected = [-1 / 8, 1 / 8]
    elif method in ("rloo", "luspo"):
        expected = [-0.5, 0.5]
    else:
        expected = [-0.25, 0.5]
    torch.testing.assert_close(scores.grad, torch.tensor([[expected[0]] * 2, [expected[1], 0.]]))
    assert previous.grad is None and advantage.grad is None


def test_clipped_coefficient_retains_gradient_and_soft_gate_remains_smooth():
    current = torch.tensor([[-0.5]], requires_grad=True)
    behavior = torch.tensor([[-2.]])
    valid = torch.ones_like(current, dtype=torch.bool)
    derivatives = {}
    for method in ("grpo", "sapo", "cispo"):
        result = grouped_policy_loss(
            current, behavior, torch.ones(1), valid, method=method, importance_cap=1.7,
        )
        derivatives[method] = torch.autograd.grad(result.loss, current)[0].item()
    assert derivatives["grpo"] == 0
    assert derivatives["sapo"] < 0
    assert derivatives["cispo"] == pytest.approx(-1.7)
    torch.testing.assert_close(overlength_penalty(torch.tensor([1, 6, 7, 8, 9]), 8, 2),
                               torch.tensor([0., 0., -0.5, -1., -1.]))


@pytest.mark.parametrize("method", POLICY_LOSSES)
def test_trainer_step_with_reference_and_reward_baseline(method):
    model = actor()
    reference = deepcopy(model).eval()
    config = GRPOConfig(
        max_new_tokens=3, group_size=3, loss_type=method, epochs=2,
        batch_size=3, kl_coef=0.01, length_buffer=1 if method == "dapo" else 0,
    )
    trainer = GRPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=0.001), config, reference=reference)
    ids = torch.randint(13, (2, 4))
    rollout = trainer.collect(ids, lambda p, r, m: torch.arange(6).float())
    assert rollout.reference.shape == rollout.advantages.shape
    before = model.embedding.weight.detach().clone()
    result = trainer.update(rollout)
    assert result["updates"] == (1 if method == "rloo" else 4)
    assert not torch.equal(before, model.embedding.weight)
    assert all(p.grad is None for p in reference.parameters())


@pytest.mark.parametrize("name", OBJECTIVES)
def test_offline_preference_methods_do_not_update_reference(name):
    model = actor()
    ref = None if name in REFERENCE_FREE else deepcopy(model)
    chosen = torch.tensor([[2, 3, 4, 5], [3, 2, 1, 4]])
    rejected = torch.tensor([[2, 3, 6, 7], [3, 2, 8, 5]])
    mask = torch.tensor([[False, False, True, True], [False, False, True, False]])
    batch = PreferenceBatch(chosen, rejected, mask, mask)
    result = preference_loss(model, batch, method=name, reference=ref)
    assert result.loss.isfinite()
    result.loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    if ref is not None:
        assert all(p.grad is None for p in ref.parameters())


def test_anchor_formulas_and_near_certain_log_odds():
    zero = torch.zeros(2)
    for method in ("apo_down", "apo_zero", "hinge"):
        torch.testing.assert_close(pairwise_terms(method, zero, zero, 0.1), torch.ones(2))
    logp = torch.tensor([-1e-12, -1000.], dtype=torch.double, requires_grad=True)
    loss = pairwise_terms("orpo", logp, logp.flip(0), 0.2)
    assert loss.isfinite().all()
    loss.sum().backward()
    assert logp.grad.isfinite().all()
