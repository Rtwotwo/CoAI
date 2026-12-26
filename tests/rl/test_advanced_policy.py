"""Scalar reference and policy gradients for https://arxiv.org/pdf/2610.13020v2."""

import math

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer
from coai.rl.grouped.advanced_policy import TAPOConfig, tapo_loss
from coai.rl.rollout import evaluate_actions


def _reference(ratios, advantages, mask, config):
    """Evaluate Eqs. (9), (13)-(15) with products and a scalar clipped minimum."""
    loss, outside = 0.0, 0
    gradient = torch.zeros_like(ratios)
    for i, row in enumerate(mask.tolist()):
        length = sum(row)
        horizon = config.horizon or length
        divisor = len(mask) * length if config.per_sequence else mask.sum().item()
        product, t = 1.0, 0
        for j, valid in enumerate(row):
            if not valid:
                continue
            t += 1
            product *= ratios[i, j].item()
            weight = product ** (1 / t)
            scale = 1 if horizon == 1 else (t ** -0.5 - horizon ** -0.5) / (1 - horizon ** -0.5)
            lo = 1 - ((1 - scale) * config.clip_low_min + scale * config.clip_low_max)
            hi = 1 + ((1 - scale) * config.clip_high_min + scale * config.clip_high_max)
            outside += int(weight < lo or weight > hi)
            a = advantages[i].item()
            clipped = min(hi, max(lo, weight))
            loss -= min(weight * a, clipped * a) / divisor
            if weight * a <= clipped * a:
                gradient[i, j] = -a * weight / divisor
    return loss, gradient, outside / mask.sum().item()


@pytest.mark.parametrize("config", [
    TAPOConfig(),
    TAPOConfig(per_sequence=False),
    TAPOConfig(horizon=6, clip_low_max=0.13, clip_high_max=0.24, clip_low_min=0.02, clip_high_min=0.03),
])
def test_prefix_products_dynamic_bounds_reduction_and_gradients(config):
    ratios = torch.tensor([
        [1.06, 0, 1.05, 1.11, 0.90],
        [0, 0.93, 0.85, 0, 1.35],
        [1.16, 0, 0, 0, 0],
        [1.55, 1.05, 0, 0, 0],
    ], dtype=torch.float64)
    mask = ratios > 0
    current = (ratios.log() - 3).masked_fill(~mask, math.nan).requires_grad_()
    old = torch.full_like(current, -3).masked_fill(~mask, -math.inf).requires_grad_()
    advantages = torch.tensor([1.3, -0.7, 0.5, -1.0], dtype=torch.float64, requires_grad=True)
    expected, gradient, fraction = _reference(ratios, advantages, mask, config)
    result = tapo_loss(current, old, advantages, mask, config=config)
    assert result.loss.item() == pytest.approx(expected, abs=1e-12)
    assert result.clip_fraction.item() == pytest.approx(fraction)
    assert not result.clip_fraction.requires_grad
    result.loss.backward()
    torch.testing.assert_close(current.grad, gradient, rtol=1e-12, atol=1e-12)
    assert old.grad is None and advantages.grad is None


def test_last_action_uses_prefix_value_but_only_local_gradient():
    mask = torch.tensor([[True, False, True, True]])
    current = (torch.tensor([[1.2, 1., 1.2, 0.5]], dtype=torch.float64).log() - 2).requires_grad_()
    old = torch.full_like(current, -2)
    advantages = torch.tensor([[0., math.nan, 0., 1.]], requires_grad=True)
    result = tapo_loss(current, old, advantages, mask)
    expected = -(1.2 * 1.2 * 0.5) ** (1 / 3) / 3
    assert result.loss.item() == pytest.approx(expected)
    result.loss.backward()
    torch.testing.assert_close(current.grad, current.new_tensor([[0., 0., 0., expected]]))
    assert advantages.grad is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_on_policy_reduced_precision_and_masked_padding(dtype):
    current = torch.full((2, 4), -2., dtype=dtype, requires_grad=True)
    mask = torch.tensor([[False, True, False, True], [True, True, True, True]])
    result = tapo_loss(current, current.detach(), torch.tensor([1., -1.]), mask)
    assert result.loss.dtype == torch.float32
    assert result.loss.item() == result.clip_fraction.item() == 0
    result.loss.backward()
    torch.testing.assert_close(current.grad, current.new_tensor([[0, -0.25, 0, -0.25], [0.125] * 4]))


def test_extreme_ratios_are_bounded_only_on_the_selected_branches():
    mask = torch.ones(3, 1, dtype=torch.bool)
    current = torch.tensor([[-1.], [-1001.], [-1.]], requires_grad=True)
    old = torch.tensor([[-1001.], [-1.], [-1001.]])
    result = tapo_loss(current, old, torch.tensor([1., -1., 0.]), mask)
    assert result.loss.item() == pytest.approx((-1.2 + 0.8) / 3)
    result.loss.backward()
    assert torch.equal(current.grad, torch.zeros_like(current))

    opposite = torch.tensor([-1., 1., 0.])
    with pytest.raises(FloatingPointError, match="loss"):
        tapo_loss(current, old, opposite, mask)
    bounded = tapo_loss(current, old, opposite, mask, config=TAPOConfig(dual_clip=True))
    assert bounded.loss.item() == pytest.approx((10 - 0.5) / 3)
    gradient, = torch.autograd.grad(bounded.loss, current)
    assert torch.equal(gradient, torch.zeros_like(current))


@pytest.mark.parametrize("options", [
    {"clip_low_max": 1.0}, {"clip_low_min": -0.01}, {"clip_high_max": math.inf},
    {"clip_low_max": math.nan}, {"clip_high_min": 0.21}, {"clip_low_min": 0.3},
    {"horizon": 0}, {"horizon": True}, {"dual_clip": True, "clip_low_max": 0.6},
])
def test_invalid_schedule(options):
    with pytest.raises(ValueError):
        TAPOConfig(**options)


def test_invalid_scores_masks_advantages_and_horizon():
    score = torch.zeros(2, 3)
    mask = torch.ones_like(score, dtype=torch.bool)
    advantage = torch.ones(2)
    bad = score.clone()
    bad[1, 2] = math.nan
    for args in [
        (score, score[:1], advantage, mask),
        (score, score, advantage[:, None], mask),
        (score, score, advantage, mask.float()),
        (score, score, advantage, mask[:, :2]),
        (score, score, advantage, mask & torch.tensor([[True], [False]])),
        (bad, score, advantage, mask),
        (score, bad, advantage, mask),
        (score, score, bad, mask),
        (score[:0], score[:0], advantage[:0], mask[:0]),
    ]:
        with pytest.raises(ValueError):
            tapo_loss(*args)
    with pytest.raises(TypeError):
        tapo_loss(score.long(), score, advantage, mask)
    with pytest.raises(ValueError, match="horizon"):
        tapo_loss(score, score, advantage, mask, config=TAPOConfig(horizon=2))


def test_coai_rollout_trains_actor_and_preserves_behavior():
    model = CausalLM(CoAIConfig(16, dim=16, heads=2, hidden_dim=32, layers=1)).eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sampling = GRPOConfig(group_size=4, max_new_tokens=5, eos_token_id=0)
    collector = GRPOTrainer(model, optimizer, sampling)

    def reward(prompts, responses, mask):
        return responses.float().masked_fill(~mask, 0).sum(1) / mask.sum(1)

    batch = collector.collect(torch.tensor([[1, 2], [3, 4]]), reward)
    original = batch.old_log_probs.clone()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        current, _, _ = evaluate_actions(
            model, batch.tokens, batch.prompt_length, sampling.temperature, mask=batch.mask,
        )
        if step == 0:
            torch.testing.assert_close(current[batch.mask], original[batch.mask])
        else:
            assert not torch.allclose(current[batch.mask], original[batch.mask])
        result = tapo_loss(current, batch.old_log_probs, batch.advantages, batch.mask)
        result.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        assert norm > 0
        optimizer.step()
    torch.testing.assert_close(batch.old_log_probs, original)
