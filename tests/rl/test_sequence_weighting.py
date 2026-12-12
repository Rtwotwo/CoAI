"""Independent checks for response weighting and numerical stability."""

import math

import pytest
import torch

from coai.rl import GRPOConfig, VESPOConfig, grouped_policy_loss, vespo_weights


def test_gamma_kernel_uses_product_and_detaches_both_signs():
    # Two ratios of sqrt(2) give a trajectory ratio of two.
    delta = torch.tensor([[math.log(2) / 2] * 2, [math.log(2), float("nan")]],
                         dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True], [True, False]])
    advantage = torch.tensor([1., -1.])
    weights = vespo_weights(delta, mask, advantage)
    assert not weights.requires_grad
    expected = torch.tensor([4 * math.exp(-3), 8 * math.exp(-2)], dtype=torch.float64)
    torch.testing.assert_close(weights, expected)
    current = (delta.detach() - 2).requires_grad_()
    result = grouped_policy_loss(current, torch.full_like(current, -2), advantage, mask, method="vespo")
    result.loss.backward()
    gradient = torch.tensor([[-expected[0], -expected[0]], [expected[1], 0.]], dtype=torch.float64)
    torch.testing.assert_close(current.grad, gradient / 3)


def test_luspo_scales_each_clipped_response_individually():
    current = torch.tensor([[-1., -1., -1.], [-2., -2., -2.]], requires_grad=True)
    behavior = torch.tensor([[-2., -2., -2.], [-2., -2., -2.]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    result = grouped_policy_loss(current, behavior, torch.tensor([2., -1.]), mask, method="luspo")
    assert result.loss.item() == pytest.approx((-3 * 1.2 * 2 + 1) / 2)
    result.loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0., 0., 0.], [0.5, 0., 0.]]))
    assert GRPOConfig(loss_type="luspo", importance="sequence").objective_name == "luspo"


def test_stable_saturated_gradient_and_invalid_gamma_parameters():
    current = torch.tensor([[-0.1]], requires_grad=True)
    previous = torch.tensor([[-1000.]])
    mask = torch.ones_like(current, dtype=torch.bool)
    for method in ("grpo", "dapo", "vespo"):
        result = grouped_policy_loss(current, previous, torch.ones(1), mask, method=method)
        assert torch.autograd.grad(result.loss, current)[0].item() == 0
    with pytest.raises(ValueError):
        VESPOConfig(k_positive=0)
    with pytest.raises(ValueError):
        VESPOConfig(rate_negative=float("nan"))
