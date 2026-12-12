"""Hand-computed trajectory returns and boundary cases for V-trace."""

import math

import pytest
import torch

from coai.rl import gae, vtrace, vtrace_loss


def test_on_policy_targets_match_gae():
    rewards = torch.randn(3, 7)
    values = torch.randn(3, 8)
    done = torch.rand(3, 7) < 0.35
    scores = torch.randn(3, 7)
    advantages, returns = gae(rewards, values, done, gamma=0.93, lam=1)
    result = vtrace(scores, scores, rewards, values, done, gamma=0.93)
    torch.testing.assert_close(result.values, returns)
    torch.testing.assert_close(result.advantages, advantages)


def test_trace_correction_and_separate_actor_cap():
    # With V=0, gamma=1 and rewards [2, 4], the second correction is 4.
    # At t=0, rho=.5 and c=.25 give .5*2 + .25*4 = 2.
    log_probs = torch.tensor([[-math.log(2), 0.]])
    behavior = torch.tensor([[0., -10000.]])
    rewards = torch.tensor([[2., 4.]])
    values = torch.zeros(1, 3)
    done = torch.tensor([[False, True]])
    result = vtrace(log_probs, behavior, rewards, values, done, gamma=1, c_clip=0.25, policy_clip=0.75)
    torch.testing.assert_close(result.values, torch.tensor([[2., 4.]]))
    torch.testing.assert_close(result.advantages, torch.tensor([[3., 3.]]))
    torch.testing.assert_close(result.clipped_rho, torch.tensor([[0.5, 1.]]))


def test_padding_truncation_and_terminal_reset():
    valid = torch.tensor([[True, True, False], [True, True, True]])
    terminated = torch.tensor([[False, False, False], [True, False, True]])
    scores = torch.zeros(2, 3, requires_grad=True)
    rewards = torch.tensor([[1., 2., math.nan], [1., 2., 4.]])
    values = torch.tensor([[1., 1., 8., math.nan], [0., 0., 0., math.nan]], requires_grad=True)
    result = vtrace(scores, scores, rewards, values, terminated, valid=valid, gamma=0.5)
    assert not result.values.requires_grad and not result.advantages.requires_grad
    torch.testing.assert_close(result.values, torch.tensor([[4., 6., 0.], [1., 4., 4.]]))
    loss = vtrace_loss(scores, values, result, valid)
    loss.backward()
    assert loss.isfinite() and scores.grad.isfinite().all() and values.grad.isfinite().all()
    assert values.grad[0, 2:].count_nonzero() == 0
    assert values.grad[:, -1].count_nonzero() == 0
    assert scores.grad[0, 2] == 0


@pytest.mark.parametrize("options", [
    {"gamma": -0.2}, {"trace_lambda": 1.1}, {"rho_clip": 0.5, "c_clip": 1.0},
    {"valid": torch.tensor([[True, False, True]])},
])
def test_reject_invalid_trajectory(options):
    zeros = torch.zeros(1, 3)
    with pytest.raises(ValueError):
        vtrace(zeros, zeros, zeros, torch.zeros(1, 4), zeros.bool(), **options)
