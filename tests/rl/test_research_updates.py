"""Closed-form credit, diffusion policy and trust-region test cases."""

from copy import deepcopy

import pytest
import torch
from torch import nn

import coai
from coai import rl


def test_gdpo_and_group_filter():
    x = torch.tensor([[[0., 1.], [0., 0.], [1., 1.]], [[2., 2.], [2., 2.], [2., 2.]]])
    result = rl.gdpo_advantages(x)
    torch.testing.assert_close(result[0], torch.tensor([0., -3 ** .5, 3 ** .5]), atol=1e-6, rtol=1e-5)
    assert not result[1].any()
    lengths = torch.tensor([4, 1, 1, 2, 3, 1])
    keep = rl.gfpo_indices(torch.arange(4) < lengths[:, None], 3, 2)
    assert keep.tolist() == [1, 2, 5, 3]


def test_tree_credit_and_entropy_filter():
    ids = torch.tensor([[[0, 1, -1], [0, 2, -1]]])
    credit = rl.arpo_shared_credit(torch.tensor([[0., 2.]]), ids)
    torch.testing.assert_close(credit, torch.tensor([[[0., -1., 0.], [0., 1., 0.]]]))
    mask = torch.ones(2, 3, dtype=torch.bool)
    logp = torch.full((2, 3), -12.)
    entropy = torch.tensor([[.01, 1., 2.], [.01, 1., 2.]])
    valid = rl.stapo_mask(logp, entropy, torch.tensor([1., -1.]), mask, quantile=.5)
    assert (~valid).nonzero().tolist() == [[0, 0]]


def test_three_dgpo_papers_are_distinct():
    p = torch.zeros(1, 2, 3)
    q = p.clone()
    q[0, 0, 2] = 5
    weights = rl.distribution_guidance(p, q, torch.ones(1, 2, dtype=torch.bool))
    assert weights[0, 0] > 1 > weights[0, 1]
    torch.testing.assert_close(weights.sum(), torch.tensor(2.))
    ratios = torch.tensor([[.4, 2., 1.]])
    current = (ratios.log() - 2).requires_grad_()
    valid = torch.ones_like(ratios, dtype=torch.bool)
    objective = rl.grouped_policy_loss(current, torch.full_like(current, -2),
                                       torch.tensor([[-1., 1., 1.]]), valid, method="bilateral_dgpo")
    objective.loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[.2, -1.2, -1.]]) / 3)
    prediction = torch.ones(1, 2, 1, requires_grad=True)
    reference = torch.ones_like(prediction, requires_grad=True)
    loss = rl.diffusion_dgpo_loss(prediction, reference, torch.zeros_like(prediction), torch.tensor([[0., 1.]]))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[[-1.], [1.]]]))
    assert reference.grad is None


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_multi_channel_trainer_and_selection(device):
    actor = coai.GPT1ForCausalLM(coai.GPT1Config(17, dim=16, layers=1, heads=2, hidden_dim=32)).to(device)
    config = rl.GRPOConfig(group_size=3, sample_size=6, max_new_tokens=4, batch_size=3, epochs=1,
                           stapo_probability=.001, dgpo_temperature=.7, reward_weights=(1., 2.))
    trainer = rl.GRPOTrainer(actor, torch.optim.AdamW(actor.parameters()), config, reference=deepcopy(actor))

    def reward(x, y, mask):
        assert len(x) == 6
        index = torch.arange(6, device=device)
        return torch.stack((index % 3, index % 2), 1).float()

    metrics = trainer.step(torch.tensor([[1, 2], [5, 6]], device=device), reward)
    assert metrics["updates"] == 2


def test_ddpg_single_target_and_immediate_update():
    config = rl.ControlConfig(3, 2, algorithm="ddpg", hidden_dim=16, policy_delay=5)
    trainer = rl.ControlTrainer(config)
    batch = rl.TransitionBatch(torch.randn(5, 3), torch.randn(5, 2).tanh(), torch.randn(5),
                               torch.randn(5, 3), torch.full((5,), .93))
    action = trainer.target_actor(batch.next_states)
    expected = batch.rewards + batch.discounts * trainer.target_critic(batch.next_states, action)
    torch.testing.assert_close(trainer.bellman_target(batch), expected)
    metrics, errors = trainer.update(batch)
    assert "actor_loss" in metrics and errors.shape == (5,)


def test_denoising_policy_credit_and_dipole():
    score = torch.zeros(2, 3, requires_grad=True)
    loss = rl.dppo_loss(score, torch.zeros_like(score), torch.ones(2), discount=.5)
    loss.backward()
    torch.testing.assert_close(score.grad, -torch.tensor([[.25, .5, 1.]]).expand(2, 3) / 6)
    positive = torch.ones(2, 3, requires_grad=True)
    negative = torch.ones_like(positive, requires_grad=True)
    rl.dipole_loss(positive, negative, torch.zeros_like(positive), torch.tensor([9., -9.])).backward()
    assert positive.grad[0].norm() > negative.grad[0].norm()
    torch.testing.assert_close(positive.grad, negative.grad.flip(0))
    torch.testing.assert_close(rl.dipole_guidance(positive, negative), positive)
    velocity = torch.ones(1, 1, 2, requires_grad=True)
    rl.density_transport_loss(velocity, torch.zeros_like(velocity), torch.ones_like(velocity),
                              torch.tensor([[.5]])).backward()
    torch.testing.assert_close(velocity.grad, -2 * torch.ones_like(velocity))


def test_truncated_bootstrap_and_value_mask():
    target = rl.reasoning_targets(torch.zeros(2, 3), torch.tensor([[1., 2., 9.], [1., 2., 9.]]),
                                  torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool),
                                  torch.tensor([True, False]), adaptive_alpha=1., exclude_tail=1)
    torch.testing.assert_close(target.advantages, torch.tensor([[0., -2., 0.], [1., 0., 0.]]))
    assert target.policy_mask.tolist() == [[True, True, False], [True, False, False]]
    assert not target.value_mask[1].any()


def test_trust_region_reduces_to_known_categorical_step():
    linear = nn.Linear(2, 2, bias=False)
    nn.init.zeros_(linear.weight)
    x = torch.eye(2)
    update = rl.trpo_step(linear, x, torch.tensor([0, 1]), torch.ones(2), max_kl=.02)
    assert update.accepted and update.gain > 0 and 0 <= update.divergence <= .02
    before = linear.weight.detach().clone()
    result = rl.trpo_step(linear, x, torch.tensor([0, 1]), torch.zeros(2))
    assert not result.accepted and torch.equal(linear.weight, before)
    matrix = torch.tensor([[4., 1.], [1., 3.]])
    rhs = torch.tensor([3., 1.])
    torch.testing.assert_close(rl.conjugate_gradient(lambda d: matrix @ d, rhs), torch.linalg.solve(matrix, rhs))


def test_dvpo_stages_do_not_share_gradients_or_bootstrap_padding():
    q = torch.tensor([[1., 2., float("nan")], [0., 3., 4.]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, True, True]])
    reward = torch.tensor([[0., 5., 0.], [0., 0., 1.]])
    loss = rl.dvpo_value_loss(q, reward, mask, gamma=.5)
    torch.testing.assert_close(loss, torch.tensor(19. / 4))
    loss.backward()
    torch.testing.assert_close(q.grad, torch.tensor([[0., -1.5, 0.], [0., .5, 1.5]]))
    q.grad = None
    adv = rl.dvpo_advantages(q, mask)
    assert not adv.requires_grad and not adv[~mask].any()
    torch.testing.assert_close(adv[mask].std(unbiased=False), torch.tensor(1.))
    old = torch.zeros_like(q, requires_grad=True)
    new = old.detach().clone().requires_grad_()
    rl.dvpo_policy_loss(new, old, adv, mask).backward()
    torch.testing.assert_close(new.grad, -adv / 4)
    assert old.grad is None and q.grad is None
    with pytest.raises(ValueError):
        rl.dvpo_advantages(q, torch.tensor([[True, False, True], [False, True, True]]))
