"""Episode replay, return estimators and exact CPU training continuation."""

import pytest
import torch

from coai import DiamondConfig, DiamondModel
from coai.models.diamond import SamplingConfig, actor_critic_loss, lambda_returns
from coai.rl import DiamondReplay, DiamondTrainer, DiamondTrainingConfig, Episode


CONFIG = DiamondConfig(
    num_actions=3, channels=1, history=2, widths=(8,), blocks_per_level=1,
    heads=2, kv_heads=1, condition_dim=16, hidden_dim=16,
)


def make_episode(steps, label):
    frames = torch.full((steps + 1, 1, 8, 8), label, dtype=torch.uint8)
    actions = torch.arange(steps) % 3
    rewards = actions.float() - 1
    ended = torch.zeros(steps, dtype=torch.bool)
    ended[-1] = True
    return Episode(frames, actions, rewards, ended, torch.zeros_like(ended))


def trainer():
    replay = DiamondReplay(CONFIG, capacity=12)
    replay.add(make_episode(5, 0))
    replay.add(make_episode(4, 255))
    options = DiamondTrainingConfig(
        batch_size=3, horizon=3, predictions=2, feedback=0.5,
        sampling=SamplingConfig(1), ema_decay=0.9,
    )
    return DiamondTrainer(DiamondModel(CONFIG), replay, options)


def test_episode_boundaries_and_eviction():
    replay = DiamondReplay(CONFIG, capacity=7)
    first = make_episode(4, 0)
    replay.add(first)
    first.frames.fill_(127)
    replay.add(make_episode(3, 255))
    assert replay.eligible_starts == 5
    data = replay.windows(torch.arange(5), 4)
    assert data.valid.sum(1).tolist() == [4, 3, 2, 3, 2]
    assert data.frames[:, 0, 0, 0, 0].tolist() == [-1., -1., -1., 1., 1.]
    assert data.terminated.sum(1).tolist() == [1] * 5
    assert not data.frames[2, 3:].any()
    with pytest.raises(ValueError):
        replay.add(make_episode(8, 0))
    assert len(replay) == 7
    replay.add(make_episode(2, 127))
    assert len(replay) == 5 and replay.episodes == 2
    with pytest.raises(IndexError):
        replay.windows(torch.tensor([3]), 2)


@pytest.mark.parametrize("decay", [0., 0.5, 1.])
def test_return_boundaries_and_masked_nan(decay):
    rewards = torch.tensor([[1., 2., 100., float("nan")]])
    successor = torch.tensor([[4., 6., float("nan"), float("nan")]])
    terminated = torch.tensor([[False, False, True, False]])
    truncated = torch.tensor([[False, True, False, False]])
    valid = torch.tensor([[True, True, True, False]])
    result = lambda_returns(
        rewards, successor, terminated, valid=valid, truncated=truncated, gamma=0.5, trace_decay=decay,
    )
    # The timeout at index one includes its own bootstrap but excludes 100.
    expected = torch.tensor([[1 + 0.5 * (4 + decay), 5., 100., 0.]])
    torch.testing.assert_close(result, expected)


def test_actor_and_critic_gradient_boundaries():
    logits = torch.tensor([[[0., 0.], [float("nan"), 1.]]], requires_grad=True)
    values = torch.tensor([[0., 4., float("nan")]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    loss = actor_critic_loss(
        logits, values, torch.tensor([[0, -1]]), torch.tensor([[1., float("nan")]]),
        torch.zeros_like(mask), mask, gamma=0.5, entropy_weight=0.,
    )
    loss.loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[[-1.5, 1.5], [0., 0.]]]))
    torch.testing.assert_close(values.grad, torch.tensor([[-3., 0., 0.]]))
    assert not loss.returns.requires_grad and not loss.advantages.requires_grad


def test_world_and_policy_update_disjoint_parameters():
    training = trainer()
    policy = [p.detach().clone() for p in training.model.policy.parameters()]
    training.train_world()
    assert all(torch.equal(old, new) for old, new in zip(policy, training.model.policy.parameters()))
    world = [p.detach().clone() for p in training.model.world_parameters()]
    training.train_policy()
    assert all(torch.equal(old, new) for old, new in zip(world, training.model.world_parameters()))
    assert any(not torch.equal(old, new) for old, new in zip(policy, training.model.policy.parameters()))
    assert all(p.grad is None for p in training.model.world_parameters())


def test_ema_restores_parameters_even_on_error():
    training = trainer()
    training.train_world()
    before = [p.detach().clone() for p in training.model.world_parameters()]
    with pytest.raises(RuntimeError, match="averaged"):
        with training.averaged_world():
            assert any(not torch.equal(a, b) for a, b in zip(before, training.model.world_parameters()))
            training.train_world()
    assert all(torch.equal(a, b) for a, b in zip(before, training.model.world_parameters()))


def test_resume_reproduces_optimization_and_preserves_existing_files(tmp_path):
    training = trainer()
    training.step()
    path = tmp_path / "agent.pt"
    training.save_checkpoint(path)
    with pytest.raises(FileExistsError):
        training.save_checkpoint(path)
    resumed = DiamondTrainer.from_checkpoint(path)
    assert resumed.config == training.config
    assert resumed.step() == training.step()
    assert resumed.world_steps == resumed.policy_steps == 2
    for name, value in training.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[name], rtol=0, atol=0)
    with training.averaged_world(), resumed.averaged_world():
        for name, value in training.model.state_dict().items():
            torch.testing.assert_close(value, resumed.model.state_dict()[name], rtol=0, atol=0)
