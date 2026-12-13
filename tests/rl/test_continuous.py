"""Bellman boundaries, priority lifetimes and reproducible control updates."""

from copy import deepcopy

import pytest
import torch

from coai.rl import ControlConfig, ControlTrainer, PrioritizedReplay, TransitionBatch, multi_step_batch
from coai.rl.control import expectile_loss


def data(n=16):
    return TransitionBatch(torch.randn(n, 4), torch.randn(n, 2).tanh(), torch.randn(n),
                           torch.randn(n, 4), torch.full((n,), 0.97))


def test_horizon_and_truncation():
    s, a, _, following, _ = data(5).tensors()
    terminated = torch.tensor([False, True, False, False, False])
    truncated = torch.tensor([False, False, False, True, False])
    result = multi_step_batch(s, a, torch.arange(1., 6.), following, terminated, truncated, gamma=0.5, steps=4)
    torch.testing.assert_close(result.rewards, torch.tensor([2., 2., 5., 4., 5.]))
    torch.testing.assert_close(result.discounts, torch.tensor([0., 0., 0.25, 0.5, 0.5]))
    torch.testing.assert_close(result.next_states, following[[1, 1, 3, 3, 4]])
    torch.testing.assert_close(expectile_loss(torch.tensor([1., -1.]), 0.8), torch.tensor([0.8, 0.2]))


def test_priority_updates_and_overwrites():
    buffer = PrioritizedReplay(3)
    buffer.append(data(1))
    sample = buffer.sample(4)
    buffer.update(sample, torch.tensor([0.1, 0.2, 0.4, 0.3]))
    assert buffer.priorities[0].item() == pytest.approx(0.4 + 1e-6)
    buffer.append(data(7))
    assert not buffer.update(sample, torch.ones(4))
    restored = PrioritizedReplay.from_state_dict(buffer.state_dict())
    assert len(restored) == 3 and restored.total == 8
    torch.testing.assert_close(buffer.data.tensors(), restored.data.tensors())


@pytest.mark.parametrize("mode", ["td3_bc", "td3", "sac", "iql"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_control_continuation(device, mode):
    torch.manual_seed(340)
    cfg = ControlConfig(4, 2, algorithm=mode, hidden_dim=24)
    trainer = ControlTrainer(cfg, device=device)
    replay = PrioritizedReplay(32)
    batch = TransitionBatch(*(item.to(device) for item in data().tensors()))
    replay.append(batch)
    done = TransitionBatch(*batch.tensors()[:-1], torch.zeros_like(batch.rewards))
    torch.testing.assert_close(trainer.bellman_target(done), done.rewards)
    first = trainer.train_from_replay(replay, 8)
    assert ("actor_loss" in first) == (not mode.startswith("td3"))
    restored = ControlTrainer(cfg, device=device)
    restored.load_state_dict(deepcopy(trainer.state_dict()))
    for net in (trainer, restored):
        stats, _ = net.update(batch, generator=torch.Generator(device=device).manual_seed(20))
        assert "actor_loss" in stats
        assert net.act(batch.states).abs().max() <= 1
        assert all(p.grad is None for p in net.target_critic.parameters())
    torch.testing.assert_close(trainer.modules.state_dict(), restored.modules.state_dict())
    if mode == "sac":
        assert trainer.temperature != cfg.initial_temperature
    if mode == "iql":
        assert "value_loss" in stats
