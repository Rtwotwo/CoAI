"""Independently check masked video prediction and latent-world supervision."""

import pytest
import torch

from coai import AutoModelForPreTraining, AutoModelForWorldModeling, DreamerConfig, VJEPAConfig
from coai.models.world_models.dreamer import balanced_kl, decode_two_hot, imagined_returns, symlog, symexp, two_hot
from coai.models.self_supervised.vjepa import VideoMask, sample_tube_mask
from coai.rl import DreamerTrainer, DreamerTrainingConfig


def video_model():
    return AutoModelForPreTraining.from_config(VJEPAConfig(
        dim=24, heads=3, layers=1, hidden_dim=48, predictor_dim=12, predictor_heads=2,
        predictor_layers=1, patch_size=4,
    ))


def test_tube_visibility_and_teacher(tmp_path):
    model = video_model().train()
    assert not model.teacher.training
    clip = torch.randn(2, 4, 3, 12, 16, requires_grad=True)
    result = model(clip, block=(2, 1, 2))
    assert result.predicted.shape == result.target.shape == (2, 4, 24)
    assert not result.target.requires_grad
    result.loss.backward()
    # Recover the exact non-overlapping [time,row,column] patch sequence.
    grad = clip.grad.reshape(2, 2, 2, 3, 3, 4, 4, 4).permute(0, 1, 4, 6, 2, 3, 5, 7).reshape(2, 24, -1)
    assert not grad[torch.arange(2)[:, None], result.mask.target].any()
    assert grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())
    torch.optim.SGD(model.online.parameters(), lr=0.1).step()
    model.update_teacher(momentum=0.)
    torch.testing.assert_close(model.teacher.state_dict(), model.online.state_dict())
    model.save_pretrained(tmp_path)
    restored = AutoModelForPreTraining.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.predict(clip, result.mask), model.eval().predict(clip, result.mask))


def test_tube_mask_geometry():
    mask = sample_tube_mask(3, (2, 3, 4), (2, 2, 2))
    torch.testing.assert_close(mask.target[:, :4] + 12, mask.target[:, 4:])
    assert mask.context.shape == (3, 16)
    with pytest.raises(ValueError):
        sample_tube_mask(2, (2, 3, 4), (2, 3, 4))
    with pytest.raises(ValueError):
        VideoMask(mask.context, mask.context[:, :1]).validate(3, 24, torch.device("cpu"))


def dreamer(shape=(8,)):
    config = DreamerConfig(
        3, observation_shape=shape, hidden_dim=16, deterministic_dim=16,
        categories=3, classes=4, bins=31, image_width=4,
    )
    return AutoModelForWorldModeling.from_config(config)


def replay(shape=(8,)):
    return (torch.rand(2, 5, *shape), torch.randint(3, (2, 4)),
            torch.randn(2, 4), torch.zeros(2, 4, dtype=torch.bool))


@pytest.mark.parametrize("shape", [(8,), (1, 8, 12)])
def test_online_filter_matches_replay(shape, tmp_path):
    model = dreamer(shape)
    obs, actions, _, _ = replay(shape)
    sequence = model(obs, actions)
    state = model.observe_step(obs[:, 0])
    features = [state.features]
    for t in range(actions.size(1)):
        state = model.observe_step(obs[:, t + 1], state, actions[:, t])
        features.append(state.features)
    torch.testing.assert_close(torch.stack(features, 1), sequence.states.features)
    reset = model.observe_step(obs[:, 0], state, actions[:, -1], reset=torch.tensor([True, False]))
    torch.testing.assert_close(reset.features[0], features[0][0])
    assert model.reconstruct(sequence.states).shape == obs.shape
    model.save_pretrained(tmp_path)
    restored = AutoModelForWorldModeling.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(obs, actions).states.features, sequence.states.features)


def test_replay_boundary_and_training_graphs():
    model = dreamer()
    obs, actions, rewards, ended = replay()
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    ended[0, 1] = True
    with pytest.raises(ValueError):
        model.world_loss(obs, actions, rewards, ended)
    # Fix continuation logits to +2 so the target change has a known cost.
    with torch.no_grad():
        model.continue_head[-1].weight.zero_()
        model.continue_head[-1].bias.fill_(2)
    terminal = model.world_loss(obs, actions, rewards, ended, valid=valid)
    timeout = model.world_loss(obs, actions, rewards, torch.zeros_like(ended), truncated=ended, valid=valid)
    torch.testing.assert_close(terminal.continuation - timeout.continuation, torch.tensor(2. / 6))
    assert terminal.starts.features.shape[0] == 6
    assert not terminal.starts.features.requires_grad
    terminal.loss.backward()
    assert any(p.grad is not None for p in model.world_parameters())
    assert all(p.grad is None for p in model.behavior_parameters())
    model.zero_grad(set_to_none=True)
    behavior = model.behavior_loss(terminal.starts, 4)
    (behavior.actor + behavior.critic).backward()
    assert all(p.grad is None for p in model.world_parameters())
    assert any(p.grad is not None for p in model.behavior_parameters())


def test_dreamer_checkpoint_resumes_next_update(tmp_path):
    trainer = DreamerTrainer(dreamer(), DreamerTrainingConfig(horizon=3, max_starts=5))
    batch = replay()
    trainer.step(*batch)
    path = tmp_path / "trainer.pt"
    trainer.save_checkpoint(path)
    restored = DreamerTrainer.from_checkpoint(path)
    assert trainer.step(*batch) == restored.step(*batch)
    torch.testing.assert_close(trainer.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0)


def test_kl_stop_gradients():
    p = torch.randn(3, 4, 5, requires_grad=True)
    q = torch.randn_like(p, requires_grad=True)
    dyn, rep = balanced_kl(p.log_softmax(-1), q.log_softmax(-1), 0)
    torch.testing.assert_close(dyn, rep)
    dyn.sum().backward()
    assert p.grad is not None and q.grad is None
    p.grad = None
    rep.sum().backward()
    assert p.grad is None and q.grad is not None


def test_two_hot_and_bootstrap():
    x = torch.tensor([-40., -1., 0., 3., 100.])
    torch.testing.assert_close(symexp(symlog(x)), x)
    dist = two_hot(x, 31, 5.)
    torch.testing.assert_close(dist.sum(-1), torch.ones_like(x))
    torch.testing.assert_close(decode_two_hot(dist.log(), 5.), x)
    rewards = torch.tensor([[1., 2., 3.]])
    cont = torch.tensor([[1., 0., 0.5]])
    returns = imagined_returns(rewards, cont, torch.full_like(rewards, 4.), 0.5, 1.)
    torch.testing.assert_close(returns, torch.tensor([[2., 2., 4.]]))
