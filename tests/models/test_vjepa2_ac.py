"""Offline V-JEPA 2-AC tests for https://arxiv.org/abs/2506.09985, equations 2-4."""

import math

import pytest
import torch
from torch.nn import functional as F

from coai.models.jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from coai.models.jepa.vjepa2_ac.modeling_vjepa2_ac import _layout, _rotate


def _batch(config, frames=5):
    return dict(latents=torch.randn(2, frames, config.patches, config.dim),
                actions=torch.randn(2, frames - 1, config.action_dim),
                states=torch.randn(2, frames, config.action_dim))


def test_checkpoint_layout_and_size():
    config = VJEPA2ACConfig()
    assert config.to_dict()["model_type"] == "coai_vjepa2_ac"
    clone = VJEPA2ACModel(VJEPA2ACConfig.from_dict(config.to_dict()))
    assert sum(p.numel() for p in clone.parameters()) == 105760
    weights = clone.state_dict()
    assert weights["extrinsics_encoder.weight"].shape == (64, 6)
    assert weights["predictor_blocks.1.attn.qkv.weight"].shape == (192, 64)
    assert weights["predictor_blocks.0.mlp.fc2.weight"].shape == (64, 256)
    restored = VJEPA2ACModel(config)
    restored.load_state_dict(weights, strict=True)
    batch = _batch(config)
    torch.testing.assert_close(clone(**batch), restored(**batch), atol=0, rtol=0)
    with torch.device("meta"):
        giant = VJEPA2ACModel(VJEPA2ACConfig.vit_giant())
    assert giant.config.patches == 256
    assert sum(p.numel() for p in giant.parameters()) == 305220992


def test_frame_visibility_and_released_rotary_order():
    # A 16-channel head uses four channels per axis and four untouched channels.
    config = VJEPA2ACConfig(grid_width=4)
    mask, cos, sin = _layout(config, 2, torch.empty(0))
    block = config.patches + 2
    expected = torch.tensor([[True, False], [True, True]])
    assert torch.equal(mask, torch.kron(expected, torch.ones(block, block, dtype=torch.bool)))
    x = torch.arange(1., 17.).expand(2 * block, -1)
    rotated = _rotate(x, cos, sin)
    # Second frame, last patch. Column 3 is scaled by grid_height / grid_width.
    for index, coords in [(block, (1, 0, 0)), (block + 1, (1, 0, 0)), (-1, (1, 1, 1.5))]:
        reference = x[index].clone()
        for axis, pos in enumerate(coords):
            for channel in range(4):
                i = axis * 4 + channel
                angle = pos / (100 if channel % 2 else 1)
                other = x[index, i - 1] if channel % 2 else -x[index, i + 1]
                reference[i] = x[index, i] * math.cos(angle) + other * math.sin(angle)
        torch.testing.assert_close(rotated[index], reference)


def test_no_future_leakage_and_all_current_tokens_visible():
    config = VJEPA2ACConfig(use_extrinsics=True)
    model = VJEPA2ACModel(config)
    latents = torch.randn(2, 3, 4, 32, requires_grad=True)
    actions = torch.randn(2, 3, 7, requires_grad=True)
    states = torch.randn(2, 3, 7, requires_grad=True)
    camera = torch.randn(2, 3, 6, requires_grad=True)
    args = (latents, actions, states, camera)
    prediction = model.predict(*args)
    flat = model.predict(latents.flatten(1, 2), actions, states, camera)
    torch.testing.assert_close(flat, prediction.flatten(1, 2))
    grads = torch.autograd.grad(prediction[:, 1, 0].sum(), args)
    for derivative in grads:
        assert not derivative[:, 2].any()
        assert (derivative[:, :2].abs().sum(-1) > 0).all()


@pytest.mark.parametrize("normalize,exponent,horizon", [(True, 1., 2), (False, 2., 4)])
def test_both_losses_against_explicit_prefixes(normalize, exponent, horizon):
    cfg = VJEPA2ACConfig(normalize_reps=normalize, loss_exp=exponent, auto_steps=horizon)
    model = VJEPA2ACModel(cfg)
    batch = _batch(cfg)
    z = batch["latents"].requires_grad_()
    a, s = batch["actions"], batch["states"]
    out = model(**batch, generator=torch.Generator())

    def norm(x):
        return F.layer_norm(x, (cfg.dim,)) if normalize else x

    features = norm(z.detach())
    teacher, history = [], features[:, :1]
    for n in range(1, z.size(1)):
        teacher.append(norm(model.predict(features[:, :n], a[:, :n], s[:, :n])[:, -1:]))
        if n <= horizon:
            future = norm(model.predict(history, a[:, :n], s[:, :n])[:, -1:])
            history = torch.cat((history, future), dim=1)
    teacher = torch.cat(teacher, dim=1)
    free = history[:, 1:]
    torch.testing.assert_close(out.next_state, teacher)
    torch.testing.assert_close(out.target_state, features[:, 1:])
    torch.testing.assert_close(out.rollout_predictions, free)
    torch.testing.assert_close(model.rollout(z[:, 0], a[:, :horizon], s[:, :horizon]), free)
    tf_loss = (teacher - features[:, 1:]).abs().pow(exponent).mean() / exponent
    ar_loss = (free - features[:, 1:horizon + 1]).abs().pow(exponent).mean() / exponent
    torch.testing.assert_close(out.teacher_forcing_loss, tf_loss)
    torch.testing.assert_close(out.rollout_loss, ar_loss)
    torch.testing.assert_close(model.loss(**batch), tf_loss + ar_loss)
    recurrent = torch.autograd.grad(out.rollout_predictions[:, -1].sum(), out.predictions, retain_graph=True)[0]
    assert recurrent[:, 0].abs().sum() > 0 and not recurrent[:, 1:].any()
    out.loss.backward()
    assert z.grad is None and not out.targets.requires_grad
    assert model.action_encoder.weight.grad.abs().sum() > 0
    assert model.state_encoder.weight.grad.abs().sum() > 0


def test_single_transition_and_input_validation():
    cfg = VJEPA2ACConfig()
    model = VJEPA2ACModel(cfg)
    batch = _batch(cfg, frames=2)
    out = model(**batch)
    torch.testing.assert_close(out.loss, 2 * out.teacher_forcing_loss)
    for name, value in [("latents", torch.randn(2, 2, 5, 32)), ("actions", torch.randn(2, 2, 7)),
                        ("states", torch.ones(2, 2, 7, dtype=torch.long))]:
        with pytest.raises(ValueError, match=name):
            model(**{**batch, name: value})
    with pytest.raises(ValueError, match="extrinsics"):
        VJEPA2ACModel(VJEPA2ACConfig(use_extrinsics=True))(**batch)
    for bad in (dict(auto_steps=0), dict(loss_exp=float("nan")), dict(predictor_dim=16),
                dict(predictor_heads=3), dict(grid_width=False)):
        with pytest.raises(ValueError):
            VJEPA2ACConfig(**bad)
