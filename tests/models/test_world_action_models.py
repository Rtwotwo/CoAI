"""Regression tests for JEPA collections, dynamics and goal-conditioned flows."""

import torch
import pytest

import coai
from coai.models import jepa
from coai.models.world_models.lewam import lewam_mask, spatial_expectation


def small_wam(**changes):
    settings = dict(stem_width=4, keypoints=4, dim=16, heads=2, layers=2,
                    history=2, frameskip=2, chunk_size=4, projections=8,
                    time_dim=8, condition_dim=24, integration_steps=2, dropout=0.)
    return coai.LeWAMConfig(**{**settings, **changes})


def small_wm():
    return coai.LeWMConfig(image_size=16, patch_size=4, dim=12, encoder_heads=3,
                           encoder_layers=1, predictor_dim=16, predictor_heads=2,
                           predictor_layers=2, projection_dim=24, dropout=0., projections=8)


def activate_modulation(model):
    # Nonzero gates make obstructions observable even before the first update.
    for block in model.blocks:
        layer = block.adaln if hasattr(block, "adaln") else block.modulation
        torch.nn.init.normal_(layer[-1].weight, std=0.25)
        torch.nn.init.constant_(layer[-1].bias, 0.5)


def test_jepa_collection_distinguishes_rssm():
    members = coai.list_architectures(family="jepa")
    actual = coai.list_architectures(mechanism="jepa")
    assert set(members) - set(actual) == {next(x for x in members if x.model_type == "coai_dreamer")}
    assert {"coai_mjepa", "coai_vljepa", "coai_hjepa", "coai_lewm", "coai_lewam"} <= {
        x.model_type for x in actual
    }
    for entry in members:
        assert getattr(jepa, entry.config) is getattr(coai, entry.config)
    assert len(coai.list_architectures(family="gpt", task="causal_lm")) >= 4
    assert {"deepseek_v3", "kimi_k2", "qwen2", "qwen3", "glm4"} <= {
        x.model_type for x in coai.list_architectures(family="chinese_llm")
    }
    with pytest.raises(ValueError, match="family"):
        coai.list_architectures(family="unknown")


@pytest.mark.parametrize("wm", [True, False])
def test_world_pretraining_and_checkpoint(wm, tmp_path):
    config = small_wm() if wm else small_wam()
    model = coai.AutoModelForPreTraining.from_config(config)
    assert type(model) is type(coai.AutoModel.from_config(config))
    if wm:
        args = (torch.randn(3, 4, 3, 16, 16), torch.randn(3, 3, 2))
    else:
        args = (torch.randn(3, 2, 3, 64, 64), torch.randn(3, 3, 64, 64), torch.randn(3, 4, 2))
    out = model(*args)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    model.eval().save_pretrained(tmp_path)
    restored = coai.AutoModelForWorldModeling.from_pretrained(tmp_path).eval()
    def replay(net):
        return net(*args, generator=torch.Generator().manual_seed(123))
    torch.testing.assert_close(replay(model), replay(restored), rtol=0, atol=0)


def test_lewm_temporal_causality_and_differentiable_rollout():
    model = coai.LeWMModel(small_wm()).eval()
    activate_modulation(model)
    images = torch.randn(2, 4, 3, 16, 16, requires_grad=True)
    actions = torch.randn(2, 3, 2, requires_grad=True)
    first = model(images, actions).predictions[:, 0]
    pixels, controls = torch.autograd.grad(first.sum(), (images, actions))
    assert pixels[:, 0].abs().sum() > 0 and controls[:, 0].abs().sum() > 0
    assert not pixels[:, 1:].any() and not controls[:, 1:].any()
    long = torch.randn(2, 6, 2, requires_grad=True)
    path = model.rollout(torch.randn(2, 12), long)
    assert path.shape == (2, 6, 12)
    assert torch.autograd.grad(path[:, -1].sum(), long)[0].abs().sum() > 0


def test_paper_visibility_equation_and_history_padding():
    c = small_wam()
    valid = torch.tensor([[True, True], [False, True]])
    mask = lewam_mask(c, valid, True)[:, 0]
    assert mask.shape == (2, 10, 10)
    assert not mask[1, :, 0].any()
    rows = [[0, 1], [0, 1], [0, 1, 2, 3, 4], [0, 1, 3], [0, 1, 3, 4]]
    rows.extend([[0, 1, *range(5, i + 1), 9] for i in range(5, 9)])
    rows.append([9])
    for row, expected in zip(mask[0], rows, strict=True):
        assert row.nonzero().flatten().tolist() == expected
    with pytest.raises(ValueError):
        lewam_mask(c, torch.zeros_like(valid), False)


def test_lewam_branches_block_direct_and_indirect_leakage():
    model = coai.LeWAMModel(small_wam(layers=3)).eval()
    activate_modulation(model)
    history = torch.randn(2, 2, 16)
    clean = torch.randn(2, 2, 2, requires_grad=True)
    noisy = torch.randn(2, 4, 2, requires_grad=True)
    goal = torch.randn(2, 16, requires_grad=True)
    state, velocity = model.predict(history, clean, noisy, torch.rand(2), goal=goal, remaining=torch.rand(2))
    dc, dn, dg = torch.autograd.grad(velocity[:, 0].sum(), (clean, noisy, goal), retain_graph=True)
    assert not dc.any() and not dn[:, 1:].any()
    assert dn[:, 0].abs().sum() > 0 and dg.abs().sum() > 0
    dc, dn, dg = torch.autograd.grad(state.sum(), (clean, noisy, goal))
    assert dc.abs().sum() > 0 and not dn.any() and not dg.any()


def test_flow_and_best_iterate_selection():
    model = coai.LeWAMModel(small_wam()).eval()
    activate_modulation(model)
    hist, target = torch.randn(2, 2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    actions, noise = torch.randn(2, 4, 2), torch.randn(2, 4, 2)
    out = model(hist, target, actions, noise=noise, time=torch.tensor([0., 1.]))
    torch.testing.assert_close(out.flow_loss, (out.velocity - actions + noise).square().mean())
    torch.testing.assert_close(out.loss, out.flow_loss + out.dynamics_loss + 0.04 * out.regularizer)
    start, goal = model.encode(hist), model.encoder(target)
    plan = model.plan(start, goal, horizon=4, candidates=3, updates=2)
    assert plan.actions.shape == (2, 4, 2) and plan.actions.abs().max() <= 1.
    assert plan.trace.shape == (2, 3) and (plan.trace.diff(dim=1) <= 0).all()
    error = (model.rollout(start, plan.actions)[:, -1] - goal).square().mean(-1)
    torch.testing.assert_close(error, plan.cost)
    assert all(p.grad is None for p in model.parameters())


def test_spatial_coordinates_and_invalid_geometry():
    maps = torch.full((1, 1, 3, 4), -100.)
    maps[0, 0, 0, 3] = 100.
    torch.testing.assert_close(spatial_expectation(maps), torch.tensor([[1., -1.]]))
    with pytest.raises(ValueError):
        small_wam(chunk_size=1)
    with pytest.raises(ValueError):
        coai.LeWMConfig(image_size=19, patch_size=8)
