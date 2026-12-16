"""Temporal alignment, teacher isolation and top-down planning tests."""

import pytest
import torch
from torch.nn import functional as F

import coai
from coai.harness import JEPAHarness, JEPASettings
from coai.models.world_models.hjepa import temporal_groups
from coai.models.world_models.hjepa.planning import subgoal_cost
from coai.models.self_supervised.lejepa import sigreg
from coai.models.self_supervised.vjepa import VideoMask
from coai.models.self_supervised.vjepa21 import context_weights
from coai.models.multimodal_learning.vljepa import select_changes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SMALL = dict(dim=16, hidden_dim=32, heads=2, patch_size=4)


@pytest.mark.parametrize("device", DEVICES)
def test_sigreg_matches_complex_reference_and_derivative(device):
    x = torch.randn(3, 11, 7, dtype=torch.float64, device=device, requires_grad=True)
    directions = torch.randn(7, 13, dtype=x.dtype, device=device)
    actual = sigreg(x, directions=directions, chunk_size=4)
    t = torch.linspace(-5, 5, 17, device=device, dtype=x.dtype)
    test = (x @ F.normalize(directions, dim=0)).unsqueeze(-1) * t
    phi = (1j * test).exp().mean(1)
    normal = (-t.square() / 2).exp()
    expected = torch.trapezoid((phi - normal).abs().square() * normal, t, dim=2).mean(-1) * 11
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


def test_views_are_distinct_and_the_centroid_receives_gradients():
    model = coai.LeJEPAForPreTraining(coai.LeJEPAConfig(**SMALL, layers=1, projection_dim=9))
    views = [torch.randn(4, 3, n, n, requires_grad=True) for n in (16, 16, 8)]
    result = model(views)
    torch.testing.assert_close(result.centroid, result.embeddings[:, :2].mean(1, keepdim=True))
    result.loss.backward()
    assert all(view.grad.abs().sum() > 0 for view in views)
    with pytest.raises(ValueError):
        model(views[:1])


def test_exact_macro_action_boundaries():
    states = torch.arange(9).view(1, 9, 1)
    actions = torch.arange(8).view(1, 8, 1)
    upper = temporal_groups(states, actions, stride=3, window=2)
    assert upper.states.flatten().tolist() == [0, 1, 3, 4, 6, 7]
    assert upper.actions.flatten().tolist() == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        temporal_groups(states, actions[:, :-1], 2, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strides,windows", [((), ()), ((2,), (1,)), ((3, 2), (2, 1)), ((2, 2, 2), (1, 1, 1))])
def test_hierarchy_alignment_and_top_down_search(strides, windows, device):
    torch.manual_seed(25)
    cfg = coai.HJEPAConfig(
        **SMALL, observation_dim=5, action_dim=3, macro_dim=4, strides=strides, windows=windows,
        inverse_weight=0.2, predictor_layers=1, projections=8, history=3,
    )
    model = coai.AutoModelForWorldModeling.from_config(cfg).to(device)
    x = torch.randn(2, cfg.required_frames(3), 5, device=device)
    actions = torch.randn(2, x.size(1) - 1, 3, device=device)
    result = model(x, actions)
    assert len(result.levels) == cfg.levels
    assert result.levels[-1].predicted.shape == (2, 2, 16)
    result.levels[-1].loss.backward()
    assert next(model.encoder.parameters()).grad.abs().sum() > 0
    assert all(next(m.parameters()).grad.abs().sum() > 0 for m in model.action_encoders)
    args = dict(horizon=3, candidates=7, subgoals=2, elites=2, iterations=2, intermediate_weight=0.4)

    def run(chunk):
        return model.plan(x[:, 0], x[:, -1], **args, chunk_size=chunk,
                          generator=torch.Generator(device=device).manual_seed(15))

    small, large = run(3), run(7)
    assert small.actions.abs().amax() <= 1
    torch.testing.assert_close(small.actions, large.actions)
    assert not small.actions.requires_grad
    for i, stride in enumerate(strides):
        target = small.levels[i + 1].predictions[:, :2]
        expected = subgoal_cost(small.levels[i].predictions, target, model.state_encoders[i], stride, 0.4)
        torch.testing.assert_close(small.levels[i].cost, expected, atol=2e-5, rtol=1e-5)
        assert small.levels[i].actions.size(1) == 2 * stride + windows[i] - 1
    with pytest.raises(ValueError):
        model(x[:, :cfg.required_frames() - 1], actions[:, :cfg.required_frames() - 2])


def test_predictor_causality_and_finite_history():
    cfg = coai.HJEPAConfig(**SMALL, history=3, predictor_layers=2)
    predictor = coai.HJEPAModel(cfg).predictors[0]
    states = torch.randn(2, 9, 16, requires_grad=True)
    actions = torch.randn(2, 9, 2, requires_grad=True)
    prediction = predictor(states, actions)
    prediction[:, 5].sum().backward()
    for grad in (states.grad, actions.grad):
        assert grad[:, :3].count_nonzero() == 0
        assert grad[:, 6:].count_nonzero() == 0
        assert grad[:, 3:6].count_nonzero() > 0
    for t in range(9):
        prefix = predictor(states[:, max(0, t - 2):t + 1], actions[:, max(0, t - 2):t + 1])
        torch.testing.assert_close(prefix[:, -1], prediction[:, t], atol=2e-6, rtol=1e-5)


def test_pixel_model_and_planning_roundtrip(tmp_path):
    cfg = coai.HJEPAConfig(**SMALL, encoder_layers=1, predictor_layers=1, strides=(2,), windows=(1,))
    m = coai.HJEPAModel(cfg)
    x = torch.randn(2, 5, 3, 8, 12, requires_grad=True)
    actions = torch.randn(2, 4, 2)
    m.loss(x, actions).backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0
    m.save_pretrained(tmp_path)
    loaded = coai.AutoModelForWorldModeling.from_pretrained(tmp_path)
    assert loaded.config == cfg
    torch.testing.assert_close(m.encode(x, actions)[1].states, loaded.encode(x, actions)[1].states)
    plan = loaded.plan(x[:, 0], x[:, -1], candidates=3, iterations=1, elites=1)
    assert plan.actions.shape == (2, 2, 2)


def test_distance_weights_and_partition_check():
    example = VideoMask(torch.tensor([[0, 1, 2]]), torch.tensor([[3]]))
    expected = torch.tensor([[3 ** -0.5, 2 ** -0.5, 1.]])
    torch.testing.assert_close(context_weights((1, 1, 4), example, tile=1), expected)
    with pytest.raises(ValueError):
        coai.VJEPA21Config(**SMALL, layers=3, target_layers=(2, 1, 3))


@pytest.mark.parametrize("device", DEVICES)
def test_dense_image_video_training_and_resume(device, tmp_path):
    cfg = coai.VJEPA21Config(
        **SMALL, layers=3, predictor_dim=12, predictor_heads=2, target_layers=(1, 3), context_warmup=5,
    )
    model = coai.AutoModelForPreTraining.from_config(cfg).to(device)
    images = torch.randn(2, 3, 8, 8, device=device, requires_grad=True)
    mask = VideoMask(torch.tensor([[0, 2, 3]] * 2, device=device), torch.tensor([[1]] * 2, device=device))
    out = model(images, mask)
    assert out.predicted.shape == out.target.shape == (2, 4, 2, 16)
    out.loss.backward()
    assert images.grad[:, :, :4, 4:].count_nonzero() == 0
    assert not out.target.requires_grad
    assert all(p.grad is None for p in model.teacher.parameters())
    trainer = JEPAHarness(model, torch.optim.AdamW(model.parameters()), JEPASettings(total_updates=4))
    trainer.step([images.detach(), torch.randn(2, 4, 3, 8, 8, device=device)])
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForPreTraining.from_pretrained(tmp_path, device=device)
    assert int(restored.updates) == 1 and restored.config == cfg
    torch.testing.assert_close(restored(images, mask).loss, model(images, mask).loss)


@pytest.mark.parametrize("device", DEVICES)
def test_vl_jepa_padding_retrieval_and_gradients(device):
    model = coai.VLJEPAForPreTraining(coai.VLJEPAConfig(
        **SMALL, vocab_size=32, embedding_dim=8, layers=1,
    )).to(device)
    x = torch.randn(3, 3, 8, 8, device=device)
    text = torch.randint(32, (3, 5), device=device)
    valid = torch.tensor([[False, True, True, True, True]] * 3, device=device)
    output = model(x, text, text, query_valid=valid, answer_valid=valid)
    output.loss.backward()
    assert model.model.query.tokens.weight.grad.norm() > 0
    assert model.text.tokens.weight.grad.norm() > 0
    bank = model.encode_text(text[:, 1:])
    torch.testing.assert_close(output.targets, bank)
    scores, indices = model.retrieve(x, text[:, 1:], bank, top_k=2)
    expected = (output.similarities * model.config.temperature).topk(2, -1)
    torch.testing.assert_close(scores, expected.values)
    assert torch.equal(indices, expected.indices)
    with pytest.raises(ValueError):
        model.encode_text(text, torch.zeros_like(valid))


def test_selective_readout_only_uses_the_past():
    stream = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.]]])
    assert select_changes(stream, 0.5).tolist() == [[True, False, True, False]]
    assert select_changes(stream, 0.5, window=2).tolist() == [[True, False, False, True]]
