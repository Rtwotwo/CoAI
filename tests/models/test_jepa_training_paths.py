"""Visibility, statistics and training integration across JEPA families."""

import math

import pytest
import torch

import coai
from coai.components.jepa import AttentiveClassifier, AttentivePooler, FrozenEncoderProbe
from coai.harness import JEPAHarness, JEPASettings
from coai.models.self_supervised.ijepa import MultiBlockImageMask, sample_multiblock_image_mask
from coai.models.self_supervised.lejepa import sigreg, sigreg_batches
from coai.models.self_supervised.pjepa import ActionPooler
from coai.models.self_supervised.vjepa import sample_multiblock_video_mask

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
BASE = dict(dim=16, heads=2, hidden_dim=32)
VISION = dict(**BASE, patch_size=4, layers=2)
PREDICTIVE = dict(**VISION, predictor_dim=12, predictor_heads=2, predictor_layers=1)


@pytest.mark.parametrize("device", DEVICES)
def test_independent_rectangles_allow_shared_targets_but_no_visible_overlap(device):
    images = torch.randn(2, 3, 16, 20, device=device, requires_grad=True)
    model = coai.IJepaForPreTraining(coai.IJepaConfig(**PREDICTIVE)).to(device)
    mask = sample_multiblock_image_mask(2, (4, 5), blocks=3, device=device)
    mask.validate(2, 20, images.device)
    shared = MultiBlockImageMask(mask.context, mask.targets[:, :1].expand(-1, 2, -1))
    output = model(images, shared)
    torch.testing.assert_close(output.predictions[:, 0], output.predictions[:, 1])
    output.loss.backward()
    gradients = images.grad.unfold(2, 4, 4).unfold(3, 4, 4).abs().sum((1, 4, 5)).flatten(1)
    assert not gradients.gather(1, shared.targets.flatten(1)).any()
    assert gradients.gather(1, shared.context).sum() > 0
    with pytest.raises(ValueError):
        MultiBlockImageMask(shared.targets[:, 0], shared.targets).validate(2, 20, images.device)
    with pytest.raises(ValueError):
        sample_multiblock_image_mask(1, (2, 3), min_context=5, attempts=2, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_video_context_cutoff_dense_partition_and_shared_teacher(device):
    options = dict(blocks=3, spatial_scale=(.2, .25), temporal_scale=(.5, .8))
    masks = sample_multiblock_video_mask(4, (4, 4, 5), **options, max_context_fraction=.5,
                                         max_keep=8, device=device)
    assert masks.context.max() < 40 and masks.context.size(1) <= 8
    dense = sample_multiblock_video_mask(4, (4, 4, 5), **options, dense=True, device=device)
    torch.testing.assert_close(torch.cat(dense, 1).sort(1).values, torch.arange(80, device=device).expand(4, -1))
    clip = torch.randn(2, 4, 3, 16, 16, device=device)
    model = coai.VJEPAForPreTraining(coai.VJEPAConfig(**PREDICTIVE)).to(device)
    calls = []
    model.teacher.register_forward_hook(lambda *args: calls.append(1))
    strategies = [options, {"blocks": 1, "spatial_scale": (.4, .5)}]
    rng = torch.Generator(device=device).manual_seed(76)
    combined = model.multiscale_loss(clip, strategies, generator=rng)
    assert calls == [1]
    rng.manual_seed(76)
    direct = torch.stack([model.multiblock(clip, generator=rng, **opts).loss for opts in strategies])
    torch.testing.assert_close(combined, direct.mean())
    combined.backward()
    assert all(p.grad is None for p in model.teacher.parameters())


@pytest.mark.parametrize("device", DEVICES)
def test_probe_excludes_padding_and_supports_checkpointed_backprop(device):
    pool = AttentivePooler(16, 2, depth=2, queries=3, checkpointing=True).to(device)
    valid = torch.tensor([[1, 1, 1, 0], [1, 0, 1, 1]], device=device, dtype=torch.bool)
    features = torch.randn(2, 4, 16, device=device, requires_grad=True)
    out = pool(features, valid)
    torch.testing.assert_close(out, pool(features.masked_fill(~valid[..., None], torch.nan), valid))
    out.square().sum().backward()
    assert not features.grad[~valid].any() and features.grad[valid].abs().sum() > 0
    with pytest.raises(ValueError):
        pool(features, ~torch.ones_like(valid))
    backbone = coai.IJepaModel(coai.IJepaConfig(**PREDICTIVE))
    probe = FrozenEncoderProbe(backbone, AttentiveClassifier(16, 2, 3)).to(device).train()
    scores = probe(torch.randn(2, 3, 16, 16, device=device))
    scores.square().sum().backward()
    assert not probe.encoder.training and not any(p.grad is not None for p in probe.encoder.parameters())
    assert probe.classifier.pooler.query_tokens.grad.norm() > 0
    windows = torch.randn(2, 3, 7, 16, device=device, requires_grad=True)
    action = ActionPooler(16, 2, 4, 5).to(device)
    action.loss(windows[:, 0], torch.tensor([3, 4], device=device)).backward()
    assert windows.grad is None and action.pooler.query_tokens.grad.norm() > 0
    sequence = action.extract(windows, chunk_size=2)
    torch.testing.assert_close(sequence, torch.cat([action(windows[:, i]) for i in range(3)], 1))
    assert sequence.shape == (2, 12, 16)


def test_uneven_sigreg_is_one_population_with_identical_gradients():
    x = torch.randn(3, 7, 12, dtype=torch.double, requires_grad=True)
    direction = torch.randn(12, 10, dtype=torch.double)
    expected = sigreg(x, directions=direction)
    actual = sigreg_batches(x.split((2, 1, 4), 1), directions=direction, chunk_size=3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])


def test_hierarchical_closed_loop_has_distinct_local_horizons():
    config = coai.HJEPAConfig(**BASE, strides=(2,), windows=(1,), encoder_layers=1, predictor_layers=1,
                              observation_dim=6, action_dim=3)
    model = coai.HJEPAModel(config)
    obs, actions = torch.randn(2, 7, 6), torch.randn(2, 6, 3)
    result = model.rollout_errors(obs, actions, horizon=5)
    assert [x.shape for x in result] == [(2, 5), (2, 3)]
    for value, one_step in zip(result, model(obs, actions).levels):
        direct = (one_step.predicted[:, 0] - one_step.trajectory.states[:, 1]).square().mean(-1)
        torch.testing.assert_close(value[:, 0], direct)
    sum(v.mean() for v in result).backward()
    assert all(next(net.parameters()).grad is not None for net in model.predictors)


def test_selective_decoder_and_chunked_retrieval():
    cfg = coai.VLJEPAConfig(**VISION, vocab_size=17, embedding_dim=12)
    model = coai.VLJEPAForPreTraining(cfg).eval()
    x = torch.randn(2, 3, 16, 16)
    query = torch.randint(0, 17, (2, 3))
    frames = x[:, None].expand(2, 5, 3, 16, 16)
    positions, output = model.selective_decode(frames, query, lambda z: z, threshold=.1, chunk_size=3)
    assert positions.tolist() == [[0, 0], [1, 0]]
    torch.testing.assert_close(output, model.model(x, query))
    bank = torch.randn(11, 12)
    expected = model.retrieve(x, query, bank, top_k=4)
    scores, ids = model.retrieve_chunked(x, query, bank, top_k=4, chunk_size=3)
    torch.testing.assert_close(scores, expected.values)
    assert torch.equal(ids, expected.indices)
    _, ties = model.retrieve_chunked(x, query, torch.zeros_like(bank), top_k=3, chunk_size=2)
    assert ties.tolist() == [[0, 1, 2]] * 2


def scenario(family, device):
    images = torch.randn(3, 3, 16, 16, device=device)
    clip = torch.randn(3, 4, 3, 16, 16, device=device)
    if family == "ijepa":
        return coai.IJepaConfig(**PREDICTIVE), images, {"blocks": 2}
    if family == "vjepa":
        return coai.VJEPAConfig(**PREDICTIVE), clip, {"blocks": 2}
    if family == "vjepa21":
        return coai.VJEPA21Config(**PREDICTIVE), clip, {"blocks": 2}
    if family == "pjepa":
        return (coai.PJEPAConfig(**BASE, layers=1, predictor_layers=1, input_dim=8),
                dict(features=torch.randn(3, 6, 8, device=device),
                     segments=torch.tensor([[0, 0, 0, 1, 1, 1]] * 3, device=device)), None)
    if family == "mjepa":
        return (coai.MJEPAConfig(**BASE, layers=1, targets=(1,), predictor_layers=1),
                dict(audio=torch.randn(3, 1, 8, 8, device=device), video=clip),
                dict(audio_block=(1, 2), video_block=(2, 1, 1)))
    if family == "lejepa":
        return (coai.LeJEPAConfig(**VISION, projections=6),
                [dict(views=[part, part.flip(2), part[..., :8, :8]]) for part in images.split(2)], None)
    if family == "vljepa":
        ids = torch.randint(0, 13, (3, 4), device=device)
        return (coai.VLJEPAConfig(**VISION, vocab_size=13),
                [dict(pixels=x, query=t, answers=t[:, :2]) for x, t in zip(images.split(2), ids.split(2))], None)
    return (coai.HJEPAConfig(**BASE, encoder_layers=1, predictor_layers=1, strides=(2,), windows=(1,),
                             action_dim=2, observation_dim=5, projections=8),
            dict(observations=torch.randn(3, 5, 5, device=device), actions=torch.randn(3, 4, 2, device=device)), None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["ijepa", "vjepa", "vjepa21", "pjepa", "mjepa", "lejepa", "vljepa", "hjepa"])
def test_harness_family_checkpoint_replay(family, device):
    torch.manual_seed(4)
    config, data, options = scenario(family, device)

    def make():
        factory = coai.AutoModelForWorldModeling if family == "hjepa" else coai.AutoModelForPreTraining
        model = factory.from_config(config).to(device)
        return JEPAHarness(model, torch.optim.AdamW(model.parameters(), lr=1e-4), JEPASettings(3))

    first = make()
    report = first.step(data, mask_options=options)
    assert report["feature_count"] > 0 and math.isfinite(report["loss"]) and report["gradient_norm"] > 0
    assert (report["momentum"] is None) == (family in {"hjepa", "lejepa", "vljepa"})
    if family == "mjepa":
        assert report["cosine"] is None
    if family == "vljepa":
        assert report["target_count"] == 3
    resumed = make()
    resumed.load_state_dict(first.state_dict())
    a = first.step(data, mask_options=options)
    b = resumed.step(data, mask_options=options)
    assert a["loss"] == pytest.approx(b["loss"], rel=1e-5)
    torch.testing.assert_close(first.model.state_dict(), resumed.model.state_dict(), atol=2e-5, rtol=1e-4)
