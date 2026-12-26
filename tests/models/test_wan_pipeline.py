"""Wan2.1 training, solver, codec and packaging invariants."""

import json

import pytest
import torch

from coai import AutoConfig, AutoModel, AutoModelForVideoGeneration, WanConfig
from coai.models.video_generation.wan import WanForVideoGeneration, flow_sigmas


@pytest.fixture
def pipeline():
    torch.manual_seed(799)
    return AutoModelForVideoGeneration.from_config(AutoConfig.for_model("wan"))


@pytest.mark.parametrize("frames,height,width", [(1, 16, 16), (5, 16, 32), (9, 32, 16)])
def test_video_end_to_end(pipeline, frames, height, width):
    context = torch.randn(2, 5, 32)
    clip = torch.rand(2, 3, frames, height, width) * 2 - 1
    pipeline.vae.encoder.eval()
    before = [m.training for m in pipeline.modules()]
    output = pipeline.training_loss(clip, context)
    output.loss.backward()
    assert torch.isfinite(output.loss) and output.loss > 0
    assert pipeline.transformer.patch_embedding.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in pipeline.vae.parameters())
    result = pipeline.generate(context, frames=frames, height=height, width=width, steps=2)
    assert result.frames.shape == clip.shape
    assert result.frames.abs().max() <= 1
    assert result.latents.shape == output.prediction.shape
    assert result.evaluations == 2
    assert [m.training for m in pipeline.modules()] == before


def test_explicit_training_path_and_input_gradients(pipeline):
    context = torch.randn(2, 4, 32, requires_grad=True)
    clean = torch.randn(2, 4, 2, 4, 4)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([0.0, 1.0])
    output = pipeline.flow_loss(clean, context, noise=noise, sigma=sigma)
    inputs = torch.stack([clean[0], noise[1]])
    expected = pipeline.transformer(inputs, torch.tensor([0., 1000.]), context)
    torch.testing.assert_close(output.prediction, expected)
    torch.testing.assert_close(output.target, noise - clean)
    torch.testing.assert_close(output.loss, (expected - noise + clean).square().mean())
    output.loss.backward()
    assert context.grad.abs().sum() > 0


@pytest.mark.parametrize("solver,expected", [("euler", 3), ("heun", 5)])
def test_batch_guidance_equivalent_to_two_forwards(pipeline, solver, expected):
    context = torch.randn(2, 5, 32)
    negative = torch.randn_like(context)
    initial = torch.randn(2, 4, 2, 4, 4)
    original = initial.clone()
    options = dict(negative=negative, guidance=2.5, solver=solver, steps=3)
    serial, sigmas, calls = pipeline.sample_latents(initial, context, **options)
    paired, _, fused_calls = pipeline.sample_latents(initial, context, batch_guidance=True, **options)
    assert calls == 2 * expected and fused_calls == expected
    assert torch.equal(initial, original)
    torch.testing.assert_close(serial, paired, atol=4e-6, rtol=1e-5)
    torch.testing.assert_close(sigmas, torch.tensor([1., 6 / 7, 3 / 5, 0.]))


def test_euler_orientation_and_heun_corrector(pipeline, monkeypatch):
    # v(t) = t makes the exact integral and the terminal Euler error analytic.
    monkeypatch.setattr(pipeline, "forward", lambda x, t, c: torch.ones_like(x) * t.view(-1, 1, 1, 1, 1) / 1000)
    start = torch.ones(1, 4, 2, 2, 2)
    context = torch.randn(1, 4, 32)
    first = pipeline.sample_latents(start, context, steps=4, shift=1)[0]
    second = pipeline.sample_latents(start, context, steps=4, solver="heun", shift=1)[0]
    torch.testing.assert_close(first, start * 0.375)
    torch.testing.assert_close(second, start * (0.5 - 1 / 32))


def test_checkpoint_and_generator_replay(pipeline, tmp_path):
    pipeline.save_pretrained(tmp_path)
    restored = AutoModelForVideoGeneration.from_pretrained(tmp_path)
    assert restored.config == pipeline.config == AutoConfig.from_pretrained(tmp_path)
    assert isinstance(restored, WanForVideoGeneration)
    assert type(AutoModel.from_config(pipeline.config)).__name__ == "WanModel"
    text = torch.randn(1, 6, 32)
    def run(model):
        return model.generate(text, frames=5, height=16, width=16, steps=2,
                              generator=torch.Generator().manual_seed(9)).frames
    torch.testing.assert_close(run(pipeline), run(restored), atol=0, rtol=0)
    big = WanConfig.wan21()
    assert big == WanConfig.from_dict(json.loads(json.dumps(big.to_dict())))
    assert big.latent_shape(1, 81, 480, 832) == (1, 16, 21, 60, 104)


@pytest.mark.parametrize("sharded", [True, False])
def test_local_diffusers_components(pipeline, tmp_path, sharded):
    archive = pytest.importorskip("safetensors.torch")
    for name in ("vae", "transformer"):
        folder = tmp_path / name
        folder.mkdir()
        state = getattr(pipeline, name).state_dict()
        if sharded:
            names = ["a.safetensors", "b.safetensors"]
            layout = {key: names[i % 2] for i, key in enumerate(state)}
            for shard in names:
                archive.save_file({key: state[key] for key in state if layout[key] == shard}, folder / shard)
            (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": layout}), encoding="utf-8")
        else:
            archive.save_file(state, folder / "diffusion_pytorch_model.safetensors")
    restored = WanForVideoGeneration.from_diffusers(tmp_path, config=pipeline.config)
    for key, value in pipeline.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)


@pytest.mark.parametrize("shape", [(1, 4, 16, 16), (1, 5, 24, 16), (0, 5, 16, 16), (1, 5, 16, 9)])
def test_no_silent_video_cropping(shape):
    with pytest.raises(ValueError):
        WanConfig().latent_shape(*shape)


def test_invalid_sampling_and_codec_pairing(pipeline):
    with pytest.raises(ValueError):
        WanConfig(transformer={"in_channels": 8})
    with pytest.raises(ValueError):
        flow_sigmas(3, float("inf"))
    with pytest.raises(ValueError):
        flow_sigmas(0, 1)
    context = torch.randn(2, 5, 32)
    noise = torch.randn(2, 4, 2, 4, 4)
    with pytest.raises(ValueError, match="negative"):
        pipeline.sample_latents(noise, context, guidance=3)
    with pytest.raises(ValueError, match="negative"):
        pipeline.sample_latents(noise, context, negative=context[:, :2], batch_guidance=True)
    with pytest.raises(ValueError, match="sigma"):
        pipeline.flow_loss(noise, context, sigma=torch.tensor([0.2, float("nan")]))
