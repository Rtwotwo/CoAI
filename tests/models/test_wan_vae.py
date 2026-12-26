"""CPU checks for Wan2.1 video geometry, temporal history and latent scaling.

https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py
"""

from dataclasses import replace

import pytest
import torch

from coai.models.video_generation.wan.vae import WanVAEConfig, WanVideoVAE


@pytest.fixture
def vae():
    return WanVideoVAE(WanVAEConfig.tiny()).eval()


@pytest.mark.parametrize("frames", [1, 5, 9])
@torch.no_grad()
def test_rgb_video_geometry_and_reconstruction(vae, frames):
    assert vae.config == WanVAEConfig()
    assert (vae.config.temporal_compression_ratio, vae.config.spatial_compression_ratio) == (4, 8)
    video = torch.rand(2, 3, frames, 16, 24) * 2 - 1
    posterior = vae.encode(video)
    raw = posterior.mode()
    assert raw.shape == posterior.logvar.shape == (2, 4, (frames - 1) // 4 + 1, 2, 3)
    assert torch.equal(raw, posterior.mean)
    assert torch.equal(vae.normalize(raw), raw)
    decoded = vae.decode(raw)
    assert decoded.shape == video.shape
    assert decoded.abs().max() <= 1
    torch.testing.assert_close(vae(video), decoded)


@torch.no_grad()
def test_first_frame_and_complete_prefix_are_independent_of_future_chunks(vae):
    video = torch.randn(1, 3, 13, 16, 16)
    latents = torch.randn(1, 4, 4, 2, 2)
    moments = vae.encode(video).parameters
    decoded = vae.decode(latents)
    for steps in (1, 2, 3):
        frames = 1 + 4 * (steps - 1)
        prefix = vae.encode(video[:, :, :frames]).parameters
        torch.testing.assert_close(prefix, moments[:, :, :steps])
        torch.testing.assert_close(vae.decode(latents[:, :, :steps]), decoded[:, :, :frames])

    # Alternate clip sizes, then repeat the full call to catch stale history.
    vae.encode(torch.randn(2, 3, 5, 8, 24))
    vae.decode(torch.randn(2, 4, 2, 1, 3))
    torch.testing.assert_close(vae.encode(video).parameters, moments)
    torch.testing.assert_close(vae.decode(latents), decoded)


def test_gradients_cross_chunk_boundaries_in_both_directions(vae):
    video = torch.randn(1, 3, 9, 16, 16, requires_grad=True)
    posterior = vae.encode(video)
    latents = posterior.sample(generator=torch.Generator().manual_seed(37))
    grad = torch.autograd.grad(latents[:, :, -1].square().mean(), video, retain_graph=True)[0]
    assert grad[:, :, :5].abs().sum() > 0

    latents.retain_grad()
    vae.decode(latents)[:, :, -1].square().mean().backward()
    assert latents.grad[:, :, :-1].abs().sum() > 0
    assert torch.isfinite(video.grad).all()
    for name, param in vae.named_parameters():
        if name.endswith("time_conv.weight"):
            assert param.grad is not None and param.grad.abs().sum() > 0, name


@torch.no_grad()
def test_posterior_clamps_log_variance_and_uses_private_generator(vae):
    vae.quant_conv.weight.zero_()
    vae.quant_conv.bias[4:].copy_(torch.tensor([-100.0, -1.0, 2.0, 100.0]))
    video = torch.randn(1, 3, 5, 8, 8)
    posterior = vae.encode(video)
    assert posterior.logvar[0, :, 0, 0, 0].tolist() == [-30.0, -1.0, 2.0, 20.0]
    state = torch.random.get_rng_state()
    noise = torch.randn(posterior.mean.shape, generator=torch.Generator().manual_seed(9))
    sampled = posterior.sample(generator=torch.Generator().manual_seed(9))
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.testing.assert_close(sampled, posterior.mean + (0.5 * posterior.logvar).exp() * noise)
    output = vae(video, sample_posterior=True, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(output, vae.decode(sampled))


def test_wan21_channel_scaling_preserves_dtype_and_round_trips():
    config = WanVAEConfig.wan21()
    assert (config.base_dim, config.latent_channels, config.num_res_blocks) == (96, 16, 2)
    vae = WanVideoVAE(replace(config, base_dim=4, num_res_blocks=1))
    raw = torch.randn(2, 16, 3, 2, 4, dtype=torch.float64)
    normalized = vae.normalize(raw)
    assert normalized.dtype == raw.dtype
    for i, (mean, std) in enumerate(zip(config.latents_mean, config.latents_std)):
        torch.testing.assert_close(normalized[:, i], (raw[:, i] - mean) / std)
    torch.testing.assert_close(vae.denormalize(normalized), raw)


@pytest.mark.parametrize(
    "options",
    [
        {"base_dim": 0},
        {"num_res_blocks": 0},
        {"dim_mult": (1, 2, 4)},
        {"dropout": -0.1},
        {"latents_mean": (0.0,)},
        {"latents_std": (0.0, 1.0, 1.0, 1.0)},
        {"latents_mean": (float("nan"),) * 4},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        WanVAEConfig(**options)


def test_rejects_incomplete_chunks_invalid_spatial_sizes_and_bad_channels(vae):
    with pytest.raises(ValueError, match=r"4k\+1"):
        vae.encode(torch.randn(1, 3, 8, 16, 16))
    with pytest.raises(ValueError, match="multiples of 8"):
        vae.encode(torch.randn(1, 3, 5, 16, 17))
    for video in (torch.randn(1, 3, 8, 8), torch.randn(1, 1, 1, 8, 8), torch.ones(1, 3, 1, 8, 8).long()):
        with pytest.raises(ValueError, match="video"):
            vae.encode(video)
    for method in (vae.decode, vae.normalize, vae.denormalize):
        for latents in (torch.randn(1, 3, 2, 2, 2), torch.empty(1, 4, 0, 2, 2)):
            with pytest.raises(ValueError, match="latents"):
                method(latents)
