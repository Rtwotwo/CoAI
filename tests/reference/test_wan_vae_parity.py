"""Offline CPU parity with randomly initialized Diffusers 0.35.2 weights.

https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/autoencoder_kl_wan.py
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/wan/pipeline_wan_i2v.py
"""

from dataclasses import replace

import pytest
import torch

from coai.models.video_generation.wan.vae import WanVAEConfig, WanVideoVAE


@pytest.fixture
def reference_class(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    if diffusers.__version__ != "0.35.2":
        pytest.skip("Requires Diffusers 0.35.2")
    # Diffusers imports unrelated vision models while loading its autoencoders.
    # The Wan VAE itself uses no torchvision operators.
    monkeypatch.setattr(diffusers.utils.import_utils, "_torchvision_available", False)
    if diffusers.utils.is_transformers_available():
        from transformers.utils import import_utils

        for flag in ("_torchvision_available", "_librosa_available"):
            monkeypatch.setattr(import_utils, flag, False, raising=False)
    return diffusers.AutoencoderKLWan


def test_full_checkpoint_schema_and_channel_statistics(reference_class):
    config = WanVAEConfig.wan21()
    with torch.device("meta"):
        reference = reference_class()
        native = WanVideoVAE(config)
        assert list(native.state_dict()) == list(reference.state_dict())
        native.load_state_dict(reference.state_dict(), strict=True)
    assert tuple(reference.config.dim_mult) == config.dim_mult
    assert tuple(reference.config.temperal_downsample) == config.temporal_downsample
    assert tuple(reference.config.latents_mean) == config.latents_mean
    assert tuple(reference.config.latents_std) == config.latents_std
    assert reference.config.scale_factor_temporal == config.temporal_compression_ratio
    assert reference.config.scale_factor_spatial == config.spatial_compression_ratio

    # The pipelines use inverse standard deviations for both directions.
    raw = torch.randn(2, 16, 3, 2, 3)
    mean = torch.tensor(reference.config.latents_mean).view(1, 16, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(reference.config.latents_std).view(1, 16, 1, 1, 1)
    normalized = (raw - mean) * inv_std
    torch.testing.assert_close(native.normalize(raw), normalized)
    torch.testing.assert_close(native.denormalize(normalized), normalized / inv_std + mean)


@pytest.mark.parametrize("batch, frames", [(1, 1), (2, 5), (1, 9), (2, 17)])
@torch.no_grad()
def test_posterior_sampling_and_temporal_decode_match_diffusers(reference_class, batch, frames):
    config = WanVAEConfig.tiny()
    if frames == 9:
        # Exercise both residual blocks and all 16 channels at reduced width.
        config = replace(WanVAEConfig.wan21(), base_dim=8)
    reference = reference_class(
        base_dim=config.base_dim,
        z_dim=config.latent_channels,
        num_res_blocks=config.num_res_blocks,
        latents_mean=list(config.latents_mean),
        latents_std=list(config.latents_std),
    ).eval()
    native = WanVideoVAE(config).eval()
    native.load_state_dict(reference.state_dict(), strict=True)

    video = torch.rand(batch, 3, frames, 16, 24) * 2 - 1
    expected = reference.encode(video).latent_dist
    actual = native.encode(video)
    torch.testing.assert_close(actual.parameters, expected.parameters)
    torch.testing.assert_close(actual.mode(), expected.mode())
    torch.testing.assert_close(actual.logvar, expected.logvar)
    torch.testing.assert_close(actual.std, expected.std)
    torch.testing.assert_close(actual.var, expected.var)
    torch.testing.assert_close(
        actual.sample(generator=torch.Generator().manual_seed(24)),
        expected.sample(generator=torch.Generator().manual_seed(24)),
    )

    # Compare decoded frames from identical inputs, independent of encoder error.
    latents = torch.randn_like(expected.mean)
    torch.testing.assert_close(native.decode(latents), reference.decode(latents).sample)
