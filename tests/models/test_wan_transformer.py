"""Offline checks for the Wan2.1 text-to-video transformer.

https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/transformer/config.json
"""

from dataclasses import FrozenInstanceError

import pytest
import torch

from coai.models.video_generation.wan.transformer import WanTransformer3DModel, WanTransformerConfig, _rotate


def test_wan21_checkpoint_geometry_without_allocating_weights():
    config = WanTransformerConfig.wan21()
    assert (config.in_channels, config.out_channels, config.text_dim) == (16, 16, 4096)
    assert (config.num_attention_heads, config.attention_head_dim, config.num_layers) == (12, 128, 30)
    assert (config.ffn_dim, config.freq_dim, config.patch_size) == (8960, 256, (1, 2, 2))
    with pytest.raises(FrozenInstanceError):
        config.text_dim = 32
    with torch.device("meta"):
        model = WanTransformer3DModel(config)
    assert sum(p.numel() for p in model.parameters()) == 1_418_996_800
    state = model.state_dict()
    assert len(state) == 825
    assert state["patch_embedding.weight"].shape == (1536, 16, 1, 2, 2)
    assert state["condition_embedder.time_proj.weight"].shape == (9216, 1536)
    assert state["blocks.29.attn2.norm_k.weight"].shape == (1536,)
    assert state["blocks.0.ffn.net.0.proj.weight"].shape == (8960, 1536)
    assert state["proj_out.weight"].shape == (64, 1536)


def test_wan21_rotary_pairs_follow_temporal_row_column_order():
    config = WanTransformerConfig(num_layers=1, attention_head_dim=128, num_attention_heads=1)
    model = WanTransformer3DModel(config)
    grid = (2, 3, 4)
    # A real unit vector in each complex pair should rotate to (cos, sin).
    x = torch.zeros(1, 24, 1, 128)
    x[..., ::2] = 1
    rotated = _rotate(x, *model.rope(grid))[0, :, 0]
    coords = torch.cartesian_prod(*(torch.arange(n) for n in grid))
    angles = []
    for axis, pairs in enumerate((22, 21, 21)):
        rates = 10000.0 ** (-torch.arange(pairs, dtype=torch.float64) / pairs)
        angles.append(coords[:, axis, None] * rates)
    phase = torch.cat(angles, dim=-1)
    expected = torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(1)
    torch.testing.assert_close(rotated, expected.float())


def test_token_times_and_text_condition_the_denoiser():
    torch.manual_seed(91)
    model = WanTransformer3DModel(WanTransformerConfig())
    video = torch.randn(2, 4, 3, 4, 6, requires_grad=True)
    text = torch.randn(2, 7, 32, requires_grad=True)
    times = torch.tensor([10, 500])
    per_token = times[:, None].expand(2, 18).float().clone()
    with torch.no_grad():
        standard = model(hidden_states=video, timestep=times, encoder_hidden_states=text)
        assert standard.shape == video.shape
        torch.testing.assert_close(model(video, per_token, text), standard)
    per_token[0, 5] = 0.5
    output = model(video, per_token.requires_grad_(), text)
    assert not torch.allclose(output[0], standard[0])
    torch.testing.assert_close(output[1], standard[1])
    output.square().mean().backward()
    for value in (video, text, per_token, *model.parameters()):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    for value in (video, text, per_token):
        assert value.grad.abs().sum() > 0


def test_unpatchify_restores_local_time_coordinates_and_channels():
    config = WanTransformerConfig(patch_size=(2, 2, 3), out_channels=3)
    model = WanTransformer3DModel(config)
    local = torch.arange(36, dtype=torch.float32).reshape(2, 2, 3, 3)
    with torch.no_grad():
        model.proj_out.weight.zero_()
        model.proj_out.bias.copy_(local.flatten())
        output = model(torch.randn(1, 4, 4, 6, 6), torch.tensor([9]), torch.randn(1, 4, 32))
    expected = local.permute(3, 0, 1, 2).repeat(1, 2, 3, 2)
    torch.testing.assert_close(output, expected.unsqueeze(0), rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [
    {"patch_size": (1, 2)}, {"patch_size": (1, 0, 2)}, {"attention_head_dim": 15},
    {"num_attention_heads": 0}, {"num_layers": 0}, {"qk_norm": "per_head"}, {"eps": float("nan")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WanTransformerConfig(**kwargs)


@pytest.mark.parametrize(("video_shape", "time_shape", "text_shape", "message"), [
    ((2, 3, 2, 4, 4), (2,), (2, 5, 32), "hidden_states"),
    ((2, 4, 2, 5, 4), (2,), (2, 5, 32), "patch_size"),
    ((2, 4, 3, 4, 4), (2,), (2, 5, 32), "rope_max_seq_len"),
    ((2, 4, 2, 4, 4), (2, 4), (2, 5, 32), "timestep"),
    ((2, 4, 2, 4, 4), (2,), (1, 5, 32), "encoder_hidden_states"),
    ((2, 4, 2, 4, 4), (2,), (2, 5, 16), "encoder_hidden_states"),
])
def test_invalid_inputs(video_shape, time_shape, text_shape, message):
    model = WanTransformer3DModel(WanTransformerConfig(rope_max_seq_len=2))
    with pytest.raises(ValueError, match=message):
        model(torch.zeros(video_shape), torch.zeros(time_shape), torch.zeros(text_shape))
