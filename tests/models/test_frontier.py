"""Causality, distillation, compression boundaries and spatiotemporal encoder checks."""

import pytest
import torch

from coai import AutoModel, AutoModelForCausalLM, CausalLM, CoAIConfig, MoonViTConfig
from coai.nn import MaxBlockAttention, RotaryEmbedding


@pytest.mark.parametrize("pattern", [
    ("v4_csa",), ("v4_hca",), ("msa2",), ("indexed_mla",),
    ("indexed_mla", "indexed_mla_reuse", "indexed_mla_reuse", "indexed_mla_reuse"),
    ("dense", "window", "msa2", "v4_csa", "v4_hca", "indexed_mla", "indexed_mla_reuse"),
])
def test_sparse_training_and_streaming(pattern, tmp_path):
    config = CoAIConfig(
        31, dim=32, heads=4, layers=len(pattern), patterns=pattern, hidden_dim=48,
        block_size=4, window=3, index_pool_size=2, compression_rate=3, heavy_compression_rate=5,
        index_heads=3, output_groups=2, latent_rank=7, top_k=2, rotary_dim=4,
    )
    model = CausalLM(config)
    tokens = torch.randint(31, (2, 23))
    loss = model.loss(tokens, index_coef=0.2)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
        if "indexer.query" in name or ".iq.weight" in name:
            assert parameter.grad.abs().sum() > 0
    model.eval()
    expected = model(tokens)
    torch.testing.assert_close(model(tokens[:, :11]), expected[:, :11], atol=2e-5, rtol=2e-4)
    cache = None
    actual = []
    for start, stop in ((0, 2), (2, 3), (3, 5), (5, 13), (13, 14), (14, 23)):
        out, cache = model.decode(tokens[:, start:stop], cache)
        actual.append(out)
    torch.testing.assert_close(torch.cat(actual, 1), expected, atol=2e-5, rtol=2e-4)
    for mode, layer in zip(pattern, cache.layers):
        if mode == "indexed_mla_reuse":
            assert "index_keys" not in layer
        if mode == "v4_csa":
            assert layer["pending"].size(1) == 5 and layer["summaries"].size(1) == 7
        if mode == "msa2":
            assert layer["pooled_index"].size(1) == 11 and layer["index_tail"].size(1) == 1
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(tokens), expected)


def test_indexed_block_read_matches_dense_oracle_when_all_blocks_fit():
    layer = MaxBlockAttention(16, 2, block_size=4, pool_size=2, top_k=32, rotary_dim=4, index_heads=3)
    x = torch.randn(2, 15, 16)
    q = layer.rope(layer.q(x).unflatten(-1, (2, 8)).transpose(1, 2))
    memory = layer.rope(layer.kv(x))
    scores = q @ memory[:, None].transpose(-1, -2) / 8 ** 0.5
    visible = torch.ones(15, 15).tril().bool()
    expected = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ memory[:, None, :, 4:]
    torch.testing.assert_close(layer(x), layer.out(expected.transpose(1, 2).flatten(2)))


def test_inverse_rotary_and_schedule_validation():
    x = torch.randn(2, 4, 11, 8)
    layer = RotaryEmbedding(4)
    y = layer(x, 7, stride=4)
    torch.testing.assert_close(layer(y, 7, stride=4, inverse=True), x)
    with pytest.raises(ValueError):
        CoAIConfig(31, patterns=("indexed_mla_reuse",))
    with pytest.raises(ValueError):
        CausalLM(CoAIConfig(31, patterns=("msa2",), block_size=5, index_pool_size=2))


def test_grid_encoder_mask_pooling_and_reload(tmp_path):
    config = MoonViTConfig(
        dim=16, hidden_dim=24, heads=2, layers=2, patch_size=2, position_grid=4, output_dim=24,
    )
    model = AutoModel.from_config(config)
    clip = torch.randn(2, 3, 3, 8, 12)
    mask = torch.tensor([[True, False, True], [True, False, False]])
    output = model(clip, mask)
    assert output.shape == (2, 6, 24)
    torch.testing.assert_close(output[0:1], model(clip[0:1, [0, 2]]))
    torch.testing.assert_close(output[1:], model(clip[1:, 0]))
    output.square().mean().backward()
    assert model.patch.weight.grad.abs().sum() > 0
    model.save_pretrained(tmp_path)
    torch.testing.assert_close(AutoModel.from_pretrained(tmp_path)(clip, mask), output)
    with pytest.raises(ValueError):
        model(clip, torch.zeros_like(mask))
