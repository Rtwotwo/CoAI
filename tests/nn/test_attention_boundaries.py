"""Numerical oracles for independent masking, append and depth recurrence paths."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from coai import AutoModelForCausalLM, CausalLM, CoAIConfig
from coai.cache_utils import LayerCache
from coai.masking_utils import causal_mask, packed_causal_mask, prefix_lm_mask
from coai.nn import (
    AutoregressiveAttention, CausalAttention, GatedLoopAttention, LoopAttention,
    MixtureLoopAttention, PackedCausalAttention, PrefixLMAttention, SelfAttention,
)


@pytest.mark.parametrize("backend", ["sdpa", "eager", "online"])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_asymmetric_causal_grouping_and_gradient(backend, kv_heads):
    q = torch.randn(2, 4, 3, 6, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, kv_heads, 7, 6, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, kv_heads, 7, 5, dtype=torch.double, requires_grad=True)
    bias = torch.randn(1, 4, 3, 7, dtype=torch.double)
    bias[:, :, 0, -1] = 1000
    output = CausalAttention(backend)(q, k, v, mask=bias)
    reference = []
    for i in range(3):
        limit = 5 + i
        keys = k[:, :, :limit].repeat_interleave(4 // kv_heads, 1)
        values = v[:, :, :limit].repeat_interleave(4 // kv_heads, 1)
        scores = q[:, :, i:i+1] @ keys.transpose(-2, -1) / 6 ** 0.5
        reference.append((scores + bias[:, :, i:i+1, :limit]).softmax(-1) @ values)
    expected = torch.cat(reference, 2)
    torch.testing.assert_close(output, expected)
    probe = torch.randn_like(output)
    for actual, oracle in zip(torch.autograd.grad(output, (q, k, v), probe),
                              torch.autograd.grad(expected, (q, k, v), probe)):
        torch.testing.assert_close(actual, oracle)


def test_packing_reused_labels_and_padding():
    segments = torch.tensor([[7, 7, 8, 7, 7, -1], [-1] * 6])
    visible = packed_causal_mask(segments)
    assert visible[0, 0, 4].tolist() == [False, False, False, True, True, False]
    assert not visible[1].any()
    valid = torch.tensor([[True, False, True, True, True, False], [False] * 6])
    suffix = packed_causal_mask(segments, queries=3, valid=valid)
    torch.testing.assert_close(suffix, packed_causal_mask(segments, valid=valid)[:, :, -3:])


@pytest.mark.parametrize("backend", ["eager", "online", "sdpa"])
def test_packed_attention_matches_independent_documents(backend):
    q, k, v = torch.randn(3, 1, 2, 9, 4)
    segments = torch.tensor([[1, 1, 1, 2, 2, 1, 1, 1, -1]])
    split = PackedCausalAttention(backend)(q, k, v, segments)
    for start, end in ((0, 3), (3, 5), (5, 8)):
        expected = CausalAttention()(q[:, :, start:end], k[:, :, start:end], v[:, :, start:end])
        torch.testing.assert_close(split[:, :, start:end], expected)
    assert split[:, :, -1].count_nonzero() == 0


@pytest.mark.parametrize("backend", ["eager", "online", "sdpa"])
def test_prefix_lm_visibility_and_empty_rows(backend):
    q = torch.zeros(3, 4, 5, 2)
    k = torch.zeros(3, 1, 5, 2)
    values = torch.arange(5.).expand(3, 1, 1, 5).transpose(-1, -2)
    lengths = torch.tensor([0, 3, 5])
    valid = torch.ones(3, 5, dtype=torch.bool)
    valid[2, -1] = False
    result = PrefixLMAttention(backend)(q, k, values, lengths, valid=valid)
    expected = torch.tensor([[0., 0.5, 1., 1.5, 2.], [1., 1., 1., 1.5, 2.], [1.5] * 4 + [0.]])
    torch.testing.assert_close(result[:, 0, :, 0], expected)
    mask = prefix_lm_mask(lengths, 5, 2)
    torch.testing.assert_close(mask[0, 0], causal_mask(2, 5, "cpu"))


@pytest.mark.parametrize("backend", ["sdpa", "eager", "online"])
def test_append_keeps_compact_kv_and_old_prefix(backend):
    q = torch.randn(2, 6, 9, 4)
    k, v = torch.randn(2, 2, 2, 9, 4)
    layer = AutoregressiveAttention(backend)
    start = LayerCache({}, 0)
    first = layer(q[:, :, :4], k[:, :, :4], v[:, :, :4], start)
    old = deepcopy(start.current)
    suffix = LayerCache(start.current, 4)
    second = layer(q[:, :, 4:], k[:, :, 4:], v[:, :, 4:], suffix)
    torch.testing.assert_close(torch.cat((first, second), 2), CausalAttention()(q, k, v))
    torch.testing.assert_close(start.current, old)
    assert suffix.current["key"].shape == (2, 2, 9, 4)
    with pytest.raises(ValueError):
        layer(q[:, :, :1], k, v, LayerCache(start.current, 4))


def test_loop_initial_conditions_and_mass():
    x = torch.randn(2, 7, 8)
    fixed = LoopAttention(nn.Identity(), nn.Identity(), 3)
    gated = GatedLoopAttention(nn.Identity(), nn.Identity(), 3, dim=8)
    mixed = MixtureLoopAttention(nn.Identity(), nn.Identity(), 3, dim=8)
    weights = []
    torch.testing.assert_close(fixed(x), 8 * x)
    torch.testing.assert_close(gated(x), 1.5 ** 3 * x)
    torch.testing.assert_close(mixed(x, depth_weights=weights), (2 + 4 + 8) / 3 * x)
    torch.testing.assert_close(torch.stack(weights).sum(0), torch.ones(2, 7, 1))
    with pytest.raises(ValueError):
        fixed(x, caches=[LayerCache({}, 0)] * 3)


@pytest.mark.parametrize("mode", ["fixed", "gated", "mixture"])
@pytest.mark.parametrize("streams", [1, 2])
def test_depth_modes_train_branch_and_reload(mode, streams, tmp_path):
    config = CoAIConfig(
        19, dim=16, heads=4, kv_heads=2, layers=2, hidden_dim=24,
        patterns=("dense", "window"), window=3, attention_steps=3, depth_steps=2,
        loop_mode=mode, residual_streams=streams,
    )
    model = CausalLM(config)
    tokens = torch.randint(19, (2, 9))
    model.loss(tokens).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    model.eval()
    expected = model(tokens)
    prompt, cache = model.decode(tokens[:, :6])
    assert len(cache.layers) == 12
    suffix, _ = model.decode(tokens[:, 6:], cache)
    torch.testing.assert_close(torch.cat((prompt, suffix), 1), expected, atol=1e-5, rtol=1e-4)
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(tokens), expected)
    assert isinstance(restored.blocks[0].attention.attention, SelfAttention)
