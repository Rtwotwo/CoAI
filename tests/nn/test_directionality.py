"""Visibility oracles for causal, symmetric and two-stream diffusion layers."""

import pytest
import torch

from coai.cache_utils import LayerCache
from coai.models.diffusion_models.bd3lm import BD3LMConfig, BD3LMForMaskedLM
from coai.models.language.modernbert import ModernBertConfig, ModernBertForMaskedLM
from coai.nn.attention import (
    AutoregressiveAttention, AutoregressiveSelfAttention, BidirectionalAttention,
    BlockDiffusionAttention, block_diffusion_mask,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "sdpa", "online"])
@pytest.mark.parametrize("kv", [1, 2, 4])
def test_teacher_forcing_is_incremental_and_prefix_stable(backend, kv, device):
    layer = AutoregressiveSelfAttention(16, 4, kv, backend=backend).to(device)
    x = torch.randn(2, 8, 16, device=device, requires_grad=True)
    valid = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 1], [1] * 8], device=device, dtype=torch.bool)
    full = layer(x, valid=valid)
    parts = []
    state = None
    for i in range(8):
        out, state = layer.step(x[:, i:i + 1], state, valid=valid[:, i:i + 1])
        parts.append(out)
    assert state.key.shape == (2, kv, 8, 4)
    torch.testing.assert_close(full, torch.cat(parts, 1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(full[0, valid[0]], layer(x[:1, valid[0]])[0], atol=2e-5, rtol=2e-5)
    assert not full[~valid].any()
    branch = state.select(torch.tensor([1, 1, 0]))
    assert branch.length == 8 and branch.key.size(0) == 3
    full[:, 4].sum().backward()
    assert x.grad[:, 5:].count_nonzero() == 0 and x.grad.isfinite().all()


def test_failed_append_does_not_publish_half_a_pair():
    cache = LayerCache({"key": torch.ones(1, 1, 2, 4)}, 2)
    q = torch.ones(1, 1, 1, 4)
    with pytest.raises(ValueError):
        AutoregressiveAttention()(q, q, q, cache)
    assert cache.current == {}


def test_two_sided_context_and_document_boundaries():
    q = torch.zeros(1, 2, 6, 4)
    v = torch.arange(6.).view(1, 1, 6, 1)
    docs = torch.tensor([[1, 1, 1, 0, 1, -1]])
    y = BidirectionalAttention(1)(q, q[:, :1], v, documents=docs)
    torch.testing.assert_close(y[0, 0, :, 0], torch.tensor([.5, 1., 1.5, 3., 4., 0.]))


@pytest.mark.parametrize("device", DEVICES)
def test_encoder_geglu_packed_and_sparse_head(device):
    model = ModernBertForMaskedLM(ModernBertConfig(32, dim=16, hidden_dim=24, local_radius=1)).to(device)
    tokens = torch.randint(32, (1, 9), device=device)
    docs = torch.tensor([[0] * 5 + [1] * 4], device=device)
    valid = docs == 0
    logits = model(tokens, documents=docs)
    torch.testing.assert_close(logits[:, :5], model(tokens[:, :5]), rtol=1e-4, atol=2e-5)
    assert model(tokens, select=valid).shape == (5, 32)
    model.loss(tokens, tokens, valid=valid).backward()
    assert model.model.embedding.weight.grad.norm() > 0


@pytest.mark.parametrize("size", [1, 3, 7])
def test_block_mask_and_gradient(size):
    q, k, v = torch.randn(3, 1, 2, 14, 4, requires_grad=True)
    op = BlockDiffusionAttention(size)
    x, y = op(q, k, v), op(q, k, v, tiled=True)
    torch.testing.assert_close(x, y)
    for a, b in zip(torch.autograd.grad(x.sum(), (q, k, v)), torch.autograd.grad(y.sum(), (q, k, v))):
        torch.testing.assert_close(a, b)
    assert not block_diffusion_mask(7, size)[:7, 7:].diagonal().any()


@pytest.mark.parametrize("device", DEVICES)
def test_block_diffusion_equivalent_to_clean_cache_and_no_target_leaks(device):
    cfg = BD3LMConfig(19, dim=16, hidden_dim=32, block_size=3, layers=2)
    model = BD3LMForMaskedLM(cfg).to(device)
    clean = torch.randint(1, 19, (2, 8), device=device)
    noisy = torch.zeros_like(clean)
    full = model.model(noisy, clean)
    prefix = None
    for i in range(0, 8, 3):
        part, state = model.model.active(noisy[:, i:i + 3], prefix)
        assert state is prefix
        torch.testing.assert_close(full[:, i:i + 3], part, atol=2e-5, rtol=2e-5)
        if i < 6:
            _, prefix = model.model.active(clean[:, i:i + 3], prefix, commit=True)
    other = clean.clone()
    other[:, 3:] = other[:, 3:] % 18 + 1
    torch.testing.assert_close(full[:, :6], model.model(noisy, other)[:, :6])
    model.loss(clean, time=torch.ones(2, 3, device=device)).backward()
    assert model.model.embedding.weight.grad.isfinite().all()
    ids = model.generate(clean[:, :2], 8, steps=2)
    assert torch.equal(ids[:, :2], clean[:, :2]) and not (ids == 0).any()
