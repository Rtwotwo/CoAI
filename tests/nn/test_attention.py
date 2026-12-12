"""Independent dense oracles for the sparse layouts and relative position bias."""

import pytest
import torch

from coai.nn import (
    DilatedAttention, PyramidAttention, RelativePositionBias, relative_position_bucket,
)
from coai.nn.cache import LayerCache


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("window", [1, 3, 20])
@pytest.mark.parametrize("backend", ["eager", "sdpa", "online"])
def test_dilated_matches_dense_mask_and_backward(groups, window, backend):
    """A full score mask provides an oracle independent of the gather code."""
    rates = (1, 2, 5)
    q = torch.randn(2, 4, 11, 4, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, 4 // groups, 11, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, 4 // groups, 11, 5, dtype=torch.double, requires_grad=True)
    layer = DilatedAttention(window, rates, block_size=3, backend=backend)
    actual = layer(q, k, v, groups=groups)
    positions = torch.arange(11)
    lag = positions[:, None] - positions
    spacing = torch.tensor([1, 2, 5, 1])[:, None, None]
    visible = (lag >= 0) & (lag < spacing * window) & (lag % spacing == 0)
    scores = q @ k.repeat_interleave(groups, 1).transpose(-2, -1) / 2
    expected = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v.repeat_interleave(groups, 1)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(expected)
    for found, reference in zip(torch.autograd.grad(actual, (q, k, v), seed),
                                torch.autograd.grad(expected, (q, k, v), seed)):
        torch.testing.assert_close(found, reference)


@pytest.mark.parametrize("window", [1, 2, 4, 19])
@pytest.mark.parametrize("backend", ["eager", "sdpa", "online"])
def test_pyramid_preserves_mass_for_identical_keys(window, backend):
    """Equal scores reduce to an exact running mean even after repeated carries."""
    q = torch.randn(2, 4, 17, 4, dtype=torch.double)
    k = torch.randn(2, 2, 1, 4, dtype=torch.double).expand(-1, -1, 17, -1)
    v = torch.randn(2, 2, 17, 3, dtype=torch.double, requires_grad=True)
    cache = LayerCache({}, 0)
    output = PyramidAttention(window, backend=backend)(q, k, v, groups=2, cache=cache)
    expected = v.cumsum(2).repeat_interleave(2, 1) / torch.arange(1, 18)[:, None]
    torch.testing.assert_close(output, expected)
    gradient, = torch.autograd.grad(output[:, :, -1].sum(), v)
    torch.testing.assert_close(gradient, torch.full_like(v, 2 / 17))
    expired = max(0, 17 - window + 1)
    summary_levels = {int(s[6:]) for s in cache.current if s.startswith("level_")}
    assert sum(2 ** level for level in summary_levels) == expired
    assert len(summary_levels) == expired.bit_count()


def test_pyramid_matches_explicit_interval_partition():
    """After thirteen expired rows the independent cover is [8, 4, 1]."""
    q, k, v = torch.randn(3, 2, 2, 16, 4, dtype=torch.double)
    actual = PyramidAttention(3)(q, k, v)
    blocks = [(0, 8), (8, 12), (12, 13), (13, 14), (14, 15), (15, 16)]

    def representatives(inputs):
        return torch.stack([inputs[:, :, a:b].mean(2) for a, b in blocks], dim=2)

    scores = q[:, :, -1:] @ representatives(k).transpose(-2, -1) / 2
    mass = scores.new_tensor([b - a for a, b in blocks])
    expected = (scores + mass.log()).softmax(-1) @ representatives(v)
    torch.testing.assert_close(actual[:, :, -1:], expected)


def test_dilated_cache_keeps_only_active_head_span():
    layer = DilatedAttention(4, (1, 3, 1000))
    cache = LayerCache({}, 0)
    q, k, v = torch.randn(3, 1, 2, 50, 4)
    layer(q, k, v, cache=cache)
    for tensor in cache.current.values():
        assert tensor.shape == (1, 2, 9, 4)
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()


def test_relative_buckets_and_suffix_visibility():
    lags = torch.tensor([-3, 0, 1, 2, 3, 4, 8, 16, 32, 64, 999])
    expected = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7])
    torch.testing.assert_close(relative_position_bucket(lags, 8, 64), expected)
    layer = RelativePositionBias(3, 8, 64)
    full = layer(19, 19)
    suffix = layer(3, 19)
    torch.testing.assert_close(full[:, :, -3:], suffix)
    assert suffix[:, :, 0, -2:].isneginf().all()
    assert suffix[:, :, -1].isfinite().all()
    suffix.masked_fill(suffix.isneginf(), 0).sum().backward()
    assert layer.table.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("make", [
    lambda: DilatedAttention(2, (0,)),
    lambda: DilatedAttention(3, ()),
    lambda: PyramidAttention(0),
    lambda: RelativePositionBias(4, 8, 4),
])
def test_invalid_layout(make):
    with pytest.raises(ValueError):
        make()
