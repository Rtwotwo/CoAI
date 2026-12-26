"""Compare suffix tiling against an explicit absolute-position attention oracle."""

import pytest
import torch

from coai.nn.attention.autoregressive import tiled_causal_attention


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("history,tile,kv_heads", [(0, 3, 1), (3, 2, 2), (5, 1, 4), (0, 23, 2)])
@pytest.mark.parametrize("padded", [True, False])
def test_suffix_gradients_and_masks(device, history, tile, kv_heads, padded):
    torch.manual_seed(7)
    rows, columns = 7, 7 + history
    q = torch.randn(2, 4, rows, 8, dtype=torch.double, device=device, requires_grad=True)
    k, v = [
        torch.randn(2, kv_heads, columns, 8, dtype=q.dtype, device=device, requires_grad=True)
        for _ in range(2)
    ]
    valid = torch.ones(2, columns, dtype=torch.bool, device=device)
    if padded:
        valid[0, :history + 3] = False
        valid[1, 1::3] = False
    actual = tiled_causal_attention(q, k, v, tile_size=tile, scale=0.3, key_mask=valid if padded else None)

    # Compute all scores without SDPA. An empty query has no visible mass.
    keys = k.repeat_interleave(4 // kv_heads, dim=1)
    values = v.repeat_interleave(4 // kv_heads, dim=1)
    allowed = torch.ones(rows, columns, device=device, dtype=torch.bool).tril(history)
    allowed = allowed[None, None] & valid[:, None, None]
    logits = (q @ keys.transpose(-2, -1)) * 0.3
    weights = logits.masked_fill(~allowed, torch.finfo(q.dtype).min).softmax(-1)
    expected = weights.masked_fill(~allowed, 0.) @ values
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)
    if padded:
        assert not actual[0, :, :3].count_nonzero()
    grad = torch.randn_like(actual)
    for result, oracle in zip(torch.autograd.grad(actual, (q, k, v), grad),
                              torch.autograd.grad(expected, (q, k, v), grad), strict=True):
        torch.testing.assert_close(result, oracle, atol=1e-11, rtol=1e-10)


def test_mask_bound_and_future_keys(monkeypatch):
    q = torch.randn(2, 4, 11, 8)
    k, v = torch.randn(2, 2, 2, 16, 8)
    mask = torch.ones(2, 16, dtype=torch.bool)
    shapes = []
    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention

    def record(q, k, v, **options):
        shapes.append(tuple(options["attn_mask"].shape))
        return original(q, k, v, **options)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", record)
    before = tiled_causal_attention(q, k, v, tile_size=4, key_mask=mask)
    assert shapes == [(2, 1, 4, 9), (2, 1, 4, 13), (2, 1, 3, 16)]
    v[:, :, 10:] += 90
    after = tiled_causal_attention(q, k, v, tile_size=4, key_mask=mask)
    torch.testing.assert_close(before[:, :, :5], after[:, :, :5])
    assert not torch.allclose(before[:, :, 5:], after[:, :, 5:])


@pytest.mark.parametrize("options", [
    {"tile_size": True}, {"tile_size": 0}, {"scale": float("nan")},
    {"dropout_p": 1.}, {"key_mask": torch.ones(1, 3)}, {"key_mask": torch.ones(1, 2, dtype=torch.bool)},
])
def test_reject_invalid_options(options):
    x = torch.randn(1, 2, 3, 4)
    with pytest.raises(ValueError):
        tiled_causal_attention(x, x, x, **{"tile_size": 2, **options})
