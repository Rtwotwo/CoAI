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


@torch.no_grad()
@pytest.mark.parametrize("device,dtype", [
    (dev, kind) for dev in DEVICES for kind in (torch.float32, torch.float16, torch.bfloat16)
    if dev == "cuda" or kind == torch.float32
])
@pytest.mark.parametrize("history,tile", [(0, 5), (3, 4), (7, 1), (21, 20)])
def test_no_padding_matches_absolute_suffix_on_every_inference_tile(device, history, tile, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable on this device")
    torch.manual_seed(150)
    rows = 11
    columns = history + rows
    q = torch.randn(2, 4, rows, 16, device=device, dtype=dtype)
    k, v = torch.randn(2, 2, 2, columns, 16, device=device, dtype=dtype)
    actual = tiled_causal_attention(q, k, v, tile_size=tile, scale=0.17)
    # Use the original grouped tensors and FP32 accumulation in the oracle.
    scores = q.float() @ k.float().repeat_interleave(2, dim=1).transpose(-2, -1)
    visible = torch.ones(rows, columns, dtype=torch.bool, device=device).tril(history)
    weights = (scores * 0.17).masked_fill(~visible, -torch.inf).softmax(-1)
    expected = weights @ v.float().repeat_interleave(2, dim=1)
    tolerance = {torch.float32: 3e-5, torch.float16: 2e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(actual.float(), expected, atol=tolerance, rtol=tolerance)


def test_bare_causal_flag_only_used_for_square_tiles(monkeypatch):
    calls = []
    raw = torch.nn.functional.scaled_dot_product_attention

    def record(q, k, v, **options):
        mask = options["attn_mask"]
        calls.append((q.size(2), k.size(2), options["is_causal"], mask is None))
        return raw(q, k, v, **options)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    x = torch.randn(1, 2, 9, 8)
    tiled_causal_attention(x, x, x, tile_size=4)
    assert calls == [(4, 4, True, True), (4, 8, False, False), (1, 9, False, True)]
