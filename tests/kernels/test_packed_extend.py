"""Packed prefix extension against independent, per-request FP64 attention."""

from unittest.mock import patch

import pytest
import torch

from coai.kernels.cuda.runtime import launch
from coai.kernels.paged_extend import PagedExtend


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = [("cpu", "torch")] + ([("cuda", "torch"), ("cuda", "cuda")] if CUDA else [])
TOLERANCE = {torch.float32: 5e-6, torch.float16: 0.001, torch.bfloat16: 0.008}


def _dense(past, q, k, v, scale, window, chunk):
    """One logical sequence with no page table, packing or query tiling."""
    prefix = past.size(1)
    groups = q.size(0) // k.size(0)
    keys = torch.cat((past[0].transpose(0, 1), k), 1).double().repeat_interleave(groups, 0)
    values = torch.cat((past[1].transpose(0, 1), v), 1).double().repeat_interleave(groups, 0)
    positions = torch.arange(prefix, keys.size(1))[:, None]
    columns = torch.arange(keys.size(1))
    visible = columns <= positions
    if window:
        visible &= positions - columns < window
    if chunk:
        visible &= positions // chunk == columns // chunk
    scores = q.double() @ keys.transpose(1, 2) * scale
    return scores.masked_fill(~visible, -torch.inf).softmax(-1) @ values


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("dtype", TOLERANCE)
@pytest.mark.parametrize("width,size,suffixes,groups,window,chunk", [
    (1, 3, (1, 1, 1, 1, 1), 1, None, None),
    (17, 67, (1, 137, 2, 9, 3), 3, None, None),
    (33, 7, (19, 1, 4, 5, 2), 2, 6, None),
    (79, 13, (2, 3, 37, 1, 5), 3, None, 11),
    (129, 5, (3, 4, 1, 7, 16), 2, 8, 13),
    (256, 4, (5, 2, 9, 2, 1), 1, 1, 3),
])
def test_packed_strided_gqa(device, backend, dtype, width, size, suffixes, groups, window, chunk):
    def rand(*shape):
        return torch.randn(shape).to(dtype)

    # Three readers share a full or partial first page. Other pages,
    # invisible final fragments and all unrelated layers stay poisoned.
    kv_heads = 2
    history = rand(2, 2 * size + 1, kv_heads, width)
    past = (history[:, :1], history, history[:, :size],
            rand(2, 2 * size - 1, kv_heads, width), rand(2, size - 1, kv_heads, width))
    lengths = [row.size(1) for row in past]
    pages = [[3], [3, 1, 4], [3], [5, 2], [0]]
    arena = torch.full((6, 7 * size, kv_heads, width), torch.nan, dtype=dtype)
    for ids, logical in zip(pages, past, strict=True):
        physical = [page * size + j for page in ids for j in range(size)]
        arena[2:4, physical[:logical.size(1)]] = logical
    storage = arena.to(device)
    plan = list(suffixes)
    table = PagedExtend(storage, size, lengths, pages, suffix_lengths=plan, backend=backend)
    plan.clear()
    assert table.positions().tolist() == [[n] for n in lengths]

    total = sum(suffixes)
    q = rand(1, total + 1, groups * kv_heads, width).to(device)[:, 1:].transpose(1, 2)
    k = rand(1, kv_heads, total, width * 2).to(device)[..., 1::2]
    v = rand(1, kv_heads, 2 * total, width).to(device)[:, :, 1::2]
    scale = 0.83 * width ** -0.5
    inputs = (q, k, v, storage)
    original = [x.cpu().clone() for x in inputs]
    rows = [x[0].split(suffixes, dim=1) for x in original[:3]]
    expected = torch.cat([
        _dense(prefix, qi, ki, vi, scale, window, chunk)
        for prefix, qi, ki, vi in zip(past, *rows, strict=True)
    ], dim=1)
    result = table.attend(1, q, k, v, scale=scale, window=window, chunk=chunk)
    assert result.shape == q.shape and result.dtype == dtype and result.device == q.device
    tol = TOLERANCE[dtype]
    torch.testing.assert_close(result[0].cpu().double(), expected, atol=tol, rtol=tol)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for x, before in zip(inputs, original, strict=True):
        assert torch.equal(x.cpu().view(bits), before.view(bits))


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("window,chunk", [(None, None), (2, None), (None, 4), (3, 5)])
def test_poison_cannot_cross_requests_or_visible_interval(device, backend, window, chunk):
    # The middle request is entirely NaN. Both neighbors have odd suffixes,
    # with poison at different positions relative to pair and chunk edges.
    lengths, suffixes = (3, 1, 5), (5, 1, 7)
    pool = torch.full((2, 16, 1, 7), torch.nan)
    left = torch.arange(8, dtype=torch.float32)
    right = torch.arange(12, dtype=torch.float32) + 100
    left[4] = right[4] = torch.nan
    pool[:, 8:11] = left[:3, None, None]
    pool[:, [4, 5, 6, 7, 0]] = right[:5, None, None]
    table = PagedExtend(pool.to(device), 4, lengths, [[2], [3], [1, 0]],
                        suffix_lengths=suffixes, backend=backend)
    middle = torch.full((2,), torch.nan)
    logical = (left, middle, right)
    data = torch.cat([x[n:] for x, n in zip(logical, lengths, strict=True)]).to(device)
    x = data.view(1, 1, -1, 1).expand(1, 1, -1, 7)
    q = x.new_zeros((1, 3, x.size(2), 7))
    actual = table.attend(0, q, x, x, scale=1., window=window, chunk=chunk)
    # With zero queries, averaging only the visible values avoids 0 * NaN.
    means = []
    for row, n in zip(logical, lengths, strict=True):
        for p in range(n, len(row)):
            visible = [j for j in range(p + 1) if (not window or p - j < window)
                       and (not chunk or p // chunk == j // chunk)]
            means.append(row[visible].double().mean())
    ref = torch.stack(means).to(q).view(1, 1, -1, 1).expand_as(q)
    torch.testing.assert_close(actual, ref, equal_nan=True)


@pytest.mark.parametrize("bad", [
    1, [], [1], [1, 2, 3], [True, 1], [1, 2.0], [1, 0], [-1, 1], [1, torch.tensor(2)],
    {1, 2}, b"12", [2**30, 1], [2**29, 2**29], [2**28, 2**28],
])
def test_invalid_suffix_lengths(bad):
    with pytest.raises(ValueError, match="suffix"):
        PagedExtend(torch.zeros(2, 4, 1, 4), 2, [1, 2], [[0], [1]], suffix_lengths=bad)


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_packed_projection_guards(device, backend):
    pool = torch.ones(2, 8, 2, 4, device=device)
    table = PagedExtend(pool, 2, [1, 2], [[0], [1]], suffix_lengths=[1, 3], backend=backend)
    x = pool.new_ones((1, 2, 4, 4))
    short = pool.new_ones((1, 2, 4, 8))[..., 1::2]
    short.untyped_storage().resize_(short.numel() * short.element_size())
    with patch("coai.kernels.paged_extend.launch") as kernel:
        for bad in (x.expand(2, -1, -1, -1), x[:, :, :3], x[:, :1], x[..., :3],
                    x.half(), pool[:1, :4].transpose(1, 2), short):
            for i in range(3):
                projections = [x, x, x]
                projections[i] = bad
                with pytest.raises(ValueError):
                    table.attend(0, *projections, scale=1.)
        for bad in (x[:, :, :3], x.reshape(2, 2, 2, 4)):
            with pytest.raises(ValueError):
                table.attend(0, bad, bad, bad, scale=1.)
        with pytest.raises(ValueError, match="32-bit"):
            table.attend(0, x[:, :1].expand(1, 2**28, 4, 4), x, x, scale=1.)
        kernel.assert_not_called()


@pytest.mark.skipif(not CUDA, reason="NVIDIA CUDA required")
def test_one_async_launch_per_layer_on_owner_stream():
    suffixes = [1, 2, 129, 1, 5]
    with torch.cuda.stream(torch.cuda.Stream()):
        pool = torch.ones(4, 4, 1, 9, device="cuda")
        table = PagedExtend(pool, 4, [1] * 5, [[0]] * 5, backend="cuda", suffix_lengths=suffixes)
        q = pool.new_ones((1, sum(suffixes), 3, 9)).transpose(1, 2)
        x = pool.new_ones((1, 1, sum(suffixes), 18))[..., 1::2]
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
            table.attend(0, q, x, x, scale=1.)
        with patch("coai.kernels.paged_extend.launch", wraps=launch) as kernel:
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                outputs = [table.attend(layer, q, x, x, scale=1.) for layer in (0, 1)]
            finally:
                torch.cuda.set_sync_debug_mode(previous)
        assert kernel.call_count == 2
        for call in kernel.call_args_list:
            assert call.args[0] == "paged_extend"
            assert call.args[2] == q.size(1) * sum((n + 1) // 2 for n in suffixes)
            assert [a.data_ptr() for a in call.args[4:7]] == [q.data_ptr(), x.data_ptr(), x.data_ptr()]
        for output in outputs:
            torch.testing.assert_close(output, q)
