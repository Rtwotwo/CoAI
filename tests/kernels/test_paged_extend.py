"""Independent FP64 oracles, read-only page leases and launch safety."""

from unittest.mock import patch

import pytest
import torch

from coai.ops.attn.paged_extend import PagedExtend


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = [("cpu", "torch")] + ([("cuda", "torch"), ("cuda", "cuda")] if CUDA else [])
TOLERANCE = {torch.float32: 5e-6, torch.float16: 0.001, torch.bfloat16: 0.008}


def _dense(q, k, v, past, scale, window=None, chunk=None):
    """Full logical attention, independent of page layout and block boundaries."""
    n = past.size(1)
    groups = q.size(0) // k.size(0)
    keys = torch.cat((past[0].transpose(0, 1), k), 1).double().repeat_interleave(groups, 0)
    values = torch.cat((past[1].transpose(0, 1), v), 1).double().repeat_interleave(groups, 0)
    rows = torch.arange(n, n + q.size(1))[:, None]
    columns = torch.arange(keys.size(1))
    visible = columns <= rows
    if window:
        visible &= rows - columns < window
    if chunk:
        visible &= rows // chunk == columns // chunk
    logits = (q.double() @ keys.transpose(1, 2)) * scale
    return logits.masked_fill(~visible, -torch.inf).softmax(-1) @ values


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("dtype", TOLERANCE)
@pytest.mark.parametrize("width,size,length,groups,window,chunk", [
    (1, 1, 1, 1, None, None),
    (31, 7, 5, 3, None, 17),
    (64, 16, 6, 1, 1, None),
    (80, 15, 37, 3, 96, None),
    (128, 32, 9, 3, None, None),
    (256, 64, 11, 2, 133, 241),
    (17, 193, 137, 2, None, None),
])
def test_shared_prefix_and_strided_suffix(device, backend, dtype, width, size, length,
                                          groups, window, chunk):
    gen = torch.Generator().manual_seed(307)
    lengths = (1, size, 2 * size + 1, 3 * size + 259)
    batch, kv_heads = len(lengths), 2
    scale = 0.73 * width ** -0.5

    def rand(*shape):
        return torch.randn(shape, generator=gen).to(dtype)

    # Branch after a full page, and share that page with a shorter reader.
    # Leave unused layers, spare pages and stale final fragments poisoned.
    blocks = (lengths[-1] + size - 1) // size
    ids = torch.randperm(blocks + 5, generator=gen).tolist()
    pages = [[ids[0]], [ids[0]], [ids[0], ids[-1], ids[-2]], ids[:blocks]]
    history = rand(2, lengths[-1], kv_heads, width)
    branch = torch.cat((history[:, :size], rand(2, size + 1, kv_heads, width)), 1)
    past = (history[:, :1], history[:, :size], branch, history)
    pool = torch.full((6, len(ids) * size, kv_heads, width), torch.nan, dtype=dtype)
    for row, logical in zip(pages, past, strict=True):
        columns = [p * size + j for p in row for j in range(size)]
        pool[2:4, columns[:logical.size(1)]] = logical

    # Nonzero storage offset, transposed heads, strided channels and broadcast V.
    q = rand(batch, length, groups * kv_heads, width).to(device).transpose(1, 2)
    k = rand(batch, kv_heads, length, width * 2).to(device)[..., 1::2]
    v = rand(1, kv_heads, length, width).to(device).expand(batch, -1, -1, -1)
    storage = pool.to(device)
    table = PagedExtend(storage, size, lengths, pages, backend=backend)
    assert table.positions().tolist() == [[n] for n in lengths]
    assert table.table_bytes == 4 * batch * (blocks + 1)
    pages[-1].clear()  # Table ownership is independent of host list mutations.
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    inputs = (storage, q, k, v)
    original = [x.cpu().clone() for x in inputs]
    expected = torch.stack([
        _dense(original[1][i], original[2][i], original[3][i], logical, scale, window, chunk)
        for i, logical in enumerate(past)
    ])
    result = table.attend(1, q, k, v, scale=scale, window=window, chunk=chunk)
    assert result.shape == q.shape and result.device == q.device and result.dtype == dtype
    tol = TOLERANCE[dtype]
    torch.testing.assert_close(result.cpu().double(), expected, rtol=tol, atol=tol)
    for x, before in zip(inputs, original, strict=True):
        assert torch.equal(x.cpu().view(bits), before.view(bits))


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("poison,window,chunk", [(6, None, None), (4, 2, None), (6, None, 4), (8, 3, 5)])
def test_poisoned_future_or_expired_kv(device, backend, poison, window, chunk):
    # Prefix ends at column 4. Adjacent queries can disagree on whether a
    # poisoned column is live, even within a single pair or softmax tile.
    pool = torch.full((2, 12, 1, 7), torch.nan, device=device)
    logical = torch.arange(14, dtype=torch.float32, device=device)
    logical[poison] = torch.nan
    pool[:, [8, 9, 10, 11, 0]] = logical[:5, None, None]
    table = PagedExtend(pool, 4, [5], [[2, 0]], backend=backend)
    q = pool.new_zeros((1, 3, 9, 7))
    x = logical[5:].view(1, 1, 9, 1).expand(1, 1, 9, 7)
    actual = table.attend(0, q, x, x, scale=1., window=window, chunk=chunk)
    # With zero queries the expected output is the mean of visible positions.
    expected = []
    for p in range(5, 14):
        visible = [i for i in range(p + 1) if (not window or p - i < window)
                   and (not chunk or p // chunk == i // chunk)]
        expected.append(float("nan") if poison in visible else sum(visible) / len(visible))
    ref = q.new_tensor(expected).view(1, 1, 9, 1).expand_as(q)
    torch.testing.assert_close(actual, ref, equal_nan=True)


def test_reference_bounds_both_tile_dimensions():
    # A page may itself be much larger than a KV tile. Audit the operations
    # on a context spanning many tiles, with large negative initial logits.
    gen = torch.Generator().manual_seed(87)
    pool = torch.randn((2, 4096, 1, 4), generator=gen)
    pool[0].sub_(40.)
    table = PagedExtend(pool, 1024, [3999], [[0, 1, 2, 3]])
    q = torch.ones(1, 1, 133, 4)
    x = torch.randn((1, 1, 133, 4), generator=gen)
    expected = _dense(q[0], x[0], x[0], pool[:, :3999], 1.)
    select, bmm = torch.Tensor.index_select, torch.bmm
    gathers, products = [], []

    def track_select(tensor, dim, index):
        gathers.append(index.numel())
        return select(tensor, dim, index)

    def track_bmm(a, b):
        products.append((a.size(1), b.size(2)))
        return bmm(a, b)

    with patch.object(torch.Tensor, "index_select", track_select), patch("torch.bmm", track_bmm):
        result = table.attend(0, q, x, x, scale=1.)
    assert max(gathers) <= 128
    assert products and all(rows <= 32 and cols <= 128 for rows, cols in products)
    torch.testing.assert_close(result[0].double(), expected, rtol=5e-6, atol=5e-6)


@pytest.mark.parametrize("size,lengths,rows", [
    (True, [1], [[0]]), (0, [1], [[0]]), (3, [1], [[0]]), (2, [], []),
    (2, None, [[0]]), (2, [1], [1]), (2, [1, 2], [[0]]), (2, [0], [[]]),
    (2, [-1], [[0]]), (2, [True], [[0]]), (2, [1.0], [[0]]), (2, [2**30], [[0]]),
    (2, [2], [[0, 1]]), (2, [3], [[0]]), (2, [3], [[0, 0]]),
    (2, [1], [[False]]), (2, [1], [[-1]]), (2, [1], [[4]]), (2, [1], [[0.]]),
])
def test_invalid_prefix_table(size, lengths, rows):
    with pytest.raises(ValueError):
        PagedExtend(torch.ones(2, 8, 1, 4), size, lengths, rows)


def test_arena_contracts():
    pool = torch.zeros(2, 8, 1, 4)
    for bad in (None, pool[:1], pool[:, :0], pool.transpose(0, 1), pool.double(),
                pool._neg_view(), pool.clone().requires_grad_(), pool.to("meta")):
        with pytest.raises(ValueError):
            PagedExtend(bad, 2, [2], [[0]])
    for backend in ("other", "cuda"):
        with pytest.raises(ValueError):
            PagedExtend(pool, 2, [2], [[0]], backend=backend)


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_invalid_projections_and_arguments_never_launch(device, backend):
    pool = torch.zeros(2, 8, 2, 4, device=device)
    table = PagedExtend(pool, 2, [2], [[0]], backend=backend)
    x = pool.new_ones((1, 2, 2, 4))
    with patch("coai.ops.attn.paged_extend.launch") as kernel:
        for bad in (None, x[:, :1], x[:, :, :1], x[..., :3], x[:0], x.double(), x.to("meta"),
                    x.to_sparse(), x._neg_view(), x.clone().requires_grad_(), pool[:1, :2]):
            for i in range(3):
                projections = [x, x, x]
                projections[i] = bad
                with pytest.raises(ValueError):
                    table.attend(0, *projections, scale=1.)
        for length in (0, 2**28, 2**30):
            bad = x[:, :, :1].expand(-1, -1, length, -1)
            with pytest.raises(ValueError):
                table.attend(0, bad, bad, bad, scale=1.)
        for layer in (-1, True, 1):
            with pytest.raises(ValueError):
                table.attend(layer, x, x, x, scale=1.)
        for scale in (0., -1., True, None, float("inf"), float("nan"), 1e39):
            with pytest.raises(ValueError):
                table.attend(0, x, x, x, scale=scale)
        for limit in (0, -1, True, 2., 2**30):
            for name in ("window", "chunk"):
                with pytest.raises(ValueError):
                    table.attend(0, x, x, x, scale=1., **{name: limit})
        kernel.assert_not_called()


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_revalidate_resized_backing_and_shape_before_launch(device, backend):
    pool = torch.zeros(2, 8, 1, 4, device=device)
    table = PagedExtend(pool, 2, [2], [[3]], backend=backend)
    x = pool.new_ones((1, 1, 3, 4))
    short = pool.new_ones((1, 1, 3, 8))[..., 1::2]
    # Enough bytes for numel, too few for the strided view including its offset.
    short.untyped_storage().resize_(short.numel() * short.element_size())
    with patch("coai.ops.attn.paged_extend.launch") as kernel:
        for args in ((short, x, x), (x, short, x), (x, x, short)):
            with pytest.raises(ValueError, match="storage"):
                table.attend(0, *args, scale=1.)
        pool.resize_(2, 4, 1, 4)
        with pytest.raises(ValueError, match="arena"):
            table.attend(0, x, x, x, scale=1.)
        pool.resize_(2, 8, 1, 4)
        pool.untyped_storage().resize_(pool.numel() * pool.element_size() - 4)
        with pytest.raises(ValueError, match="storage"):
            table.attend(0, x, x, x, scale=1.)
        with pytest.raises(ValueError, match="storage"):
            PagedExtend(pool, 2, [2], [[3]], backend=backend)
        kernel.assert_not_called()


def test_reject_misaligned_and_separately_wrapped_aliases():
    buf = bytearray(512)
    pool = torch.frombuffer(buf, dtype=torch.float32, count=64).view(2, 8, 1, 4)
    shifted = torch.frombuffer(buf, dtype=torch.float32, count=64, offset=1).view_as(pool)
    with pytest.raises(ValueError, match="misaligned"):
        PagedExtend(shifted, 2, [2], [[0]])
    table = PagedExtend(pool, 2, [2], [[0]])
    x = torch.ones(1, 1, 2, 4)
    for offset in (128, 257):  # Aligned overlap or disjoint misalignment.
        bad = torch.frombuffer(buf, dtype=torch.float32, count=8, offset=offset).view_as(x)
        with pytest.raises(ValueError):
            table.attend(0, x, x, bad, scale=1.)


@pytest.mark.skipif(not CUDA, reason="NVIDIA CUDA required")
def test_stream_capture_and_native_width_guards():
    pool = torch.zeros(2, 8, 1, 4, device="cuda")
    table = PagedExtend(pool, 2, [2], [[0]], backend="cuda")
    x = pool.new_ones((1, 1, 3, 4))
    with patch("coai.ops.attn.paged_extend.launch") as kernel:
        with pytest.raises(ValueError, match="256"):
            PagedExtend(pool.new_empty((2, 8, 1, 257)), 2, [2], [[0]], backend="cuda")
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
            table.attend(0, x, x, x, scale=1.)
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            with pytest.raises(RuntimeError, match="capture"):
                PagedExtend(pool, 2, [2], [[0]], backend="cuda")
            with pytest.raises(RuntimeError, match="capture"):
                table.attend(0, x, x, x, scale=1.)
        kernel.assert_not_called()
