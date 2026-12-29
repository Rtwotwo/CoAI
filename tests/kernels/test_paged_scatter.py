"""Bitwise prefill placement, preflight rejection and stream ownership."""

from unittest.mock import patch

import pytest
import torch

from coai.ops.cuda.runtime import launch
from coai.ops.attn.paged_scatter import scatter_prompt_pages


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = [("cpu", "torch")] + ([("cuda", "torch"), ("cuda", "cuda")] if CUDA else [])


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("size,dim", [(1, 1), (7, 33), (16, 128), (31, 255)])
def test_scatter_bits_and_untouched_columns(device, backend, dtype, size, dim):
    lengths = (3 * size, size + 1, 1, 2 * size + 1)
    pages = ((5, -1, 2), (0, 7), (-1,), (-1, 3, 1))
    batch, heads, width = len(lengths), 3, max(lengths) + 4
    shape = (batch, heads, width, dim)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    limit = 2 ** (torch.iinfo(bits).bits - 1)
    gen = torch.Generator().manual_seed(917)

    def values(*sizes):
        raw = torch.randint(-limit, limit, sizes, dtype=bits, generator=gen)
        # Signed zero, NaN payloads and a subnormal in the first visible token.
        raw.flatten()[:4] = torch.tensor([-limit, limit - 1, -1, 1], dtype=bits)[:raw.numel()]
        return raw.to(device).view(dtype)

    dense = values(*shape)
    planes = (
        dense,
        values(batch, width, heads, dim).transpose(1, 2),
        values(batch, heads, width * 2, dim * 2)[:, :, 1::2, 1::2],
        values(1, heads, 1, dim).expand(shape),
        dense[:, :1, :, :1].expand(shape),
        values(dim, heads, batch, width).permute(2, 1, 3, 0),
    )
    # Offset even the contiguous output, and check guards on both sides.
    arena = values(len(planes) * 9 * size * heads * dim + 2)
    storage = arena[1:-1].view(len(planes), 9 * size, heads, dim)
    before = storage._version
    expected = arena.view(bits).cpu().clone()
    target = expected[1:-1].view(storage.shape)
    # Independent token-by-token oracle in integer space.
    inputs = torch.stack([x.view(bits).cpu() for x in planes])
    for row, length in enumerate(lengths):
        for token in range(length):
            logical, offset = divmod(token, size)
            page = pages[row][logical]
            if page != -1:
                target[:, page * size + offset] = inputs[:, row, :, token]

    assert scatter_prompt_pages(storage, planes, size, lengths, pages, backend=backend) is None
    assert storage._version > before
    assert torch.equal(arena.view(bits).cpu(), expected)
    for x, original in zip(planes, inputs):
        assert torch.equal(x.view(bits).cpu(), original)


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_all_shared_is_a_checked_noop(device, backend):
    out = torch.zeros(2, 8, 1, 4, device=device)
    x = out.new_ones((2, 1, 4, 4))
    version = out._version
    with patch("coai.ops.attn.paged_scatter.launch") as kernel:
        args = 2, (4, 3), ((-1, -1), (-1, -1))
        scatter_prompt_pages(out, (x, x), *args, backend=backend)
        with pytest.raises(ValueError):
            scatter_prompt_pages(out, (x, x.double()), *args, backend=backend)
        kernel.assert_not_called()
    assert out._version == version
    assert not out.any()


@pytest.mark.parametrize("size,lengths,pages", [
    (False, (2, 4), ((0,), (1, 2))),
    (2., (2, 4), ((0,), (1, 2))),
    (0, (2, 4), ((0,), (1, 2))),
    (-2, (2, 4), ((0,), (1, 2))),
    (3, (2, 4), ((0,), (1, 2))),
    (2**31, (2, 4), ((0,), (1, 2))),
    (2, (), ()),
    (2, (2,), ((0,),)),
    (2, None, ((0,), (1, 2))),
    (2, [2, 4], ((0,), (1, 2))),
    (2, (2, True), ((0,), (1,))),
    (2, (2, 4.), ((0,), (1, 2))),
    (2, (2, -1), ((0,), ())),
    (2, (2, 0), ((0,), ())),
    (2, (2, 5), ((0,), (1, 2, 3))),
    (2, (2, 2**31), ((0,), (1, 2))),
    (2, (2, 4), None),
    (2, (2, 4), ((0,),)),
    (2, (2, 4), ((0,), [1, 2])),
    (2, (2, 4), ((0,), (1,))),
    (2, (2, 4), ((0,), (1, 2, -1))),
    (2, (2, 4), ((0,), (1, False))),
    (2, (2, 4), ((0,), (1, -1.))),
    (2, (2, 4), ((0,), (1, -2))),
    (2, (2, 4), ((0,), (1, 4))),
    (2, (2, 4), ((0,), (1, 2**32))),
    (2, (2, 3), ((0,), (1, 0))),
    (2, (2, 3), ((0,), (1, 1))),
])
def test_bad_mapping_never_writes(size, lengths, pages):
    out = torch.zeros(2, 8, 1, 4)
    x = torch.ones(2, 1, 4, 4)
    with pytest.raises(ValueError):
        scatter_prompt_pages(out, (x, x), size, lengths, pages)
    assert not out.any()


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_reject_late_plane_or_page_before_copy(device, backend):
    out = torch.zeros(2, 8, 1, 4, device=device)
    x = out.new_ones((2, 1, 4, 4))
    alias = out.flatten()[4:36].view_as(x)
    args = 2, (2, 4), ((0,), (1, 2))
    with patch("coai.ops.attn.paged_scatter.launch") as kernel:
        for bad in (None, alias, x[:, :, :-1], x[:1], x[..., :3], x.expand(2, 2, 4, 4),
                    x.unsqueeze(0), x.double(), x.half(), x.to_sparse(), x.clone().requires_grad_(),
                    x._neg_view(), x.to("meta")):
            with pytest.raises(ValueError):
                scatter_prompt_pages(out, (x, bad), *args, backend=backend)
        for bad_planes in (None, (x,), (x,) * 3, [x, x]):
            with pytest.raises(ValueError):
                scatter_prompt_pages(out, bad_planes, *args, backend=backend)
        for last in ((1, 1), (1, 0), (1, 4)):
            with pytest.raises(ValueError):
                scatter_prompt_pages(out, (x, x), 2, (2, 4), ((0,), last), backend=backend)
        kernel.assert_not_called()
    assert not out.any()


def test_reject_invalid_arena_backend_and_oversized_inputs():
    out = torch.zeros(2, 8, 1, 4)
    x = torch.ones(2, 1, 4, 4)
    args = 2, (2, 4), ((0,), (1, 2))
    for bad in (None, out[:1], out[:, :0], out.transpose(0, 1), out.unsqueeze(0),
                out.int(), out.double(), out._neg_view(), out.clone().requires_grad_()):
        with pytest.raises(ValueError):
            scatter_prompt_pages(bad, (x, x), *args)
    for backend in ("auto", "cuda", None):
        with pytest.raises(ValueError):
            scatter_prompt_pages(out, (x, x), *args, backend=backend)
    for width in (2**30, 2**28):
        huge = x[:, :, :1].expand(2, 1, width, 4)
        with pytest.raises(ValueError):
            scatter_prompt_pages(out, (huge, huge), *args)
    assert not out.any()


def test_reject_overlapping_allocations_and_invalid_strided_extent():
    # Two wrappers around a single buffer need not share a storage pointer.
    buf = bytearray(512)
    out = torch.frombuffer(buf, dtype=torch.float32, count=64).view(2, 8, 1, 4)
    alias = torch.frombuffer(buf, dtype=torch.float32, offset=128, count=64).view(2, 1, 8, 4)
    x = torch.ones_like(alias)
    short = torch.ones(2, 1, 8, 8)[..., 1::2]
    short.untyped_storage().resize_(short.numel() * short.element_size())
    for bad in (alias, short):
        with pytest.raises(ValueError):
            scatter_prompt_pages(out, (x, bad), 2, (2, 4), ((0,), (1, 2)))
    assert not out.any()


@pytest.mark.skipif(not CUDA, reason="NVIDIA CUDA required")
def test_one_launch_on_consumer_stream_records_indirect_inputs():
    stream = torch.cuda.Stream()
    out = torch.zeros(12, 16, 2, 32, device="cuda")
    planes = tuple(out.new_full((2, 2, 7, 64), i + 1.)[..., 1::2] for i in range(12))
    stream.wait_stream(torch.cuda.current_stream())
    recorded = set()
    record = torch.Tensor.record_stream

    def track(tensor, consumer):
        assert consumer == stream
        recorded.add(tensor.untyped_storage().data_ptr())
        record(tensor, consumer)

    with torch.cuda.stream(stream), patch.object(torch.Tensor, "record_stream", track), \
            patch("coai.ops.attn.paged_scatter.launch", wraps=launch) as kernel:
        scatter_prompt_pages(out, planes, 4, (7, 3), ((2, -1), (0,)), backend="cuda")
        kernel.assert_called_once()
    assert {x.untyped_storage().data_ptr() for x in (*planes, out)} <= recorded
    del planes
    stream.synchronize()
    expected = torch.zeros_like(out)
    values = torch.arange(1, 13, device="cuda")[:, None, None, None]
    expected[:, 8:12] = values
    expected[:, :3] = values
    assert torch.equal(out, expected)


@pytest.mark.skipif(not CUDA, reason="NVIDIA CUDA required")
def test_native_rejects_graph_capture_before_launch():
    out = torch.zeros(2, 8, 1, 4, device="cuda")
    x = out.new_ones((1, 1, 4, 4))
    with patch("torch.cuda.is_current_stream_capturing", return_value=True), \
            pytest.raises(RuntimeError, match="capture"):
        scatter_prompt_pages(out, (x, x), 4, (4,), ((0,),), backend="cuda")
    assert not out.any()
