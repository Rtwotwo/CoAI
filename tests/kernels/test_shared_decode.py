"""Split-KV decode vs an independent full FP64 softmax and live model caches.

The oracle concatenates each request separately. It intentionally shares
neither the split layout nor the PyTorch tiled reduction with CUDA.
"""

from concurrent.futures import ThreadPoolExecutor
from math import sqrt

import pytest
import torch

from coai.harness.branch_decode import benchmark_branch_decode
from coai.kernels.shared_decode import _strided_storage
from coai.nn.branch_pages import BranchArena, PageHistory
from coai.nn.attention.autoregressive import shared_decode_backend, shared_prefix_attention


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="Requires CUDA and NVRTC",
)


def data(device, width, history, dtype, promoted, lengths, kv=2, heads=6):
    batch, choices = 2, 3
    torch.manual_seed(224)
    qtype = torch.float32 if promoted else dtype
    q = torch.randn(batch, choices, heads, 1, width, device=device, dtype=qtype)
    key = torch.randn(batch, choices, kv, 1, width, device=device, dtype=qtype)
    value = torch.randn_like(key, dtype=dtype)
    # Nonzero storage offsets and different K/V strides test both layouts.
    k = torch.randn(batch, history + 3, kv, width, device=device, dtype=qtype)
    v = torch.randn(batch, kv, history * 2 + 2, width, device=device, dtype=dtype)
    prefix = k[:, 2:history + 2].transpose(1, 2), v[:, :, 1:history * 2 + 1:2]
    private = None if lengths is None else tuple(
        {"key": torch.randn(1, kv, count, width, device=device, dtype=qtype),
         "value": torch.randn(1, kv, count, width, device=device, dtype=dtype)}
        for count in lengths
    )
    prefix_mask = torch.rand(batch, history, device=device) > .25
    suffix_mask = torch.tensor([[0, 1, 1], [1, 0, 1]], device=device, dtype=torch.bool)[..., None]
    prefix_mask[0] = False
    return (q, key, value, *prefix), dict(prefix_mask=prefix_mask, suffix_mask=suffix_mask, private=private)


def oracle(args, kwargs):
    query, key, value, pk, pv = [x.cpu().double() for x in args]
    heads = query.size(2)
    copies = heads // key.size(2)
    result = torch.zeros_like(query)
    limit = kwargs.get("window")
    cap = kwargs.get("softcap")
    scale = kwargs.get("scale", 1 / sqrt(query.size(-1)))
    private = kwargs["private"]
    for b in range(len(query)):
        for c in range(query.size(1)):
            earlier = private[b * query.size(1) + c] if private else None
            offset = earlier["key"].size(2) if earlier else 0
            visible = torch.cat((kwargs["prefix_mask"][b].cpu(), torch.ones(offset, dtype=torch.bool),
                                 kwargs["suffix_mask"][b, c].cpu()))
            if limit is not None:
                start = 0 if kwargs["window_prefix"] else pk.size(2)
                visible[start:max(start, len(visible) - limit)] = False
            if not visible.any():
                continue

            def collect(name, prefix, last):
                pieces = [prefix[b]]
                if earlier:
                    pieces.append(earlier[name][0].cpu().double())
                pieces.append(last[b, c])
                return torch.cat(pieces, dim=1)[:, visible].repeat_interleave(copies, dim=0)

            k = collect("key", pk, key)
            v = collect("value", pv, value)
            scores = (query[b, c] @ k.transpose(1, 2)) * scale
            if cap is not None:
                scores = (scores / cap).tanh() * cap
            result[b, c] = scores.softmax(-1) @ v
    return result.to(args[2].dtype)


def test_prefix_view_is_zero_copy_and_backend_is_scoped():
    args, kwargs = data("cpu", 13, 21, torch.float32, False, None)
    view, strides = _strided_storage(args[3])
    assert view.data_ptr() == args[3].data_ptr() and view.is_contiguous()
    assert strides == args[3].stride()[:3]
    with pytest.raises(ValueError, match="stride"):
        _strided_storage(args[3].transpose(-1, -2))
    with pytest.raises(ValueError):
        with shared_decode_backend("unknown"):
            pass
    expected = shared_prefix_attention(*args, **kwargs)
    with shared_decode_backend("cuda"):
        with pytest.raises(ValueError, match="NVIDIA"):
            shared_prefix_attention(*args, **kwargs)
        with ThreadPoolExecutor(1) as pool:
            other = pool.submit(shared_prefix_attention, *args, **kwargs).result()
        assert torch.equal(other, expected)
        with shared_decode_backend("torch"):
            assert torch.equal(shared_prefix_attention(*args, **kwargs), expected)
    assert torch.equal(shared_prefix_attention(*args, **kwargs), expected)
    with pytest.raises(ValueError, match="device"):
        benchmark_branch_decode(decode_backend="cuda")


@cuda
@pytest.mark.parametrize("dtype,promoted", [
    (torch.float32, False), (torch.float16, False), (torch.float16, True),
    (torch.bfloat16, False), (torch.bfloat16, True),
])
@pytest.mark.parametrize("width,history,lengths,window,local,cap", [
    (1, 0, None, None, False, None),
    (16, 4097, [0, 7, 127, 257, 3, 5], None, False, None),
    (31, 128, [16] * 6, 17, False, 2.),
    (64, 133, [0, 1, 3, 7, 15, 32], 5, True, None),
    (128, 63, [0] * 6, 1, True, 1.),
    (256, 130, [0, 3, 130, 0, 35, 3], 131, True, 3.),
])
def test_split_softmax_against_independent_rows(dtype, promoted, width, history, lengths, window, local, cap):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args, kwargs = data("cuda", width, history, dtype, promoted, lengths)
        kwargs.update(scale=.87 / sqrt(width), window=window, window_prefix=local, softcap=cap)
        expected = oracle(args, kwargs)
        with shared_decode_backend("cuda"):
            actual = shared_prefix_attention(*args, **kwargs)
        assert actual.dtype == dtype and torch.isfinite(actual).all()
        tolerance = {torch.float32: 4e-6, torch.float16: 1.e-3, torch.bfloat16: 8.e-3}[dtype]
        torch.testing.assert_close(actual.cpu(), expected, atol=tolerance, rtol=tolerance)


@cuda
def test_reject_autograd_and_unsupported_width():
    args, kwargs = data("cuda", 257, 1, torch.float32, False, None)
    with shared_decode_backend("cuda"):
        with pytest.raises(ValueError, match="width"):
            shared_prefix_attention(*args, **kwargs)
        args, kwargs = data("cuda", 32, 17, torch.float32, False, [1] * 6)
        kwargs["private"][1]["value"].requires_grad_()
        with pytest.raises(ValueError, match="inference"):
            shared_prefix_attention(*args, **kwargs)


@cuda
@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl", "gemma3", "loopvl", "idefics3"])
def test_compacted_cuda_steps(family):
    result = benchmark_branch_decode(
        family=family, device="cuda", requests=5, steps=4, text_length=131,
        warmup=0, repeats=1, decode_backend="cuda",
    )
    assert result["decode_backend"] == "cuda"
    assert result["active_rows"] == [5, 4, 3, 2]
    assert max(result["max_abs_error"].values()) < 3e-5
    assert result["temporary_peak_bytes"]["shared"] >= 0


@cuda
def test_rotating_schedule_uses_one_common_reference():
    report = benchmark_branch_decode(
        family="qwen2_5_vl", device="cuda", text_length=19, requests=3, steps=2,
        warmup=0, repeats=3, decode_backend="compare",
    )
    order = report["trial_order"]
    for mode in ("replicated", "tiled", "cuda"):
        assert sorted(row.index(mode) for row in order) == [0, 1, 2]
        assert len(report["timings"][mode]["milliseconds"]) == 3
    assert set(report["max_abs_error"]) == {"tiled", "cuda"}
    assert max(max(row.values()) for row in report["max_abs_error"].values()) < 3e-5


@cuda
@pytest.mark.parametrize("dtype,promoted", [
    (torch.float32, False), (torch.float16, False), (torch.float16, True),
    (torch.bfloat16, False), (torch.bfloat16, True),
])
@pytest.mark.parametrize("size,limit,local", [(3, 45, True), (16, 257, False), (7, 1, True)])
def test_direct_page_lookup_against_independent_fp64_rows(dtype, promoted, size, limit, local, monkeypatch):
    """Check ragged lengths, mixed precision and an unaligned first page."""
    from types import SimpleNamespace
    from coai.kernels import shared_decode

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    lengths = [2, 9, 73, 138, 157, 11]
    args, kwargs = data("cuda", 31, 133, dtype, promoted, lengths)
    private = kwargs["private"]
    # Store requests in reverse order. The kernel must use physical IDs,
    # not assume a prefix sum of lengths or request-major storage.
    arena = BranchArena(size, 256)
    rows = []
    with arena.update() as step:
        for saved, n in reversed(list(zip(private, lengths, strict=True))):
            old, = step.append(0, {k: v[:, :, :-1] for k, v in saved.items()}, (n - 1,), None, None)
            row, = step.append(0, {k: v[:, :, -1:] for k, v in saved.items()}, (1,),
                               [SimpleNamespace(layers=[old])], limit - 1)
            rows.append(row)
    kwargs.update(window=limit, window_prefix=local, softcap=2.)
    kwargs["private"] = tuple({k: v[:, :, max(0, v.size(2) - limit + 1):] for k, v in item.items()}
                              for item in private)
    expected = oracle(args, kwargs)
    kwargs["private"] = PageHistory(rows[::-1])

    def forbidden(*args, **kwargs):
        raise AssertionError("Paged decoding must not concatenate private histories")

    monkeypatch.setattr(shared_decode, "_private_storage", forbidden)
    monkeypatch.setattr(PageHistory, "tile", forbidden)
    with shared_decode_backend("cuda"):
        actual = shared_prefix_attention(*args, **kwargs)
    tolerance = {torch.float32: 4e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
    assert actual.dtype == dtype and torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, atol=tolerance, rtol=tolerance)
