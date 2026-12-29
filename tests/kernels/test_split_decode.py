"""Independent checks of split-KV reduction, sparse masks and physical pages.

https://crfm.stanford.edu/2023/10/12/flashdecoding.html
https://arxiv.org/abs/1805.02867
"""

import pytest
import torch

from coai.ops.attn.attention import BlockLayout, decode_splits, grouped_causal_attention, paged_causal_attention


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_workspace_limits_and_explicit_options():
    assert decode_splits(4, 513, 32) > 1
    assert decode_splits(4, 4097, 64, window=32) == decode_splits(1024, 4097, 64) == 1
    for rows in (1, 9, 255):
        splits = decode_splits(rows, 100000, 256)
        assert 1 <= splits <= 64 and splits * rows * (256 + 2) * 4 <= 1024**2
    with pytest.raises(ValueError):
        decode_splits(1, 1, 16, window=False)
    x = torch.ones(1, 1, 3, 5)
    for bad in (0, False, 129, 3.0):
        with pytest.raises(ValueError, match="splits"):
            grouped_causal_attention(x, x, x, splits=bad, backend="cuda")
    with pytest.raises(ValueError, match="splits"):
        grouped_causal_attention(x, x, x, splits=2)
    with pytest.raises(ValueError, match="key_starts"):
        grouped_causal_attention(x, x, x, key_starts=torch.zeros(1, 3))
    with pytest.raises(ValueError, match="mean_empty"):
        grouped_causal_attention(x, x, x, mean_empty=1)


@pytest.mark.parametrize("mean_empty", [False, True])
def test_lower_bounds_intersect_sparse_selection_and_window(mean_empty):
    q = torch.ones(2, 2, 3, 1)
    k = torch.zeros(2, 1, 9, 1)
    v = torch.arange(9.).expand(2, 1, 1, -1).transpose(2, 3)
    starts = torch.tensor([[-8, 7, 9], [6, 5, 7]], dtype=torch.int32)
    layout = BlockLayout(3, ((0,), (0, 1), (0, 2)))
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[1, 6] = False
    empty = 4. if mean_empty else 0.
    # Query 6 still reaches anchor key 2 at the inclusive window edge.
    expected = torch.tensor([[(2 + 6) / 2, 7., empty], [empty, 7., 7.5]])
    actual = grouped_causal_attention(q, k, v, key_mask=valid, key_starts=starts, layout=layout,
                                      window=5, mean_empty=mean_empty)
    torch.testing.assert_close(actual, expected[:, None, :, None].expand_as(q))


def _tolerance(dtype):
    return {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width,steps,parts", [(7, 1, None), (64, 3, 7), (127, 4, 33), (256, 1, 64)])
def test_split_grouped_attention_matches_dense_fp64(dtype, width, steps, parts):
    torch.manual_seed(151)
    opts = dict(dtype=dtype, device="cuda")
    length = 1027
    q = torch.randn(2, steps, 6, width, **opts).transpose(1, 2)
    k = torch.randn(2, length, 2, width, **opts).transpose(1, 2)
    v = torch.randn_like(k)
    padding = torch.rand(2, length, device="cuda") > 0.35
    padding[0].zero_()
    lower = torch.arange(steps, device="cuda", dtype=torch.int32).expand(2, -1).clone()
    lower[0, 0] = length
    lower[1, -1] = length - 1
    padding[1, -1] = True
    options = dict(key_mask=padding, key_starts=lower, scale=0.25, window=807, softcap=4.5,
                   layout=BlockLayout.local_global(length, 53, local=3, global_blocks=2, stride=3))
    for mean in (False, True):
        expected = grouped_causal_attention(q.double(), k.double(), v.double(), **options, mean_empty=mean)
        actual = grouped_causal_attention(q, k, v, **options, mean_empty=mean, backend="cuda", splits=parts)
        tol = _tolerance(dtype)
        torch.testing.assert_close(actual, expected.to(dtype), atol=tol, rtol=tol)
        assert torch.isfinite(actual).all()


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window,parts", [(None, None), (97, 13), (1, 67)])
def test_paged_split_shared_prefix_permuted_tail_and_partial_last_page(dtype, window, parts):
    torch.manual_seed(101)
    length, size = 1039, 17
    physical = torch.randn(90, 2, 2, size, 71, dtype=dtype, device="cuda")
    page_count = (length + size - 1) // size
    pages = torch.randperm(90, device="cuda")[:page_count].repeat(2, 1)
    pages[1, -7:] = pages[1, -7:].flip(0)
    q = torch.randn(2, 4, 3, 71, dtype=dtype, device="cuda")
    before = physical.clone()
    actual = paged_causal_attention(q, physical, pages, length, backend="cuda", splits=parts, window=window)
    expected = paged_causal_attention(q.double(), physical.double(), pages, length, window=window)
    tol = _tolerance(dtype)
    torch.testing.assert_close(actual, expected.to(dtype), atol=tol, rtol=tol)
    torch.testing.assert_close(physical, before, atol=0, rtol=0)


@cuda
def test_extreme_logits_empty_partitions_and_nondefault_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.ones(1, 1, 1, 64, device="cuda")
        k = torch.full((1, 1, 2049, 64), -10000., device="cuda")
        v = torch.randn_like(k)
        k[:, :, 1] = k[:, :, -1] = 10000.
        output = grouped_causal_attention(q, k, v, backend="cuda", splits=31)
        expected = (v[:, :, 1:2] + v[:, :, -1:]) / 2
    stream.synchronize()
    torch.testing.assert_close(output, expected)
