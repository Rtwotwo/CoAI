"""Validate the tiled GQA reduction independently of cache construction."""

import pytest
import torch

from coai.generation import SuffixBatchConfig, plan_suffix_batches
from coai.nn.attn.autoregressive import streamed_prefix_attention


class _Reader:
    """Poison reused scratch between reads to expose stale or retained views."""

    def __init__(self, planes, capacity):
        self.planes = planes
        self.length = planes.size(-2)
        self.capacity = capacity
        self.tile = planes.new_empty(*planes.shape[:-2], capacity, planes.size(-1), dtype=torch.float32)
        self.reads = []

    def read(self, start, stop):
        assert 0 <= start < stop <= self.length and stop - start <= self.capacity
        self.reads.append((start, stop))
        self.tile.fill_(torch.nan)
        target = self.tile[..., :stop - start, :]
        target.copy_(self.planes[..., start:stop, :])
        return target.unbind(0)


@pytest.mark.parametrize("window", [None, 1, 3, 9, 27])
@pytest.mark.parametrize("capacity,chunk", [(1, 1), (3, 4), (16, 16)])
@pytest.mark.parametrize("heads", [1, 2, 6])
def test_streamed_gqa_matches_dense_double(window, capacity, chunk, heads):
    torch.manual_seed(17)
    past = torch.randn(2, 4, heads, 11, 8)
    reader = _Reader(past, 0 if window == 1 else capacity)
    query = torch.randn(4, 6, 7, 8, requires_grad=True)
    current = torch.randn(2, 4, heads, 7, 8)
    valid = torch.rand(4, 18) > 0.25
    valid[0, :10] = False
    valid[1, -2:] = False
    valid[2] = False
    valid[3] = True
    actual = streamed_prefix_attention(query, *current, valid, reader, window=window, query_tile=chunk)
    # Independent dense reference, explicitly repeating KV heads and
    # masking the probability of queries without a single visible key.
    k, v = torch.cat((past, current), -2).double().repeat_interleave(6 // heads, 2)
    distance = torch.arange(11, 18)[:, None] - torch.arange(18)
    visible = (distance >= 0) & valid[:, None, None]
    if window is not None:
        visible &= distance < window
    scores = query.double() @ k.transpose(-1, -2) / 8 ** 0.5
    scores.masked_fill_(~visible, -torch.inf)
    scores.masked_fill_(~visible.any(-1, keepdim=True), 0)
    expected = scores.softmax(-1).masked_fill(~visible, 0) @ v
    torch.testing.assert_close(actual, expected.float(), atol=2e-6, rtol=2e-6)
    assert actual[2].count_nonzero() == 0 and not actual.requires_grad
    assert bool(reader.reads) == (window != 1)
    if window is not None:
        assert all(begin >= reader.length + 1 - window for begin, _ in reader.reads)


def test_mixed_precision_reduction_and_extreme_logits():
    # Early keys have negligible mass once a much larger logit arrives.
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        query = torch.full((1, 4, 3, 8), 50., dtype=dtype)
        past = torch.full((2, 1, 1, 7, 8), -100., dtype=dtype)
        past[0, :, :, -1] = 100
        past[1, :, :, -1] = 3
        suffix = torch.zeros(1, 1, 3, 8, dtype=dtype)
        valid = torch.ones(1, 10, dtype=torch.bool)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = streamed_prefix_attention(query, suffix, suffix, valid, _Reader(past, 2))
        torch.testing.assert_close(y, torch.full_like(query, 3))


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_bad_workspace(size):
    with pytest.raises(ValueError, match="max_prefix_kv_bytes"):
        SuffixBatchConfig(max_prefix_kv_bytes=size)


def test_byte_budget_repartitions_rows_and_skips_unused_history():
    def plan(budget, history_limit=None):
        return plan_suffix_batches(
            [10, 11, 12, 13, 14, 20], [8, 9, 10, 11, 12, 20], context=32,
            config=SuffixBatchConfig(max_prefix_kv_bytes=budget),
            prefix_column_bytes=128, history_limit=history_limit,
        )

    assert plan(None).prefix_workspace_bytes is None
    assert plan(256).hits == (5,) and len(plan(256).groups) == 3
    assert all(g.prefix_tile == 1 or len(g.rows) == 1 for g in plan(256).groups)
    assert plan(256).prefix_workspace_bytes == 256
    assert plan(10000, 3).prefix_workspace_bytes == 5 * 3 * 128
    assert plan(1, 0).prefix_workspace_bytes == 0
    with pytest.raises(ValueError, match="one historical"):
        plan(127)
    with pytest.raises(ValueError, match="prefix_column_bytes"):
        plan_suffix_batches([6], [4], context=8, config=SuffixBatchConfig(max_prefix_kv_bytes=256))
    cold = plan_suffix_batches([4, 8], [0, 8], context=8, prefix_column_bytes=128,
                               config=SuffixBatchConfig(max_prefix_kv_bytes=1))
    assert cold.prefix_workspace_bytes == 0 and cold.hits == (1,)
