"""Numerical oracle for previously decoded ragged private histories.

Compare the partitioned online reduction to one independently materialized
dense product per branch. See https://arxiv.org/abs/2402.05099.
"""

import pytest
import torch

from coai.nn.attention.autoregressive import shared_prefix_attention


@pytest.mark.parametrize("window,local", [(None, False), (1, True), (5, False), (8, True)])
@pytest.mark.parametrize("tile", [1, 4, 13])
def test_incremental_ragged_softmax_and_gradients(window, local, tile):
    generator = torch.Generator().manual_seed(884)

    def leaf(*sizes):
        return torch.randn(*sizes, generator=generator, dtype=torch.float64, requires_grad=True)

    batch, branches, heads, groups, time, shared, width = 2, 3, 4, 2, 6, 11, 4
    q = leaf(batch, branches, heads, time, width)
    k, v = [leaf(batch, branches, groups, time, width) for _ in range(2)]
    pk, pv = [leaf(batch, groups, shared, width) for _ in range(2)]
    pm = torch.rand(batch, shared, generator=generator) > .4
    pm[0] = False
    sm = torch.rand(batch, branches, time, generator=generator) > .3
    sm[0, 0] = False
    sizes = (0, 2, 13, 1, 8, 19)
    private = tuple(dict(key=leaf(1, groups, n, width), value=leaf(1, groups, n, width)) for n in sizes)
    out = shared_prefix_attention(q, k, v, pk, pv, prefix_mask=pm, suffix_mask=sm,
                                  scale=.4, softcap=1.6, window=window, window_prefix=local,
                                  tile_size=tile, private=private)
    results = []
    for index, (old, size) in enumerate(zip(private, sizes, strict=True)):
        row, choice = divmod(index, branches)

        def expand(prefix, name, current):
            combined = torch.cat((prefix[row], old[name][0], current[row, choice]), 1)
            return combined.repeat_interleave(heads // groups, 0)

        key, value = expand(pk, "key", k), expand(pv, "value", v)
        scores = q[row, choice] @ key.transpose(-1, -2) * .4
        scores = 1.6 * torch.tanh(scores / 1.6)
        valid = torch.cat((pm[row], torch.ones(size, dtype=torch.bool), sm[row, choice]))
        columns = torch.arange(valid.numel())
        positions = shared + size + torch.arange(time)[:, None]
        allowed = valid & (columns <= positions)
        if window is not None:
            allowed &= (columns > positions - window) | ((columns < shared) & (not local))
        logits = scores.masked_fill(~allowed, -torch.inf)
        weights = torch.where(allowed.any(-1, keepdim=True), logits, 0.).softmax(-1)
        results.append(weights.masked_fill(~allowed, 0.) @ value)
    expected = torch.stack(results).unflatten(0, (batch, branches))
    torch.testing.assert_close(out, expected, atol=2e-12, rtol=2e-12)
    gradient = torch.randn(out.shape, dtype=out.dtype, generator=generator)
    inputs = [q, k, v, pk, pv, *(x for layer in private for x in layer.values())]
    actual_grads = torch.autograd.grad(out, inputs, gradient, materialize_grads=True)
    dense_grads = torch.autograd.grad(expected, inputs, gradient, materialize_grads=True)
    for got, wanted in zip(actual_grads, dense_grads, strict=True):
        torch.testing.assert_close(got, wanted, atol=2e-12, rtol=2e-12)


def test_bad_history_cannot_broadcast_to_another_branch():
    q = torch.zeros(1, 2, 1, 1, 4)
    pk = torch.zeros(1, 1, 3, 4)
    options = dict(prefix_mask=torch.ones(1, 3).bool(), suffix_mask=torch.ones(1, 2, 1).bool())
    row = dict(key=pk, value=pk)
    for private in ((row,), (row, {}), (row, dict(row, key=pk.half())), (row, dict(row, value=pk[:, :, :2]))):
        with pytest.raises(ValueError):
            shared_prefix_attention(q, q, q, pk, pk, private=private, **options)
