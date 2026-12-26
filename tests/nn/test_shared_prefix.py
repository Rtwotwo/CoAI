"""Compare shared-prefix attention to an explicit dense branch expansion."""

import pytest
import torch

from coai.nn.attention.autoregressive import shared_prefix_attention


def dense(query, key, value, pk, pv, pm, sm):
    batch, branches, heads, time, width = query.shape

    def duplicate(shared, local):
        joined = torch.cat((shared[:, None].expand(-1, branches, -1, -1, -1), local), 3)
        return joined.repeat_interleave(heads // local.size(2), 2).double()

    scores = query.double() @ duplicate(pk, key).transpose(-2, -1) / width**0.5
    shared = pm[:, None, None, :].expand(-1, branches, time, -1)
    private = sm[:, :, None, :] & torch.ones(time, time, device=sm.device, dtype=torch.bool).tril()
    mask = torch.cat((shared, private), -1)[:, :, None]
    scores = scores.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(-1, keepdim=True), scores, 0.)
    weights = scores.softmax(-1).masked_fill(~mask, 0.)
    return (weights @ duplicate(pv, value)).to(query.dtype)


@pytest.mark.parametrize("kv,history,tile_size", [(1, 0, 3), (2, 7, 2), (4, 4, 8), (2, 17, 1)])
def test_shared_attention_gradients_and_empty_tiles(kv, history, tile_size):
    torch.manual_seed(192)
    shapes = [(2, 3, 4, 5, 8)] + [(2, 3, kv, 5, 8)] * 2 + [(2, kv, history, 8)] * 2
    tensors = [torch.randn(s, dtype=torch.float64, requires_grad=True) for s in shapes]
    pm = torch.rand(2, history) > 0.3
    pm[0] = False
    sm = torch.rand(2, 3, 5) > 0.4
    sm[0, 0] = False
    sm[1, 0, :2] = False
    actual = shared_prefix_attention(*tensors, prefix_mask=pm, suffix_mask=sm, tile_size=tile_size)
    expected = dense(*tensors, pm, sm)
    assert not actual[0, 0].any()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    upstream = torch.randn_like(expected)
    gradients = lambda x: torch.autograd.grad(x, tensors, upstream, materialize_grads=True)
    for a, b in zip(gradients(actual), gradients(expected)):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_bfloat16_high_scores_and_invalid_geometry(device):
    torch.manual_seed(41)
    shapes = [(2, 2, 4, 4, 8)] + [(2, 2, 1, 4, 8)] * 2 + [(2, 1, 137, 8)] * 2
    tensors = [torch.randn(s, device=device, dtype=torch.bfloat16) for s in shapes]
    tensors[0].mul_(40)
    pm = torch.ones(2, 137, dtype=torch.bool, device=device)
    sm = torch.ones(2, 2, 4, dtype=torch.bool, device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual = shared_prefix_attention(*tensors, prefix_mask=pm, suffix_mask=sm)
    torch.testing.assert_close(actual, dense(*tensors, pm, sm), atol=0.01, rtol=0.01)
    with pytest.raises(ValueError, match="tile_size"):
        shared_prefix_attention(*tensors, prefix_mask=pm, suffix_mask=sm, tile_size=0)
    with pytest.raises(ValueError, match="Boolean"):
        shared_prefix_attention(*tensors, prefix_mask=pm.long(), suffix_mask=sm)
    with pytest.raises(ValueError, match="geometry"):
        shared_prefix_attention(*tensors[:4], tensors[4][:, :, :1], prefix_mask=pm, suffix_mask=sm)
