"""Check indexed K/V addressing, online normalization and autograd."""

import pytest
import torch

from coai.nn.attn.cross import TileIndex, indexed_cross_attention, plan_indexed_tiles


def test_layout_keeps_separate_occurrences_when_addresses_repeat():
    plan = plan_indexed_tiles([b"a", b"b", b"c", b"a", b"b", b"b"], [[2, 1], [1, 2], [], [1, 1]], 4)
    assert plan.tiles == 4
    assert plan.sources == ((0, 0, 2), (1, 2, 1), (2, 3, 1))
    assert plan.addresses == ((0, 1, 2), (3, 0, 1), (-1, -1, -1), (2, 2, -1))
    assert plan.slots == ((0, 1, 4), (0, 4, 5), (-1, -1, -1), (0, 4, -1))


@pytest.mark.parametrize("keys,counts,limit", [
    ([], [[]], 1), ([b""], [[1]], 1), ([b"a"], [[1, 1]], 1),
    ([b"a"], [[0]], 1), ([b"a"], [[2]], 1), ([b"a"], [[1]], True),
    ([b"a", b"a"], [[1], [2]], 2),
])
def test_invalid_plan(keys, counts, limit):
    with pytest.raises(ValueError):
        plan_indexed_tiles(keys, counts, limit)


@pytest.mark.parametrize("addresses", [[], [[]], [[0], [1, 2]], [[-2]], [[3]], [[True]]])
def test_invalid_addresses(addresses):
    with pytest.raises(ValueError):
        TileIndex(addresses, tiles=3, block_size=1, device="cpu")


def _reference(q, k, v, index, route, patches):
    """Build a dense oracle with explicit row and patch indexing."""
    logical = index.ids.clamp_min(0)[..., None] * patches + torch.arange(patches, device=q.device)
    groups = q.size(1) // k.size(1)

    def lookup(bank):
        return torch.stack([bank[0, :, row.flatten()] for row in logical]).repeat_interleave(groups, 1)

    active = route & (index.ids[:, None] >= 0)
    valid = active.repeat_interleave(patches, dim=-1)[:, None]
    scores = (q @ lookup(k).transpose(-2, -1)) * q.size(-1) ** -0.5
    logits = scores.masked_fill(~valid, -torch.inf)
    weights = logits.masked_fill(~valid.any(-1, keepdim=True), 0).softmax(-1)
    return weights.masked_fill(~valid, 0) @ lookup(v)


@pytest.mark.parametrize("block", [1, 2, 3, 5])
@pytest.mark.parametrize("kv_heads,groups", [(1, 4), (2, 2), (2, 1)])
@pytest.mark.parametrize("singleton", [False, True])
def test_dense_gradient_parity(block, kv_heads, groups, singleton):
    generator = torch.Generator().manual_seed(406)
    index = TileIndex([[2, 1, 0, 1], [0, 0, 2, -1], [-1] * 4], tiles=3, block_size=block, device="cpu")
    route = torch.rand((3, 1 if singleton else 5, 4), generator=generator) > 0.25
    route[0, 0] = False
    route[1, 0] = torch.tensor([True, False, True, True])
    q = torch.randn(3, 5, kv_heads * groups, 7, generator=generator, dtype=torch.float64)
    q = q.transpose(1, 2).requires_grad_()
    k, v = (torch.randn(1, kv_heads, 9, 7, generator=generator, dtype=q.dtype, requires_grad=True)
            for _ in range(2))
    got = indexed_cross_attention(q, k, v, index, route, patches=3)
    expected = _reference(q, k, v, index, route, 3)
    torch.testing.assert_close(got, expected, atol=1e-12, rtol=1e-12)
    assert not got[2].any() and not got[0, :, 0].any()
    upstream = torch.randn(got.shape, generator=generator, dtype=q.dtype)
    for a, b in zip(torch.autograd.grad(got, (q, k, v), upstream),
                    torch.autograd.grad(expected, (q, k, v), upstream), strict=True):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)


def test_empty_first_block_before_extremely_negative_logits():
    index = TileIndex([[0, 1, 2], [-1, -1, -1]], tiles=3, block_size=1, device="cpu")
    q = torch.ones(2, 1, 1, 1, requires_grad=True)
    k = torch.tensor([[[[1e4], [-1e4], [-1e4]]]], requires_grad=True)
    v = torch.tensor([[[[100.], [2.], [8.]]]], requires_grad=True)
    route = torch.tensor([[[False, True, True]], [[True, True, True]]])
    out = indexed_cross_attention(q, k, v, index, route, patches=1)
    assert out.flatten().tolist() == [5., 0.]
    out.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q, k, v))
    assert v.grad.flatten().tolist() == [0., 0.5, 0.5]


def test_operand_and_visibility_validation():
    index = TileIndex([[0, -1]], tiles=1, block_size=1, device="cpu")
    q = torch.randn(1, 3, 2, 4)
    k = torch.randn(1, 1, 2, 4)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    for args in [(q, k, k, mask.float()), (q, k, k, mask.expand(1, 3, 2)),
                 (q, k, k, mask[:, :, :1]), (q, k, k.double(), mask),
                 (q, k[:, :, :1], k, mask), (q, k.expand(1, 2, 2, 4), k.expand(1, 2, 2, 4), mask)]:
        a, b, c, m = args
        with pytest.raises(ValueError):
            indexed_cross_attention(a, b, c, index, m, patches=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_accumulation(dtype):
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Device has no BF16 support")
    index = TileIndex([[2, 1, 0, 2], [1, 2, 1, -1]], tiles=3, block_size=2, device="cuda")
    route = torch.tensor([[[1, 0, 1, 1]], [[0, 0, 0, 0]]], device="cuda", dtype=torch.bool)
    generator = torch.Generator().manual_seed(88)
    q = torch.randn(2, 4, 5, 16, generator=generator).to("cuda", dtype=dtype)
    k, v = torch.randn(2, 1, 2, 12, 16, generator=generator).to("cuda", dtype=dtype)
    reference = _reference(q.double(), k.double(), v.double(), index, route, 4)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = indexed_cross_attention(q, k, v, index, route, patches=4)
    assert actual.dtype == dtype
    tolerance = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
    torch.testing.assert_close(actual.double(), reference, atol=tolerance, rtol=tolerance)
