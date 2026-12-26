"""Check FP32 rotary keys with lower precision values during mixed-precision generation.

PyTorch autocast operator and promotion rules
https://docs.pytorch.org/docs/stable/amp.html
"""

import pytest
import torch

from coai.harness import MultimodalHarness
from coai.harness.branch_benchmark import _workload
from coai.nn.attention.autoregressive import shared_prefix_attention


MODES = [("cpu", torch.bfloat16)]
if torch.cuda.is_available():
    MODES.append(("cuda", torch.float16))
    if torch.cuda.is_bf16_supported():
        MODES.append(("cuda", torch.bfloat16))


@pytest.mark.parametrize("device,dtype", MODES)
@pytest.mark.parametrize("family", ["idefics3", "qwen2_5_vl", "qwen3_vl", "gemma3", "loopvl"])
@torch.no_grad()
def test_autocast_fork_matches_ordinary_continuation(family, device, dtype):
    model, batch, ids, sizes = _workload(family, torch.device(device), 638, 23, 4, 9)
    harness = MultimodalHarness(model)
    with torch.autocast(device, dtype=dtype):
        prefix = harness.prepare(batch)
        layer = prefix.cache.kv.layers[0]
        assert layer["key"].dtype == torch.float32
        assert layer["value"].dtype == dtype
        forks = harness.fork(prefix, ids, sizes, tile_size=3)

        def check(x, y):
            # Different matrix shapes give different rounding in SDPA and
            # the FP32 tiled path. Compare relative L2 at the output dtype.
            assert x.dtype == y.dtype and x.shape == y.shape
            error = (x.float() - y.float()).norm()
            assert error <= 6 * torch.finfo(dtype).eps * y.float().norm().clamp_min(1.)

        for i, length in enumerate(sizes):
            ordinary, expected = model.decode(ids[i:i + 1, :length], prefix.cache)
            actual = forks.materialize(model, i)
            check(forks.logits[i], ordinary[0, -1])
            for got, target in zip(actual.kv.layers, expected.kv.layers, strict=True):
                for name in ("key", "value"):
                    assert torch.equal(got[name][:, :, :-length], target[name][:, :, :-length])
                    check(got[name][:, :, -length:], target[name][:, :, -length:])
            more = ids.new_tensor([[8, 11, 14]])
            check(model.decode(more, actual)[0], model.decode(more, expected)[0])
    with pytest.raises(ValueError, match="Stale"):
        forks.materialize(model, 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_private_and_shared_values_match_dense_and_reject_precision_changes(dtype):
    rng = torch.Generator().manual_seed(733)
    q = torch.randn(1, 2, 2, 5, 8, generator=rng)
    k = torch.randn(1, 2, 1, 5, 8, generator=rng)
    v = torch.randn(k.shape, generator=rng).to(dtype)
    pk = torch.randn(1, 1, 7, 8, generator=rng)
    pv = torch.randn(pk.shape, generator=rng).to(dtype)
    pm = torch.tensor([[True, False, True, True, True, True, False]])
    sm = torch.ones(1, 2, 5, dtype=torch.bool)
    kwargs = dict(prefix_mask=pm, suffix_mask=sm, tile_size=2)
    actual = shared_prefix_attention(q, k, v, pk, pv, **kwargs)
    assert actual.dtype == dtype
    for branch in range(2):
        keys = torch.cat((pk[:, :, pm[0]], k[:, branch]), dim=2).double()
        values = torch.cat((pv[:, :, pm[0]], v[:, branch]), dim=2).double()
        for i in range(5):
            stop = pm.sum().item() + i + 1
            query = q[:, branch, :, i:i+1].double()
            logits = query @ keys[:, :, :stop].transpose(-2, -1) / (8 ** 0.5)
            expected = (logits.softmax(-1) @ values[:, :, :stop]).to(dtype)
            torch.testing.assert_close(actual[:, branch, :, i:i+1], expected)
    with pytest.raises(ValueError, match="cache dtypes"):
        shared_prefix_attention(q, k, v, pk, pv.float(), **kwargs)
    with pytest.raises(ValueError, match="cache dtypes"):
        shared_prefix_attention(q, k, v, pk.half(), pv, **kwargs)
