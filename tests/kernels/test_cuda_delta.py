"""Native matrix updates with ragged value tiles and branched input states."""

import pytest
import torch

from coai.kernels import cuda_delta_scan
from coai.nn.attention import KimiDeltaAttention, QwenGatedDeltaNet, delta_scan


def test_cuda_delta_never_implicitly_falls_back():
    x = torch.randn(1, 2, 3, 4)
    with pytest.raises(RuntimeError):
        cuda_delta_scan(x, x, x, x, x[..., :1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA delta recurrence")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("per_channel", [False, True])
def test_native_delta(dtype, per_channel):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires CUDA with BF16 support")
    torch.manual_seed(81)
    q, k = torch.randn(2, 2, 9, 3, 7, device="cuda").unbind(0)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(2, 9, 3, 37, device="cuda", dtype=dtype)
    g = torch.rand_like(k if per_channel else k[..., :1])
    b = torch.rand_like(k[..., :1])
    state = torch.randn(2, 3, 37, 7, device="cuda").transpose(-1, -2)
    snapshot = state.clone()
    expected, last = delta_scan(q, k, v, g, b, state)
    inputs = q, k, v, g, b
    first, memory = cuda_delta_scan(*(t[:, :8] for t in inputs), state)
    final, result = cuda_delta_scan(*(t[:, 8:] for t in inputs), memory)
    torch.testing.assert_close(state, snapshot, atol=0, rtol=0)
    torch.testing.assert_close(last, result, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(torch.cat((first, final), 1), expected.to(dtype), atol=2e-5, rtol=0.01)
    with pytest.raises(RuntimeError):
        cuda_delta_scan(q.requires_grad_(), k, v, g, b, state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA delta layer")
@pytest.mark.parametrize("kind", [KimiDeltaAttention, QwenGatedDeltaNet])
def test_cuda_layer_selection(kind):
    torch.manual_seed(93)
    net = kind(32, 4, backend="cuda").cuda().eval()
    oracle = kind(32, 4, backend="torch", chunk_size=0).cuda().eval()
    oracle.load_state_dict(net.state_dict())
    x = torch.randn(2, 13, 32, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(net(x), oracle(x), atol=1e-5, rtol=1e-5)
