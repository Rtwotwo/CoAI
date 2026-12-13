"""GPU checks always launch actual kernels. CPU cases exercise their independent oracles."""

import pytest
import torch

from coai import kernels as ops

DEVICES = [("cpu", torch.float64)]
if torch.cuda.is_available():
    DEVICES.extend([("cuda", torch.float32), ("cuda", torch.float16)])
    if torch.cuda.is_bf16_supported():
        DEVICES.append(("cuda", torch.bfloat16))


@pytest.mark.parametrize("device,dtype", DEVICES)
@pytest.mark.parametrize("op", ["silu", "gelu_tanh", "rms", "ce", "adjacent", "split"])
def test_primitive_backward(op, device, dtype):
    torch.manual_seed(8)
    x = torch.randn(2, 3, 7, 138, dtype=dtype, device=device, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    w = torch.randn(138, dtype=dtype, device=device, requires_grad=True)
    labels = torch.randint(138, x.shape[:-1], device=device)
    labels[1, 1] = -100
    phase = torch.randn(1, 7, 47, device=device)
    seed = torch.randn_like(x)
    args = (x, y, w) if op == "rms" else (x, y) if op in ("silu", "gelu_tanh") else (x,)

    def evaluate(backend):
        if op == "ce":
            out = ops.token_cross_entropy(x, labels, reduction="none", backend=backend)
            loss = (out * seed[..., 0]).sum()
        else:
            if op == "rms":
                residual, norm = ops.fused_add_rms_norm(x, y, w, backend=backend)
                out = norm + 0.3 * residual
            elif op in ("adjacent", "split"):
                out = ops.rotary_pairs(x, phase.cos(), phase.sin(), adjacent=op == "adjacent", backend=backend)
            else:
                out = ops.gated_activation(x, y, activation=op, backend=backend)
            loss = (out * seed).sum()
        return out.detach(), torch.autograd.grad(loss, args)

    truth = evaluate("torch")
    actual = evaluate("cuda" if x.is_cuda else "torch")
    tol = {torch.float16: 0.008, torch.bfloat16: 0.065}.get(dtype, 2e-5)
    torch.testing.assert_close(actual, truth, rtol=tol, atol=tol)
    assert torch.isfinite(actual[0]).all()


@pytest.mark.parametrize("device,dtype", DEVICES)
@pytest.mark.parametrize("width", [6, 64, 136, 256])
def test_grouped_paged_sparse(device, dtype, width):
    q = torch.randn(2, 6, 7, width, dtype=dtype, device=device)
    k = torch.randn(2, 2, 23, width, dtype=dtype, device=device)
    v = torch.randn_like(k)
    valid = torch.rand(2, 23, device=device) > 0.4
    valid[1] = False
    layout = ops.BlockLayout.local_global(23, 4, local=1, stride=3)
    pages = torch.tensor([[4, 2, 0], [1, 2, 3]], device=device)
    storage = torch.randn(5, 2, 2, 8, width, dtype=dtype, device=device)
    storage[0, :, :, -1] = torch.nan
    for fn in (
        lambda mode: ops.grouped_causal_attention(q, k, v, backend=mode, softcap=1.3, scale=0.15,
                                                  layout=layout, key_mask=valid, window=15),
        lambda mode: ops.paged_causal_attention(q, storage, pages, 23, backend=mode, window=11),
    ):
        expected = fn("torch")
        actual = fn("cuda" if q.is_cuda else "torch")
        tol = {torch.float16: 0.002, torch.bfloat16: 0.015}.get(dtype, 2e-5)
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        assert torch.isfinite(actual).all()


def test_constraints_and_causality():
    q = torch.randn(1, 4, 13, 8, requires_grad=True)
    k = torch.randn(1, 1, 13, 8, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    layout = ops.BlockLayout(4, ((), (0,), (1, 2), (3,)))
    result = ops.grouped_causal_attention(q, k, v, layout=layout)
    assert not result[:, :, :4].count_nonzero()
    result[:, :, 8].sum().backward()
    assert not v.grad[:, :, :4].count_nonzero() and not k.grad[:, :, 9:].count_nonzero()
    with pytest.raises(ValueError):
        ops.BlockLayout(3, ((1,),))
    with pytest.raises(ValueError):
        ops.token_cross_entropy(torch.zeros(2, 4), torch.tensor([4, 0]))
    with pytest.raises(RuntimeError):
        ops.gated_activation(q, q, backend="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream contract")
def test_side_stream_and_zero_targets():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(4, 4099, device="cuda", requires_grad=True)
        loss = ops.token_cross_entropy(x, torch.full((4,), -100, device=x.device), backend="cuda")
        loss.backward()
    stream.synchronize()
    assert not loss.item() and not x.grad.count_nonzero()
