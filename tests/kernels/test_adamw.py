"""Fused optimizer clocks, moment restoration and independent AMSGrad maxima."""

from copy import deepcopy

import pytest
import torch

from coai.optim import AdamW


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_adamw(dtype, amsgrad):
    if not torch.cuda.is_available() or (dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()):
        pytest.skip("Requires CUDA with the tested dtype")
    torch.manual_seed(5)
    p = torch.nn.Parameter(torch.randn(37, 41, device="cuda", dtype=dtype))
    q = torch.nn.Parameter(p.detach().clone())
    left = AdamW([p], lr=0.01, amsgrad=amsgrad, backend="cuda")
    right = AdamW([q], lr=0.01, amsgrad=amsgrad)
    for i in range(9):
        if i == 4:
            saved = deepcopy(left.state_dict())
            left = AdamW([p], backend="cuda")
            left.load_state_dict(saved)
        p.grad = q.grad = None if i == 3 else torch.randn_like(q)
        version = p._version
        left.step()
        assert p._version == version + int(p.grad is not None)
        right.step()
        if i == 3:
            assert left.state[p]["step"] == 3
        for key in ("first", "second", "maximum") if amsgrad else ("first", "second"):
            torch.testing.assert_close(left.state[p][key], right.state[q][key], atol=1e-6, rtol=1e-5)
        tol = {torch.float32: 2e-6, torch.float16: 0.002, torch.bfloat16: 0.02}[dtype]
        torch.testing.assert_close(p, q, rtol=tol, atol=tol)


def test_cuda_does_not_fall_back():
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.ones_like(p)
    with pytest.raises(ValueError):
        AdamW([p], backend="cuda").step()
    torch.testing.assert_close(p, torch.ones_like(p))
