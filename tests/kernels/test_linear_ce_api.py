"""Public loss dispatch for bias-free autoregressive training."""

import pytest
import torch
from torch import nn

from coai import LinearCrossEntropyLoss, linear_cross_entropy


@pytest.mark.parametrize("extra", [
    {"label_smoothing": 0.1}, {"bias": torch.zeros(7)}, {"excluded_index": 1},
    {"z_loss": 0.1}, {"softcap": 2.0},
])
def test_cuda_never_discards_objective_terms(extra):
    with pytest.raises(ValueError, match="plain bias-free"):
        linear_cross_entropy(torch.ones(3, 5), torch.ones(7, 5), torch.arange(3), backend="cuda", **extra)


def test_cuda_is_opt_in_and_does_not_silently_fall_back():
    x, w, y = torch.randn(3, 5), torch.randn(7, 5), torch.arange(3)
    with pytest.raises(RuntimeError, match="CUDA"):
        linear_cross_entropy(x, w, y, backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        LinearCrossEntropyLoss(backend="auto")
    with pytest.raises(ValueError, match="backend"):
        linear_cross_entropy(x, w, y, backend="auto")
    torch.testing.assert_close(linear_cross_entropy(x, w, y), nn.functional.cross_entropy(x @ w.T, y))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")
def test_native_causal_module_does_not_shift_between_rows():
    torch.manual_seed(44)
    head = nn.Linear(11, 33, bias=False, device="cuda")
    hidden = torch.randn(3, 9, 11, device="cuda", requires_grad=True)
    labels = torch.randint(33, (3, 9), device="cuda")
    labels[:, 2] = -100
    labels[1] = -100
    policy = LinearCrossEntropyLoss(5, 13, backend="cuda")
    result = policy.causal(hidden, head, labels)
    oracle = nn.functional.cross_entropy(head(hidden[:, :-1]).flatten(0, 1), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(result, oracle)
    args = (hidden, head.weight)
    dx, dw = torch.autograd.grad(result, args)
    expected_x, expected_w = torch.autograd.grad(oracle, args)
    torch.testing.assert_close(dx, expected_x)
    torch.testing.assert_close(dw, expected_w)
    assert dx[:, -1].count_nonzero() == dx[1].count_nonzero() == 0
