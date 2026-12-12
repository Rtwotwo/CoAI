"""Numerical and gradient checks for channel-wise decayed memory."""

import torch

from coai.nn import wkv_scan


def test_scan_matches_explicit_per_channel_softmax_and_gradients():
    keys, values = torch.randn(2, 2, 9, 5, dtype=torch.double).unbind()
    decay = torch.rand(5, dtype=torch.double)
    bonus = torch.randn(5, dtype=torch.double)
    args = [item.requires_grad_() for item in (keys, values, decay, bonus)]
    expected = []
    for t in range(keys.size(1)):
        ages = torch.arange(t - 1, -1, -1, dtype=keys.dtype)
        past = keys[:, :t] - ages[:, None] * decay
        scores = torch.cat((past, keys[:, t:t + 1] + bonus), 1)
        expected.append((scores.softmax(1) * values[:, :t + 1]).sum(1))
    expected = torch.stack(expected, 1)
    a, prefix = wkv_scan(keys[:, :3], values[:, :3], decay, bonus)
    b, _ = wkv_scan(keys[:, 3:], values[:, 3:], decay, bonus, prefix)
    actual = torch.cat((a, b), 1)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(actual)
    for left, right in zip(torch.autograd.grad(actual, args, seed),
                           torch.autograd.grad(expected, args, seed)):
        torch.testing.assert_close(left, right)


def test_extreme_magnitudes_and_low_precision():
    keys = torch.tensor([[[12000.], [-12000.], [12000.]]], dtype=torch.float16)
    values = torch.tensor([[[2.], [5.], [4.]]], dtype=torch.float16)
    result, state = wkv_scan(keys, values, torch.zeros(1), torch.zeros(1))
    torch.testing.assert_close(result.flatten(), values.new_tensor([2., 2., 3.]))
    assert state.mean.dtype == state.log_mass.dtype == torch.float32
    assert state.log_mass.isfinite().all()
