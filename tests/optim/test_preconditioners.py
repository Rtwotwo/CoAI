"""Independent algebraic checks for layer scaling and covariance updates."""

import pytest
import torch

from coai.optim import AdaBelief, LAMB, Shampoo, Yogi
from coai.optim.matrix.shampoo import inverse_fourth_root


def test_trust_ratio_and_zero_fallback():
    p = torch.nn.Parameter(torch.tensor([3., 4.]))
    z = torch.nn.Parameter(torch.zeros(2))
    opt = LAMB([p, z], lr=0.1)
    p.grad = z.grad = torch.tensor([1., 0.])
    opt.step()
    torch.testing.assert_close(p, torch.tensor([2.5, 4.]))
    torch.testing.assert_close(z, torch.tensor([-0.1, 0.]))


@pytest.mark.parametrize("algorithm", [AdaBelief, Yogi])
def test_adaptive_second_moment(algorithm):
    p = torch.nn.Parameter(torch.ones(2))
    opt = algorithm([p], lr=0., betas=(0.5, 0.5), eps=0.01)
    mean, second = torch.zeros_like(p), torch.zeros_like(p)
    for gradient in [torch.tensor([4., 0.]), torch.tensor([-0.5, 1.])]:
        p.grad = gradient
        opt.step()
        mean = (mean + gradient) / 2
        if algorithm is AdaBelief:
            second = (second + (gradient - mean).square()) / 2 + 0.01
        else:
            g2 = gradient.square()
            second += torch.sign(g2 - second) * g2 / 2
        torch.testing.assert_close(opt.state[p]["second"], second)


def test_shampoo_tiles_and_refresh():
    p = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.double))
    optim = Shampoo([p], lr=0.25, eps=0.01, block_size=2, update_frequency=2)
    p.grad = torch.diag(torch.tensor([1., 2., 3.], dtype=p.dtype))
    optim.step()
    first = p.detach().clone()
    torch.testing.assert_close(first, -0.25 * p.grad / (p.grad.square() + 0.01).sqrt())
    optim.step()
    torch.testing.assert_close(p.detach(), first * 2)
    optim.step()
    assert (p - first * 2).norm() < first.norm()
    cov = torch.tensor([[4., 1.], [1., 2.]], dtype=p.dtype)
    root = inverse_fourth_root(cov, 0.01)
    torch.testing.assert_close(root.matrix_power(4), torch.linalg.inv(cov + 0.01 * torch.eye(2)))
