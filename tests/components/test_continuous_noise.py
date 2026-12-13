"""Analytic score, preconditioning and deterministic solver checks."""

import torch
import pytest

from coai.components.diffusion import (
    annealed_langevin, edm_denoise, edm_loss, edm_sample, karras_grid, score_matching_loss,
)


def test_conditional_score_residual():
    x = torch.randn(3, 2, 5)
    s = torch.tensor([0.05, 0.3, 1.0])
    loss = score_matching_loss(lambda y, s: (x - y) / s[:, None, None].square(), x, s)
    assert loss < 1e-9
    with pytest.raises(ValueError):
        annealed_langevin(lambda x, t: x, x, s)


def test_langevin_scale_matches_one_seeded_transition():
    x = torch.randn(4, 7)
    expected = x * 0.98 + 0.2 * torch.randn(x.shape, generator=torch.Generator().manual_seed(7))
    y = annealed_langevin(lambda y, _: -y, x, torch.ones(1), steps=1,
                          step_size=0.04, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_edm_preconditioning_and_backward(device):
    x = torch.randn(4, 2, 3, 3, device=device, dtype=torch.float64)
    scale = torch.linspace(0.1, 1, 4, dtype=x.dtype, device=device)
    factor = torch.tensor(0., device=device, dtype=x.dtype, requires_grad=True)

    def residual(y, t):
        torch.testing.assert_close(t, scale.log() / 4)
        return y * factor

    clean = edm_denoise(residual, x, scale)
    torch.testing.assert_close(clean, x / (1 + 4 * scale[:, None, None, None].square()))
    edm_loss(residual, x, scale, noise=torch.zeros_like(x)).backward()
    assert factor.grad.isfinite() and factor.grad.abs() > 0


@pytest.mark.parametrize("solver,calls", [("euler", 5), ("heun", 9)])
def test_solver_never_calls_at_zero(solver, calls):
    sigmas = karras_grid(5, minimum=0.1, maximum=2, dtype=torch.double)
    x = torch.randn(3, 4, dtype=torch.double)
    seen = []

    def denoise(y, sigma):
        seen.append(sigma[0].item())
        return y / (1 + sigma[:, None])

    result = edm_sample(denoise, x, sigmas, solver=solver)
    torch.testing.assert_close(result, x / 3)
    assert len(seen) == calls and min(seen) > 0
