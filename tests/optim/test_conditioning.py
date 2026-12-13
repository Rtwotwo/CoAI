"""Scalar and tensor oracles for alignment and direction conditioning."""

import pytest
import torch
from torch import nn

from coai.nn.attention import AdditiveAttention
from coai.optim import CautiousAdamW, NorMuon, build_optimizer, orthogonalize


def test_alignment_matches_scalar_energy_and_handles_fully_hidden_rows():
    layer = AdditiveAttention(4, 5, 8).double()
    q = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, 6, 5, dtype=torch.double)
    v = torch.randn(2, 6, 7, dtype=torch.double)
    keep = torch.ones(2, 3, 6, dtype=torch.bool)
    keep[0, 0] = False
    keep[1, :, 3:] = False
    result, weights = layer(q, k, v, keep=keep, tile=2)
    assert result[0, 0].count_nonzero() == 0
    energy = [layer.energy((layer.query(q[1, 0]) + layer.key(x)).tanh()) for x in k[1, :3]]
    probability = torch.cat(energy).softmax(0)
    torch.testing.assert_close(weights[1, 0, :3], probability)
    torch.testing.assert_close(result[1, 0], probability @ v[1, :3])
    result.sum().backward()
    assert q.grad.isfinite().all() and not q.grad[0, 0].any()


@pytest.mark.parametrize("shape", [(3, 8), (8, 3)])
def test_row_moments_follow_original_layout(shape):
    weight = nn.Parameter(torch.zeros(shape, dtype=torch.double))
    optimizer = NorMuon([weight], lr=0.1, weight_decay=0, beta2=0.6, momentum=0.7)
    moment = square = 0
    for grad in (torch.zeros_like(weight), torch.randn_like(weight), torch.randn_like(weight)):
        before = weight.detach().clone()
        weight.grad = grad
        optimizer.step()
        moment = 0.7 * moment + 0.3 * grad
        polar = orthogonalize(moment)
        square = 0.6 * square + 0.4 * polar.square().mean(1, keepdim=True)
        torch.testing.assert_close(optimizer.state[weight]["row_square"], square)
        direction = polar / (square.sqrt() + 1e-8)
        expected = direction * (0.02 / direction.square().mean().sqrt().clamp_min(1e-12))
        torch.testing.assert_close(before - weight, expected)


def test_normuon_factory_uses_vector_fallback():
    model = nn.Linear(3, 4)
    opt = build_optimizer(model, name="normuon")
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    assert "row_square" in opt.state[model.weight]
    assert "second" in opt.state[model.bias]


def test_cautious_does_not_discard_moment_history():
    weight = nn.Parameter(torch.ones(2))
    opt = CautiousAdamW([weight], weight_decay=0, lr=0.01)
    weight.grad = torch.ones_like(weight)
    opt.step()
    before = weight.detach().clone()
    weight.grad = torch.tensor([-0.1, 1.0])
    opt.step()
    torch.testing.assert_close(before - weight, torch.tensor([0.0, 0.01 / 0.501]))
    torch.testing.assert_close(opt.state[weight]["first"], torch.tensor([0.08, 0.19]))
