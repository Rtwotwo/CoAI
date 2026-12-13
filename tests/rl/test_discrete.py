"""Bellman projections, action selection and gradient boundaries."""

import pytest
import torch

from coai.rl import DiscreteQNetwork, dqn_loss, project_atoms, td_target


def test_distinct_selection_rules_and_termination():
    r = torch.tensor([1., 1.])
    d = torch.tensor([0.5, 0.])
    q = torch.tensor([[2., 4., 8.], [9., 9., 9.]], requires_grad=True)
    torch.testing.assert_close(td_target(r, d, q), torch.tensor([5., 1.]))
    torch.testing.assert_close(td_target(r, d, q, next_action=torch.tensor([1, 1])), torch.tensor([3., 1.]))
    double = td_target(r, d, q, online_q=q.flip(1))
    assert not double.requires_grad
    torch.testing.assert_close(double, torch.tensor([2., 1.]))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mass_conservation_at_bins_and_boundaries(device):
    z = torch.arange(-1., 2., device=device)
    p = torch.tensor([[0.2, 0.6, 0.2]], device=device).expand(4, -1)
    r = z.new_tensor([0., 0.5, -9., 9.])
    result = project_atoms(r, z.new_tensor([1., 0., 0.9, 0.9]), p, z)
    expected = z.new_tensor([[.2, .6, .2], [0, .5, .5], [1, 0, 0], [0, 0, 1]])
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("atoms", [1, 51])
@pytest.mark.parametrize("double", [False, True])
def test_only_online_state_receives_gradient(atoms, double):
    nets = [DiscreteQNetwork(4, 3, atoms=atoms, dueling=True) for _ in range(2)]
    x = torch.randn(6, 4, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    result = dqn_loss(*nets, x, torch.arange(6) % 3, torch.randn(6), torch.rand(6), y, double=double)
    result.loss.backward()
    assert x.grad.norm() > 0 and y.grad is None
    assert all(p.grad is None for p in nets[1].parameters())
    if atoms > 1:
        torch.testing.assert_close(result.target.sum(1), torch.ones(6))
