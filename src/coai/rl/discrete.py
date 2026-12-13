"""Action-value learning from single-step TD to distributional Double DQN.

Discounts are supplied per transition. Use zero for genuine termination and
gamma raised to the number of steps for a bootstrapped trajectory segment.
A truncated episode can therefore retain its final observation's value.
"""
# DQN reference: https://arxiv.org/abs/1312.5602
# Double DQN reference: https://arxiv.org/abs/1509.06461
# Dueling reference: https://arxiv.org/abs/1511.06581

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _actions(actions: Tensor, batch: int, count: int) -> Tensor:
    if actions.shape != (batch,) or actions.dtype != torch.long:
        raise ValueError("Expected one int64 action per transition")
    if ((actions < 0) | (actions >= count)).any():
        raise ValueError("Action outside the discrete action set")
    return actions


def _transitions(reward: Tensor, discount: Tensor, batch: int) -> None:
    if batch < 1 or reward.shape != (batch,) or discount.shape != reward.shape:
        raise ValueError("Expected one reward and discount per transition")
    if not reward.isfinite().all() or not ((discount >= 0) & (discount <= 1)).all():
        raise ValueError("Expected finite rewards and discounts in [0, 1]")


@torch.no_grad()
def td_target(
    reward: Tensor, discount: Tensor, target_q: Tensor, *,
    next_action: Tensor | None = None, online_q: Tensor | None = None,
) -> Tensor:
    """Compute SARSA, greedy Q-learning or Double DQN Bellman targets.

    Pass a sampled next action for SARSA. For Double DQN, the online
    estimator chooses the action and the target estimator prices it.
    """
    if target_q.ndim != 2 or not target_q.numel():
        raise ValueError("Expected [batch, actions] target values")
    _transitions(reward, discount, target_q.size(0))
    if online_q is not None:
        if next_action is not None or online_q.shape != target_q.shape:
            raise ValueError("Choose one action selection rule with compatible dimensions")
        next_action = online_q.argmax(-1)
    if next_action is None:
        next_action = target_q.argmax(-1)
    indices = _actions(next_action, *target_q.shape)
    values = target_q.gather(1, indices[:, None]).squeeze(1)
    return reward + torch.where(discount == 0, 0.0, discount * values)


@torch.no_grad()
def project_atoms(reward: Tensor, discount: Tensor, probability: Tensor, support: Tensor) -> Tensor:
    """Project a categorical Bellman update onto a fixed, uniform atom grid.

    The two weights are complementary fractions relative to the lower bin.
    Exact integer locations, including saturated boundary atoms, retain all
    their mass even when both destination indices coincide.
    """
    if support.ndim != 1 or support.numel() < 2 or not support.is_floating_point():
        raise ValueError("Provide at least two floating-point support atoms")
    n = support.numel()
    if probability.ndim != 2 or probability.size(-1) != n or not probability.is_floating_point():
        raise ValueError("Expected [batch, atoms] probabilities")
    _transitions(reward, discount, probability.size(0))
    z = support.double() if support.dtype == torch.float64 else support.float()
    spacing = (z[-1] - z[0]) / (n - 1)
    if not z.isfinite().all() or not (z.diff() > 0).all() or not torch.allclose(
        z, torch.linspace(z[0], z[-1], n, device=z.device, dtype=z.dtype), atol=1e-6,
    ):
        raise ValueError("Support must increase uniformly")
    mass = probability.to(z.dtype)
    if (mass < 0).any() or not torch.allclose(mass.sum(1), torch.ones_like(mass[:, 0]), atol=1e-4):
        raise ValueError("Invalid categorical distribution")
    points = reward[:, None].to(z) + discount[:, None].to(z) * z
    position = ((points - z[0]) / spacing).clamp(0, n - 1)
    low = position.floor().long()
    high = (low + 1).clamp_max(n - 1)
    fraction = position - low
    result = torch.zeros_like(mass)
    result.scatter_add_(1, low, mass * (1 - fraction))
    result.scatter_add_(1, high, mass * fraction)
    return result


class DiscreteQNetwork(nn.Module):
    """Vector-state action values with optional dueling and categorical heads.

    One output per action denotes a scalar estimate. With two or more atoms
    the network emits a distribution of returns for each action. The dueling
    decomposition centers advantages over actions independently at each atom.
    """

    def __init__(
        self, inputs: int, actions: int, hidden: int = 128, *, dueling: bool = False,
        atoms: int = 1, vmin: float = -10.0, vmax: float = 10.0,
    ):
        super().__init__()
        if min(inputs, actions, hidden, atoms) < 1 or not -float("inf") < vmin < vmax < float("inf"):
            raise ValueError("Invalid network dimensions or bounds")
        self.actions, self.atoms = actions, atoms
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.advantage = nn.Linear(hidden, actions * atoms)
        self.value = nn.Linear(hidden, atoms) if dueling else None
        self.register_buffer("support", torch.linspace(vmin, vmax, atoms) if atoms > 1 else None)

    def logits(self, observations: Tensor) -> Tensor:
        if observations.ndim != 2:
            raise ValueError("Pass one feature vector per observation")
        h = self.encoder(observations)
        scores = self.advantage(h).view(-1, self.actions, self.atoms)
        if self.value is not None:
            scores = self.value(h)[:, None] + (scores - scores.mean(dim=1, keepdim=True))
        return scores

    def forward(self, observations: Tensor) -> Tensor:
        scores = self.logits(observations)
        if self.atoms == 1:
            return scores.squeeze(-1)
        return (scores.softmax(-1) * self.support).sum(-1)


@dataclass(frozen=True)
class ValueUpdate:
    """Per-sample losses and detached targets for replay and diagnostics."""

    loss: Tensor
    per_sample: Tensor
    target: Tensor
    next_action: Tensor


def dqn_loss(
    online: DiscreteQNetwork, target: DiscreteQNetwork, observations: Tensor, actions: Tensor,
    rewards: Tensor, discounts: Tensor, successors: Tensor, *, double: bool = True,
    weights: Tensor | None = None,
) -> ValueUpdate:
    """Compute Huber regression or categorical cross entropy on a replay batch."""
    batch = observations.size(0)
    _transitions(rewards, discounts, batch)
    if online.actions != target.actions or online.atoms != target.atoms or observations.shape != successors.shape:
        raise ValueError("Incompatible target network or successor batch")
    if online.atoms > 1 and not torch.equal(online.support, target.support):
        raise ValueError("Both networks must share the same support")
    if weights is not None and (weights.shape != (batch,) or not weights.isfinite().all() or (weights < 0).any()):
        raise ValueError("Invalid importance weights")
    rows = torch.arange(batch, device=observations.device)
    selected = online.logits(observations)[rows, _actions(actions, batch, online.actions)]
    with torch.no_grad():
        future = target.logits(successors)
        if double:
            scores = online(successors)
        elif online.atoms == 1:
            scores = future.squeeze(-1)
        else:
            scores = (future.softmax(-1) * target.support).sum(-1)
        greedy = scores.argmax(-1)
        if online.atoms == 1:
            label = td_target(rewards, discounts, future.squeeze(-1), next_action=greedy)
        else:
            dist = future[rows, greedy]
            dist = dist.float() if dist.element_size() < 4 else dist
            label = project_atoms(rewards, discounts, dist.softmax(-1), online.support)
    if online.atoms == 1:
        losses = F.smooth_l1_loss(selected.squeeze(1), label, reduction="none")
    else:
        losses = -(label * selected.to(label.dtype).log_softmax(-1)).sum(-1)
    objective = losses if weights is None else weights.detach() * losses
    return ValueUpdate(objective.mean(), losses, label, greedy)
