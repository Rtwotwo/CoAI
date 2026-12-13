"""Tensor replay, importance weighting and episode-aware multi-step returns."""
# Prioritized replay reference: https://arxiv.org/abs/1511.05952

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class TransitionBatch:
    """Continuous control transitions with explicit bootstrap multipliers.

    discount already includes gamma raised to the number of collected
    rewards. Set it to zero at genuine terminals. Time limits retain the
    bootstrap from the final observation before the environment reset.
    """

    states: Tensor
    actions: Tensor
    rewards: Tensor
    next_states: Tensor
    discounts: Tensor

    def tensors(self):
        return self.states, self.actions, self.rewards, self.next_states, self.discounts

    def validate(self):
        if (self.states.ndim != 2 or not self.states.numel() or self.actions.ndim != 2
                or not self.actions.numel() or self.actions.size(0) != self.states.size(0)
                or self.next_states.shape != self.states.shape
                or self.rewards.shape != self.states.shape[:1] or self.discounts.shape != self.rewards.shape):
            raise ValueError("Use aligned observations, actions and scalar reward/discount vectors")
        for item in self.tensors():
            if (item.device != self.states.device or item.dtype != self.states.dtype
                    or not item.is_floating_point() or not item.isfinite().all()):
                raise ValueError("Replay data must use a shared finite floating dtype and device")
        if (self.actions.abs() > 1).any() or ((self.discounts < 0) | (self.discounts > 1)).any():
            raise ValueError("Expected normalized actions and discounts in [0, 1]")

    def select(self, indices):
        return TransitionBatch(*(item.index_select(0, indices) for item in self.tensors()))


def multi_step_batch(states, actions, rewards, next_states, terminated, truncated, *, steps=3, gamma=0.99):
    """Collapse one chronological stream, stopping at either episode boundary.

    A short tail at the end of the input is bootstrapped at the last supplied
    observation. The supplied next states must be pre-reset observations.
    """
    if type(steps) is not int or steps < 1 or not 0 <= gamma <= 1:
        raise ValueError("Invalid horizon or discount")
    TransitionBatch(states, actions, rewards, next_states, torch.ones_like(rewards)).validate()
    if any(t.shape != rewards.shape or t.dtype != torch.bool or t.device != states.device
           for t in (terminated, truncated)):
        raise ValueError("Provide aligned boolean terminal and truncation flags")
    active = torch.ones_like(terminated)
    total = torch.zeros_like(rewards)
    discount = torch.ones_like(rewards)
    rows = torch.arange(len(rewards), device=states.device)
    last = rows
    for offset in range(min(steps, len(rows))):
        ids = (rows + offset).clamp_max(len(rows) - 1)
        last = torch.where(active, ids, last)
        total += torch.where(active, discount * rewards[ids], 0.)
        discount = torch.where(active, discount * gamma * (~terminated[ids]), discount)
        active = active & ~(terminated[ids] | truncated[ids]) & (ids < len(rows) - 1)
    return TransitionBatch(states, actions, total, next_states[last], discount)


@dataclass(frozen=True)
class ReplaySample:
    batch: TransitionBatch
    indices: Tensor
    versions: Tensor
    weights: Tensor


class PrioritizedReplay:
    """Bounded ring buffer with proportional replay and overwrite detection.

    Sampling is with replacement. Duplicated priority updates use the maximum
    absolute temporal difference. Slots overwritten since a draw are skipped.
    Callers serialize producers and consumers. This reference uses a dense
    categorical distribution and targets moderate in-memory replay buffers.
    """

    def __init__(self, capacity, *, alpha=0.6, epsilon=1e-6):
        if (type(capacity) is not int or capacity < 1 or not 0 <= alpha <= 1
                or not 0 < epsilon < math.inf):
            raise ValueError("Invalid replay capacity or prioritization")
        self.capacity, self.alpha, self.epsilon = capacity, alpha, epsilon
        self.total = 0
        self.data = None

    def __len__(self):
        return min(self.capacity, self.total)

    @torch.no_grad()
    def append(self, batch: TransitionBatch):
        batch.validate()
        device = batch.states.device
        if self.data is None:
            self.data = TransitionBatch(*(x.new_zeros(self.capacity, *x.shape[1:]) for x in batch.tensors()))
            self.priorities = torch.ones(self.capacity, device=device)
            self.versions = torch.zeros(self.capacity, device=device, dtype=torch.long)
        pairs = list(zip(self.data.tensors(), batch.tensors()))
        if any(x.shape[1:] != y.shape[1:] or x.dtype != y.dtype or x.device != y.device for x, y in pairs):
            raise ValueError("Replay shape or device changed")
        count = batch.states.size(0)
        size = min(count, self.capacity)
        clock = torch.arange(self.total + count - size, self.total + count, device=device)
        slots = clock.remainder(self.capacity)
        maximum = self.priorities.max()
        for destination, source in pairs:
            destination.index_copy_(0, slots, source[-size:])
        self.priorities[slots] = maximum
        self.versions[slots] = clock + 1
        self.total += count

    def sample(self, size: int, *, beta=0.4, generator=None):
        if not len(self) or type(size) is not int or size < 1 or not 0 <= beta <= 1:
            raise ValueError("Cannot draw from this replay distribution")
        mass = self.priorities[:len(self)].pow(self.alpha)
        ids = torch.multinomial(mass, size, replacement=True, generator=generator)
        weights = (mass.min() / mass[ids]).pow(beta)
        return ReplaySample(self.data.select(ids), ids, self.versions[ids], weights)

    @torch.no_grad()
    def update(self, sample: ReplaySample, errors: Tensor):
        if (errors.shape != sample.indices.shape or not errors.isfinite().all()
                or errors.device != sample.indices.device):
            raise ValueError("Expected a finite residual for each sampled transition")
        live = self.versions[sample.indices] == sample.versions
        ids = sample.indices[live]
        values = errors[live].abs().float() + self.epsilon
        if not values.isfinite().all():
            raise ValueError("Priority overflow")
        self.priorities.scatter_reduce_(0, ids, values, reduce="amax", include_self=False)
        return int(live.sum())

    def state_dict(self):
        result = dict(capacity=self.capacity, alpha=self.alpha, epsilon=self.epsilon, total=self.total)
        if self.total:
            result.update(data=tuple(x.clone() for x in self.data.tensors()),
                          priorities=self.priorities.clone(), versions=self.versions.clone())
        return result

    @classmethod
    def from_state_dict(cls, state):
        buffer = cls(state["capacity"], alpha=state["alpha"], epsilon=state["epsilon"])
        total = state["total"]
        if type(total) is not int or total < 0:
            raise ValueError("Invalid replay clock")
        if total:
            buffer.append(TransitionBatch(*state["data"]))
            p, v = state["priorities"], state["versions"]
            if (len(state["data"][0]) != buffer.capacity or p.shape != buffer.priorities.shape
                    or v.shape != p.shape or not torch.isfinite(p).all() or (p <= 0).any()
                    or v.dtype != torch.long or v.max() != total or (v < 0).any()):
                raise ValueError("Invalid replay snapshot")
            buffer.priorities.copy_(p)
            buffer.versions.copy_(v)
            buffer.total = total
        return buffer
