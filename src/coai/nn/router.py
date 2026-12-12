"""Grouped token-choice routing and explicit expert load diagnostics."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RouterConfig:
    """Control expert selection independently from expert network dimensions.

    Group selection retains the groups with the largest sum of top scores.
    Correction biases affect selection only; output weights are always based
    on uncorrected scores. A zero update rate disables persistent biases.
    """

    scoring: Literal["softmax", "sigmoid"] = "softmax"
    groups: int = 1
    selected_groups: int = 1
    group_topk: int = 1
    scale: float = 1.0
    bias_rate: float = 0.0
    normalize: bool = True

    def validate(self, experts: int, active: int) -> None:
        """Reject configurations that could select a masked-out expert."""
        if self.scoring not in ("softmax", "sigmoid") or self.scale <= 0 or self.bias_rate < 0:
            raise ValueError("Invalid scoring rule, weight multiplier or bias rate")
        if not 1 <= self.selected_groups <= self.groups or experts % self.groups:
            raise ValueError("Expert groups must be nonempty and evenly sized")
        group_size = experts // self.groups
        if not 1 <= self.group_topk <= group_size:
            raise ValueError("Too many scores requested per group")
        if not 1 <= active <= group_size * self.selected_groups:
            raise ValueError("Selected groups do not contain enough experts")


@dataclass(frozen=True)
class Routing:
    """Sparse assignments plus scalar losses for one router invocation."""

    indices: Tensor
    weights: Tensor
    counts: Tensor
    balance_loss: Tensor
    z_loss: Tensor

    @property
    def utilization(self) -> Tensor:
        """Fraction of experts that received at least one token."""
        return self.counts.gt(0).float().mean()


class TopKRouter(nn.Linear):
    """Compute sparse assignments with FP32 scores and optional group pruning."""

    def __init__(self, dim: int, experts: int, active: int, config: RouterConfig = RouterConfig()):
        config.validate(experts, active)
        super().__init__(dim, experts, bias=False)
        self.config, self.active = config, active
        self.register_buffer(
            "correction", torch.zeros(experts), persistent=config.bias_rate > 0
        )

    def _restrict_groups(self, selection: Tensor) -> Tensor:
        """Retain all experts within chosen groups before final token-level top-k."""
        config = self.config
        if config.selected_groups == config.groups:
            return selection
        grouped = selection.unflatten(-1, (config.groups, -1))
        strength = grouped.topk(config.group_topk, dim=-1).values.sum(-1)
        winners = strength.topk(config.selected_groups, dim=-1).indices
        keep = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, winners, True)
        return grouped.masked_fill(~keep.unsqueeze(-1), -torch.inf).flatten(1)

    def forward(self, tokens: Tensor) -> Routing:
        """Route [tokens, dim] rows and return unaggregated routing statistics."""
        if tokens.ndim != 2 or tokens.size(0) == 0:
            raise ValueError("Expected a nonempty matrix of tokens")
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            logits = nn.functional.linear(tokens.float(), self.weight.float())
        if self.config.scoring == "softmax":
            probabilities = logits.softmax(-1)
        else:
            probabilities = logits.sigmoid()
        selection = self._restrict_groups(probabilities + self.correction.float())
        indices = selection.topk(self.active, dim=-1).indices
        weights = probabilities.gather(1, indices)
        if self.active > 1 and self.config.normalize:
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        # Normalizing a single selected weight would erase its router gradient.
        counts = torch.bincount(indices.flatten(), minlength=self.out_features)
        frequency = counts.float() / indices.numel()
        mass = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-20)
        balance = self.out_features * torch.dot(frequency, mass.mean(0))
        z_loss = logits.logsumexp(dim=-1).square().mean()
        return Routing(indices, weights * self.config.scale, counts, balance, z_loss)

    @torch.no_grad()
    def update_bias(self, counts: Tensor) -> None:
        """Apply one loss-free load correction after an optimizer step.

        Pass counts summed over microbatches and participating ranks. Explicit
        updates keep generation and activation recomputation side-effect free.
        """
        if counts.shape != self.correction.shape or (counts < 0).any():
            raise ValueError("Provide one nonnegative count per expert")
        counts = counts.to(self.correction.device, dtype=torch.float32)
        delta = (counts.mean() - counts).sign()
        self.correction.add_(delta - delta.mean(), alpha=self.config.bias_rate)
