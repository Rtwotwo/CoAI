"""Differentiable slot routing for bidirectional token encoders."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from ..layers import Activation, FeedForward


@dataclass(frozen=True)
class SlotRouting:
    """Two normalizations of the same token-slot affinity matrix.

    Both tensors have shape [batch, time, experts, slots_per_expert].
    Dispatch sums to one over valid tokens for a nonempty example. Combine
    sums to one over the two slot axes for every valid token.
    """

    dispatch: Tensor
    combine: Tensor


class SoftMoE(nn.Module):
    """Send mixtures of tokens to fixed-size expert slots.

    Each slot reads the whole sequence and each token then reads all slots.
    This operation crosses token boundaries. Use it only on bidirectional
    inputs, such as patch sequences or a complete source document. A causal
    decoder needs token-wise routing to avoid leaking future information.

    Args:
        dim: Input and output channel count.
        hidden_dim: Intermediate width of each expert.
        experts: Number of independently parameterized feed-forward networks.
        slots: Number of vectors processed per example by each expert.
        activation: Feed-forward activation or gating rule.
        temperature: Initial softmax temperature for cosine affinities.
    """

    def __init__(
        self, dim: int, hidden_dim: int, experts: int, slots: int = 1,
        activation: Activation = "swiglu", *, temperature: float = 1.0,
    ):
        super().__init__()
        if min(dim, hidden_dim, experts, slots) < 1:
            raise ValueError("All expert and slot dimensions must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        self.prototypes = nn.Parameter(torch.empty(experts, slots, dim))
        nn.init.normal_(self.prototypes, std=dim ** -0.5)
        self.log_scale = nn.Parameter(torch.tensor(-math.log(temperature)))
        self.experts = nn.ModuleList(
            FeedForward(dim, hidden_dim, activation) for _ in range(experts)
        )

    def route(self, inputs: Tensor, valid: Tensor | None = None) -> SlotRouting:
        """Compute stable weights, including exactly zero weights for empty rows."""
        if inputs.ndim != 3 or not inputs.numel() or inputs.size(2) != self.prototypes.size(2):
            raise ValueError("Expected nonempty [batch, time, dim] encoder inputs")
        if valid is None:
            valid = torch.ones(inputs.shape[:2], device=inputs.device, dtype=torch.bool)
        if valid.shape != inputs.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean [batch, time] validity mask")
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            tokens = inputs.masked_fill(~valid.unsqueeze(-1), 0).to(dtype)
            queries = normalize(tokens, dim=-1, eps=1e-6)
            slots = normalize(self.prototypes.to(dtype), dim=-1, eps=1e-6)
            logits = torch.einsum("btd,esd->btes", queries, slots)
            logits = logits * self.log_scale.to(dtype).clamp(max=math.log(100)).exp()
            padding = ~valid[:, :, None, None]
            dispatch = logits.masked_fill(padding, -torch.inf)
            # Softmax of all negative infinities is undefined. Empty examples
            # receive finite placeholder scores before the final zero mask.
            empty = ~valid.any(dim=1)[:, None, None, None]
            dispatch = dispatch.masked_fill(empty, 0).softmax(dim=1).masked_fill(padding, 0)
            combine = logits.flatten(2).softmax(-1).reshape_as(logits).masked_fill(padding, 0)
        return SlotRouting(dispatch, combine)

    def forward(
        self, inputs: Tensor, valid: Tensor | None = None, *,
        diagnostics: list[SlotRouting] | None = None,
    ) -> Tensor:
        """Apply every expert to its slots and redistribute the resulting vectors."""
        routing = self.route(inputs, valid)
        if diagnostics is not None:
            diagnostics.append(routing)
        if valid is not None:
            inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
        slots = torch.einsum("btes,btd->besd", routing.dispatch.to(inputs.dtype), inputs)
        updates = torch.stack([
            expert(slots[:, index]) for index, expert in enumerate(self.experts)
        ], dim=1)
        return torch.einsum("btes,besd->btd", routing.combine.to(updates.dtype), updates)
