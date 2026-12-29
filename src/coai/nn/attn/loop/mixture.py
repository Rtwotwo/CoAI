"""Differentiable mixtures of intermediate recurrent attention outputs."""
# Local depth mixture over recurrent layers. Related work at https://arxiv.org/abs/1807.03819

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...connections import HyperConnection
from .fixed import LoopAttention


class MixtureLoopAttention(LoopAttention):
    """Distribute unit probability mass over the states of a tied block.

    At step i, assign a learned fraction of the remaining mass to that
    state. The last step receives the full remainder. All iterations run
    for all tokens so a later append always finds a complete cache. The
    learned weights change the output, not the computation budget.
    """

    def __init__(self, attention: nn.Module, norm: nn.Module, steps: int,
                 connection: HyperConnection | None = None, *, dim: int):
        super().__init__(attention, norm, steps, connection)
        if dim < 1 or steps < 2:
            raise ValueError("A depth mixture requires positive width and at least two steps")
        self.readout = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        # At initialization the remaining n candidates each get 1/n of
        # the remaining mass. The final candidate has no trainable bias.
        self.step_bias = nn.Parameter(-torch.arange(steps - 1, 0, -1, dtype=torch.float32).log())

    def forward(
        self, states: Tensor, caches: list[LayerCache] | None = None, *,
        depth_weights: list[Tensor] | None = None, **kwargs,
    ) -> Tensor:
        """Accumulate a convex combination and optionally expose [B, T, 1] weights."""
        dtype = torch.float64 if states.dtype == torch.float64 else torch.float32
        mass = states.new_ones((*states.shape[:2], 1), dtype=dtype)
        result = torch.zeros_like(states, dtype=dtype)
        for index, candidate in enumerate(self.iterations(states, caches, **kwargs)):
            if index == self.steps - 1:
                assigned = mass
            else:
                summary = candidate if self.connection is None else candidate.mean(-2)
                score = self.readout(self.norm(summary)).to(dtype) + self.step_bias[index]
                assigned = mass * score.sigmoid()
                mass = mass - assigned
            if depth_weights is not None:
                depth_weights.append(assigned)
            factor = assigned if self.connection is None else assigned.unsqueeze(-2)
            result = result + candidate.to(dtype) * factor
        return result.to(states.dtype)
