"""Residual depth recurrence with one cache entry per application."""

from torch import Tensor, nn

from ..cache import LayerCache
from ..connections import HyperConnection


class LoopAttention(nn.Module):
    """Reapply one pre-normalized attention branch with tied parameters.

    Each step recomputes Q/K/V from the previous residual state. The result
    already includes the residual. This is recurrence over depth, not time.
    """

    def __init__(self, attention: nn.Module, norm: nn.Module, steps: int = 1,
                 connection: HyperConnection | None = None):
        super().__init__()
        if steps < 1:
            raise ValueError("steps must be positive")
        self.attention, self.norm, self.steps = attention, norm, steps
        self.connection = connection

    def forward(self, states: Tensor, caches: list[LayerCache] | None = None, **kwargs) -> Tensor:
        """Refine all token states without detaching intermediate gradients."""
        for step in range(self.steps):
            if caches is not None:
                kwargs["cache"] = caches[step]
            if self.connection is None:
                states = states + self.attention(self.norm(states), **kwargs)
            else:
                merged, bypass, write = self.connection(states)
                update = self.attention(self.norm(merged), **kwargs)
                states = bypass + write * update.unsqueeze(-2)
        return states
