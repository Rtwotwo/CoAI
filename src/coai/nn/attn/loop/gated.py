"""Token- and channel-dependent residual gates for tied attention."""
# Recurrent depth in Universal Transformers reference: https://arxiv.org/abs/1807.03819

import torch
from torch import Tensor, nn

from ...connections import HyperConnection
from .fixed import LoopAttention


class GatedLoopAttention(LoopAttention):
    """Learn how much of each recurrent update enters the residual stream.

    The gate sees only the normalized token at the current iteration. Its
    input projection is shared across steps, with one per-channel bias for
    each step. A zero initialization starts every path at half strength.
    """

    def __init__(self, attention: nn.Module, norm: nn.Module, steps: int,
                 connection: HyperConnection | None = None, *, dim: int):
        super().__init__(attention, norm, steps, connection)
        if dim < 1:
            raise ValueError("Gate width must be positive")
        self.gate = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.gate.weight)
        self.step_bias = nn.Parameter(torch.zeros(steps, dim))

    def _scale(self, step: int, normalized: Tensor, update: Tensor) -> Tensor:
        """Modulate every feature before writing it to the residual stream."""
        logits = self.gate(normalized) + self.step_bias[step]
        return update * logits.sigmoid().to(update.dtype)
