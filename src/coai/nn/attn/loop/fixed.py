"""Weight-tied attention over depth with independent per-step KV state."""
# Recurrent depth in Universal Transformers reference: https://arxiv.org/abs/1807.03819

from collections.abc import Iterator

from torch import Tensor, nn

from ...cache import LayerCache
from ...connections import HyperConnection


class LoopAttention(nn.Module):
    """Reapply one pre-normalized attention branch with tied parameters.

    The same weights process different hidden states at each depth. A
    streaming request therefore stores one independent cache per step.
    Recurrence over positions is handled separately by temporal mixers.
    """

    def __init__(self, attention: nn.Module, norm: nn.Module, steps: int = 1,
                 connection: HyperConnection | None = None):
        super().__init__()
        if steps < 1:
            raise ValueError("steps must be positive")
        self.attention, self.norm, self.steps = attention, norm, steps
        self.connection = connection

    def _scale(self, step: int, normalized: Tensor, update: Tensor) -> Tensor:
        """The fixed rule applies the entire update before the next iteration."""
        return update

    def iterations(
        self, states: Tensor, caches: list[LayerCache] | None = None, **kwargs,
    ) -> Iterator[Tensor]:
        """Yield each residual state without detaching the previous iteration.

        With multiple residual streams, read a normalized mixture and write
        the attention increment using the connection's learned write weights.
        The optional caches belong to a single stack pass at a single layer.
        """
        if caches is not None and (
            len(caches) != self.steps or len({id(item) for item in caches}) != self.steps
        ):
            raise ValueError("Provide one independent layer cache per loop step")
        for step in range(self.steps):
            if caches is not None:
                kwargs["cache"] = caches[step]
            if self.connection is None:
                normalized = self.norm(states)
                update = self.attention(normalized, **kwargs)
                states = states + self._scale(step, normalized, update)
            else:
                merged, bypass, write = self.connection(states)
                normalized = self.norm(merged)
                update = self.attention(normalized, **kwargs)
                states = bypass + write * self._scale(step, normalized, update).unsqueeze(-2)
            yield states

    def forward(self, states: Tensor, caches: list[LayerCache] | None = None, **kwargs) -> Tensor:
        """Return the final recurrent state after all residual updates."""
        final = states
        for candidate in self.iterations(states, caches, **kwargs):
            final = candidate
        return final
