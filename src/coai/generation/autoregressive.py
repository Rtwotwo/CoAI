"""Request-local prefill, branching and append operations for causal decoders."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..cache_utils import DecoderCache


@dataclass(frozen=True)
class DecodeState:
    """An unpadded prefix and the next-token logits conditioned on all of it.

    The cache, when present, already contains every token in the prefix.
    Keeping next-token scores here makes it possible to resume sampling or
    fork multiple independent continuations without scoring the prompt again.
    """

    tokens: Tensor
    logits: Tensor
    cache: DecoderCache | None

    def select(self, rows: Tensor) -> "DecodeState":
        """Gather, reorder or duplicate requests and their logical layer histories."""
        if rows.ndim != 1 or rows.dtype != torch.long or not rows.numel():
            raise ValueError("Expected nonempty one-dimensional long indices")
        rows = rows.to(self.tokens.device)
        return DecodeState(
            self.tokens.index_select(0, rows), self.logits.index_select(0, rows),
            None if self.cache is None else self.cache.select(rows),
        )


class AutoregressiveDecoder:
    """Run the model either incrementally or by recomputing the complete prefix.

    Both paths expose the same state and scoring contract. The uncached
    implementation is a useful independent reference when developing a
    new cache layout. The caller controls model training and evaluation mode.
    """

    def __init__(self, model, *, use_cache: bool = True):
        self.model = model
        self.use_cache = use_cache

    @torch.no_grad()
    def prefill(self, tokens: Tensor) -> DecodeState:
        """Read a nonempty rectangular batch and retain only its final scores."""
        if tokens.ndim != 2 or not tokens.numel() or tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Provide a nonempty integer [batch, time] prompt")
        if self.use_cache:
            hidden, cache = self.model.decode_hidden(tokens)
        else:
            hidden, cache = self.model.encode(tokens), None
        return DecodeState(tokens, self.model.output(hidden[:, -1]), cache)

    @torch.no_grad()
    def append(self, state: DecodeState, suffix: Tensor) -> DecodeState:
        """Advance by one or more supplied tokens without changing the prefix state."""
        if suffix.ndim != 2 or suffix.size(0) != state.tokens.size(0) or not suffix.size(1):
            raise ValueError("Suffix rows must align with the prefix batch")
        if suffix.dtype not in (torch.int32, torch.int64) or suffix.device != state.tokens.device:
            raise ValueError("Suffix must contain integer IDs on the prompt device")
        if self.use_cache != (state.cache is not None):
            raise ValueError("The state and decoder disagree on cache usage")
        tokens = torch.cat((state.tokens, suffix), dim=1)
        if not self.use_cache:
            return self.prefill(tokens)
        if state.cache.length != state.tokens.size(1):
            raise ValueError("Cached length differs from the supplied token prefix")
        hidden, snapshot = self.model.decode_hidden(suffix, state.cache)
        return DecodeState(tokens, self.model.output(hidden[:, -1]), snapshot)
