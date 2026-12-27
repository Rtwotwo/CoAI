"""Branchable request state for causal models with compressed media positions.

Qwen3-VL separates physical cache positions from multimodal coordinates.
https://arxiv.org/abs/2511.21631
Every completed prefix owns its visibility and next-coordinate tensors.
No prompt-specific data live on a shared model object.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..cache_utils import DecoderCache


@dataclass(frozen=True)
class MultimodalCache:
    """GQA tensors, physical key validity and a logical text cursor per row.

    The key mask includes padding, even after row selection. next_position
    advances only for valid tokens. Its value may be smaller than the number
    of visible slots because one image occupies a rectangular position grid.
    """

    kv: DecoderCache
    key_mask: Tensor
    next_position: Tensor

    def __post_init__(self):
        if (self.key_mask.shape != (self.kv.batch_size, self.kv.length)
                or self.key_mask.dtype != torch.bool
                or self.next_position.shape != (self.kv.batch_size,)
                or self.next_position.dtype != torch.long
                or self.next_position.device != self.key_mask.device):
            raise ValueError("Cache metadata does not match the physical decoder snapshot")

    @property
    def length(self) -> int:
        return self.kv.length

    @property
    def nbytes(self) -> int:
        """Logical KV and metadata bytes, excluding temporary attention buffers."""
        return self.kv.nbytes + sum(t.numel() * t.element_size() for t in (self.key_mask, self.next_position))

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Keep all allocations alive until work on a CUDA reader finishes.

        Call after ordering the reader behind the producer. This method
        handles lifetime only. Subclasses owning extra tensors must extend
        it, just as they extend select() for independent request branches.
        https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html
        """
        self.key_mask.record_stream(stream)
        self.next_position.record_stream(stream)
        for layer in self.kv.layers:
            for tensor in layer.values():
                tensor.record_stream(stream)

    def select(self, rows: Tensor) -> "MultimodalCache":
        """Duplicate or reorder complete requests, including their rotary cursors."""
        kv = self.kv.select(rows)
        rows = rows.to(self.key_mask.device)
        return MultimodalCache(
            kv, self.key_mask.index_select(0, rows), self.next_position.index_select(0, rows),
        )

    def extend(self, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Produce the full key mask, text suffix positions and updated cursor."""
        if (valid.ndim != 2 or valid.size(0) != self.kv.batch_size or valid.dtype != torch.bool
                or valid.device != self.key_mask.device or not valid.size(1)):
            raise ValueError("Suffix does not align with the cached batch")
        step = valid.long().cumsum(1)
        positions = (self.next_position[:, None] + step - 1).masked_fill(~valid, 1)
        return torch.cat((self.key_mask, valid), 1), positions, self.next_position + step[:, -1]
