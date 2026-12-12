"""Per-request decoding state. No persistent cache is attached to model weights."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class DecoderCache:
    """A prefix snapshot ordered by stack pass, layer and recurrent attention step.

    A tied block has different historical inputs at every logical depth. Sharing
    a KV entry just because two invocations share weights would be incorrect.
    This dynamic cache favors simple prefix branching over in-place allocation.
    """

    owner: object
    length: int
    batch_size: int
    layers: tuple[dict[str, Tensor], ...]

    @property
    def nbytes(self) -> int:
        """Return logical tensor bytes, excluding Python bookkeeping."""
        return sum(
            tensor.numel() * tensor.element_size()
            for layer in self.layers for tensor in layer.values()
        )

    def select(self, indices: Tensor) -> "DecoderCache":
        """Reorder or duplicate batch rows, e.g. to branch a shared prompt."""
        if indices.ndim != 1 or indices.dtype != torch.long or not indices.numel():
            raise ValueError("Expected nonempty one-dimensional long indices")
        layers = tuple(
            {name: tensor.index_select(0, indices.to(tensor.device)) for name, tensor in layer.items()}
            for layer in self.layers
        )
        return DecoderCache(self.owner, self.length, indices.numel(), layers)


class LayerCache:
    """Construct a fresh logical layer from its previous snapshot."""

    def __init__(self, previous: dict[str, Tensor], offset: int):
        self.previous = previous
        self.offset = offset
        self.current: dict[str, Tensor] = {}

    def append(self, name: str, suffix: Tensor, axis: int = 1) -> Tensor:
        """Append projected data, preserving old snapshots for independent decoding."""
        prefix = self.previous.get(name)
        if prefix is None:
            if self.offset:
                raise ValueError(f"Missing prefix for {name}")
            combined = suffix
        else:
            if prefix.size(axis) != self.offset or prefix.dtype != suffix.dtype:
                raise ValueError(f"Inconsistent prefix length or precision for {name}")
            combined = torch.cat((prefix, suffix), dim=axis)
        self.current[name] = combined
        return combined
