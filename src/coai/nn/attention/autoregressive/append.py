"""Append-only inference over a dynamic or paged layer cache."""

from torch import Tensor, nn

from ...cache import LayerCache
from ...functional import Backend
from ...paged import PagedLayerCache
from ..causal import CausalAttention


class AutoregressiveAttention(nn.Module):
    """Extend a single logical layer using newly projected Q, K and V rows.

    The caller owns positional rotations and the current request offset.
    Store compact KV heads before applying query grouping. A paged cache
    performs the same read directly from its block table. Additive position
    biases are built at call time and never stored as cached activations.
    """

    def __init__(self, backend: Backend = "sdpa"):
        super().__init__()
        self.read = CausalAttention(backend)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, cache: LayerCache, *,
        bias: nn.Module | None = None,
    ) -> Tensor:
        """Consume only the new suffix. Old snapshots remain reusable by siblings."""
        if any(item.ndim != 4 or not item.numel() for item in (query, key, value)):
            raise ValueError("Expected three nonempty projected suffixes")
        if key.shape[:3] != value.shape[:3] or query.shape[2:] != key.shape[2:]:
            raise ValueError("Append requires aligned new query, key and value rows")
        if query.size(0) != key.size(0) or query.size(1) % key.size(1):
            raise ValueError("Invalid batch or head grouping for cache append")
        if isinstance(cache, PagedLayerCache):
            if bias is not None:
                raise ValueError("Paged attention does not support an additive position bias")
            return cache.attend(query, key, value, query.size(1) // key.size(1))
        keys = cache.append("key", key, axis=2)
        values = cache.append("value", value, axis=2)
        mask = None if bias is None else bias(query.size(2), keys.size(2), dtype=query.dtype)
        return self.read(query, keys, values, mask=mask)
