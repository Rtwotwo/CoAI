"""Causal training reads and incremental attention over projected suffixes.

Vaswani et al., section 3.2.3. https://arxiv.org/abs/1706.03762
Paged KV storage follows the block-table idea in https://arxiv.org/abs/2309.06180.
"""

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
        self, query: Tensor, key: Tensor, value: Tensor, cache: LayerCache | None = None, *,
        bias: nn.Module | None = None, mask: Tensor | None = None,
    ) -> Tensor:
        """Read a whole sequence or append a suffix. Masks address the complete key history."""
        if mask is not None and bias is not None:
            raise ValueError("Combine custom masks and position biases before calling the operator")
        if any(item.ndim != 4 or not item.numel() for item in (query, key, value)):
            raise ValueError("Expected three nonempty projected suffixes")
        if key.shape[:3] != value.shape[:3] or query.shape[2:] != key.shape[2:]:
            raise ValueError("Append requires aligned new query, key and value rows")
        if query.size(0) != key.size(0) or query.size(1) % key.size(1):
            raise ValueError("Invalid batch or head grouping for cache append")
        if isinstance(cache, PagedLayerCache):
            if bias is not None or mask is not None:
                raise ValueError("Paged attention does not support custom masks or position bias")
            return cache.attend(query, key, value, query.size(1) // key.size(1))
        if cache is None:
            keys, values = key, value
        else:
            # Stage the pair together. A failed value append or read must
            # not leave half of a new snapshot visible to the caller.
            staged = LayerCache(cache.previous, cache.offset)
            keys = staged.append("key", key, axis=2)
            values = staged.append("value", value, axis=2)
        if bias is not None:
            mask = bias(query.size(2), keys.size(2), dtype=query.dtype)
        result = self.read(query, keys, values, mask=mask)
        if cache is not None:
            cache.current.update(staged.current)
        return result
