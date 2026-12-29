"""Plan and read shared cross-attention KV without changing row-local visibility.

Llama 3.2 Vision uses stationary projected image keys and values.
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py

CoAI packs a multiset of image occurrences into one row of storage.
An expanded view exposes that storage to every query batch item. Tile
addresses and visibility remain private to the individual item.
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.expand.html
"""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class SharedTilePlan:
    """A bounded union of image occurrences in first-appearance order.

    sources contains the flat occurrence number, destination offset and
    number of tiles for each unique occurrence. slots maps the union back
    to each row's original physical grid. A missing mapping has value -1.
    """

    width: int
    sources: tuple[tuple[int, int, int], ...]
    slots: tuple[tuple[int, ...], ...]


def plan_shared_tiles(
    identities: Sequence[bytes], counts: Sequence[Sequence[int]], tile_limit: int,
) -> SharedTilePlan | None:
    """Share only when the union fits the widest independent compact row.

    Two copies of the same image within one row are different attention
    operands. Removing a repeated copy changes the softmax denominator.
    Include its occurrence rank in the key and keep both copies when
    necessary. Matching ranks in other rows can still reuse those copies.

    Different marker orderings change physical slot IDs, so the plan stores
    no text positions or visibility decisions. Fall back to independent rows
    when sharing would increase the number of attended columns.
    """
    if type(tile_limit) is not int or tile_limit < 1:
        raise ValueError("Expected a positive tile limit")
    if sum(map(len, counts)) != len(identities):
        raise ValueError("Pass one content identity per image occurrence")
    if any(type(n) is not int or not 1 <= n <= tile_limit for row in counts for n in row):
        raise ValueError("Invalid active tile count")
    if len(counts) < 2 or not identities:
        return None
    width = max(map(sum, counts))
    sources = []
    placement = {}
    slots = []
    cursor = offset = 0
    for row in counts:
        ranks = {}
        physical = [-1] * width
        for col, size in enumerate(row):
            identity = identities[cursor]
            rank = ranks.get(identity, 0)
            ranks[identity] = rank + 1
            key = (identity, rank)
            if key not in placement:
                if offset + size > width:
                    return None
                placement[key] = offset, size
                sources.append((cursor, offset, size))
                offset += size
            start, expected = placement[key]
            if expected != size:
                raise ValueError("Inconsistent tile geometry for a shared image")
            base = col * tile_limit
            physical[start:start + size] = range(base, base + size)
            cursor += 1
        slots.append(tuple(physical))
    return SharedTilePlan(width, tuple(sources), tuple(slots))


def expand_cross_heads(tensor: Tensor, groups: int) -> Tensor:
    """Expand KV heads before broadcasting a shared batch across queries.

    A zero stride on the batch dimension means that all rows address
    exactly the same values. Repeating the heads of that view directly
    would materialize a separate K or V buffer for every query row.
    """
    if tensor.ndim != 4 or type(groups) is not int or groups < 1:
        raise ValueError("Expected [batch, heads, patches, width] and positive groups")
    if groups == 1:
        return tensor
    # An expanded leaf can request distinct per-row gradients even if the
    # underlying input storage aliases. Preserve that contract in training.
    if len(tensor) > 1 and tensor.stride(0) == 0 and not tensor.requires_grad:
        repeated = tensor[:1].repeat_interleave(groups, dim=1)
        return repeated.expand(len(tensor), -1, -1, -1)
    return tensor.repeat_interleave(groups, dim=1)
