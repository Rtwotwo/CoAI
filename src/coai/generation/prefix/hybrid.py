"""Demand-driven checkpoint placement for recurrent multimodal prefixes.

Related serving policies and their memory trade-offs
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
https://arxiv.org/abs/2312.07104

This implementation separates logical matches from *restorable* states.
A token prefix can be present in the trie without a saved convolution
window and recurrent matrix at its endpoint. It then needs replay before
a new branch may resume. Physical snapshots are immutable. In particular,
a branch discovered later cannot change an earlier request's K/V through
a different low-precision chunking of the same tokens.
"""

from dataclasses import dataclass, field, replace
from typing import Iterable, Iterator, Literal

from .plan import PrefixBlock, PrefixRow


HybridPolicy = Literal["all", "adaptive", "media", "terminal", "bounded", "budgeted"]


@dataclass(frozen=True)
class HybridCacheInfo:
    """Retained tensor payloads and cumulative work since construction.

    The three byte counts partition the prefix budget, excluding projected
    features, temporary tensors, Python objects and issued request handles.
    A promotion stores a newly observed branch point. Replayed tokens are
    the logical shared blocks after the deepest usable state, counted even
    if storage pressure prevents the new checkpoint from being retained.

    Written and restored recurrent bytes count one logical copy for each
    published edge and one for each nonempty matched row. They exclude
    internal decoder operations, assembling a padded batch and allocator
    overhead. Relaxed rows required a wider schedule to fit their terminal
    state. Unretained rows ran to completion after a failed reservation.

    attention_bytes counts unique resident tensor payloads. With optional
    page sharing, adding shared_attention_bytes reconstructs the cost of
    storing independent physical edges. Comparisons, nonidentical pairs,
    newly allocated and reused page bytes are lifetime counters.
    """

    checkpoints: int
    attention_bytes: int
    recurrent_bytes: int
    hidden_bytes: int
    promotions: int
    replayed_tokens: int
    decoder_calls: int
    written_recurrent_bytes: int = 0
    restored_recurrent_bytes: int = 0
    relaxed_rows: int = 0
    unretained_rows: int = 0
    shared_attention_bytes: int = 0
    attention_pages: int = 0
    page_references: int = 0
    compared_pages: int = 0
    mismatched_pages: int = 0
    allocated_page_bytes: int = 0
    reused_page_bytes: int = 0


@dataclass(eq=False)
class _Route:
    """One namespace-local logical prefix with an optional physical endpoint."""

    parent: "_Route | None" = None
    identity: bytes | None = None
    children: dict[bytes, "_Route"] = field(default_factory=dict)
    snapshot: object | None = None


class CheckpointIndex:
    """Index immutable physical edges by all of their logical block keys.

    Physical parents need not be the closest logical ancestor. For example,
    saving ABCD, discovering AB through ABE, then matching ABCD again must
    restore the original ABCD in one piece. The second pass never splices
    its recomputed AB into a previously stored history. Only newly created
    descendants reference the promoted endpoint. Optional page sharing
    can reuse identical bytes without changing the checkpoint ancestry.

    The owning cache serializes these methods under its request lock.
    Neither input tokens nor image tensors are retained here.
    """

    def __init__(self):
        self._roots: dict[str, _Route] = {}
        self._endpoints: dict[object, _Route] = {}

    def register(self, node, identities: tuple[bytes, ...]) -> None:
        """Extend an existing physical parent or start at the namespace root."""
        if not identities:
            raise ValueError("A checkpoint edge must contain at least one block")
        if node.parent is None:
            route = self._roots.setdefault(node.key[0], _Route())
        else:
            route = self._endpoints[node.parent]
        for identity in identities:
            child = route.children.get(identity)
            if child is None:
                child = _Route(route, identity)
                route.children[identity] = child
            route = child
        if route.snapshot is not None:
            raise RuntimeError("A live prefix already has a checkpoint")
        route.snapshot = node
        self._endpoints[node] = route

    def discard(self, node) -> None:
        """Prune orphaned routing information without deleting live descendants."""
        route = self._endpoints.pop(node)
        route.snapshot = None
        while not route.children and route.snapshot is None:
            parent = route.parent
            if parent is None:
                del self._roots[node.key[0]]
                return
            del parent.children[route.identity]
            route = parent

    def lookup(self, namespace: str, blocks: tuple[PrefixBlock, ...]):
        """Return a private physical path, usable block count and common length."""
        current = self._roots.get(namespace)
        tail = None
        usable = common = 0
        if current is not None:
            for block in blocks:
                current = current.children.get(block.identity)
                if current is None:
                    break
                common += 1
                if current.snapshot is not None:
                    tail = current.snapshot
                    usable = common
        nodes = []
        while tail is not None:
            nodes.append(tail)
            tail = tail.parent
        nodes.reverse()
        return nodes, usable, common


def checkpoint_ends(
    blocks: tuple[PrefixBlock, ...], usable: int, common: int, policy: HybridPolicy,
) -> Iterator[int]:
    """Yield end-exclusive logical block indices that need new snapshots."""
    end = len(blocks)
    if policy == "adaptive":
        if usable < common < end:
            yield common
    elif policy == "media":
        for index in range(usable, end - 1):
            if blocks[index].kind != "text":
                yield index + 1
    elif policy == "all":
        yield from range(usable + 1, end)
    elif policy != "terminal":
        raise ValueError("Unknown hybrid checkpoint policy")
    if usable < end:
        yield end


def split_prefill(
    row: PrefixRow, first: int, end: int, max_tokens: int | None,
) -> Iterable[PrefixRow]:
    """Pack whole logical blocks into bounded forward calls.

    All indices given to the decoder are relative to each temporary suffix.
    The lookup identities stay unchanged. A complete image or video can
    exceed the soft limit and is then processed alone. Splitting it inside
    the encoder would change the visual representation and rotary cursor.
    """
    while first < end:
        start = row.blocks[first - 1].stop if first else 0
        stop = first + 1
        if max_tokens is None:
            stop = end
        else:
            while stop < end and row.blocks[stop].stop - start <= max_tokens:
                stop += 1
        chunks = tuple(replace(block, stop=block.stop - start) for block in row.blocks[first:stop])
        yield PrefixRow(row.ids[start:row.blocks[stop - 1].stop], chunks)
        first = stop
