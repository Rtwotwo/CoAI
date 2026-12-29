"""Execute a bounded suffix plan over immutable Aya Vision prefix reads.

The tree owns full histories so future turns may diverge at old image
boundaries. Returned snapshots own only the columns used during decoding.
Projected crops are shared independently of the contextual decoder path.

References for the prefix-tree and multimodal identity policies
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import dataclass
from itertools import groupby

import torch
from torch import Tensor

from ...cache_utils import DecoderCache
from ..multimodal import MultimodalCache
from .batch import _Insertion
from .profiling import phase
from .store import PrefixResult, PrefixUsage, _acquire_edges, _layer_views
from .suffix_plan import plan_suffix_batches


@dataclass(frozen=True)
class _Segment:
    """An immutable range in one unpadded request's physical timeline."""

    start: int
    stop: int
    packed: Tensor | None
    layers: tuple

    @property
    def prototype(self):
        if self.packed is not None:
            return self.packed[0]
        return self.layers[0]["key"]

    def copy(self, target, first_layer, source, count):
        """Copy a contiguous range of layer planes, including both K and V."""
        offset = source - self.start
        if self.packed is not None:
            begin = 2 * first_layer
            target.copy_(self.packed[begin:begin + target.size(0), :, :, offset:offset + count])
        else:
            selected = self.layers[first_layer:first_layer + target.size(0) // 2]
            planes = [layer[name][:, :, offset:offset + count]
                      for layer in selected for name in ("key", "value")]
            torch.stack(planes, out=target)


@dataclass(frozen=True)
class _History:
    """Pre-mutation reads, independent of later leaf removal or span trimming."""

    segments: tuple[_Segment, ...]
    owner: object
    hidden: Tensor
    length: int

    def copy_tail(self, target, first_layer=0):
        """Right-align valid columns in a possibly shorter or left-padded destination."""
        width = target.size(3)
        if not width:
            return
        oldest = max(0, self.length - width)
        for segment in self.segments:
            if segment.stop <= oldest:
                continue
            start = max(oldest, segment.start)
            count = segment.stop - start
            dest = start - self.length + width
            segment.copy(target[:, :, :, dest:dest + count], first_layer, start, count)


def _borrow(path):
    """Acquire the original allocations before the first insertion in the batch.

    A span can shrink during eviction. Retaining the mutable span object
    alone would lose a later request's keys. A tensor view of the original
    allocation stays valid even if the span is rebound to a shorter copy.
    The store lock remains held until all requests have private outputs.
    """
    if not path:
        return None
    tail = path[-1]
    segments = []
    if tail.span is None:
        _acquire_edges(path)
        start = 0
        for node in path:
            segments.append(_Segment(start, node.stop, node.packed, node.layers))
            start = node.stop
    else:
        end = len(path)
        while end:
            node = path[end - 1]
            span = node.span
            span.acquire()
            view = span.planes[:, :, :, :node.stop - span.start]
            segments.append(_Segment(span.start, node.stop, view, ()))
            end -= node.ordinal + 1
    return _History(tuple(segments), tail.owner, tail.hidden, tail.stop)


def _pack_history(histories, group, layer_count):
    """Align all retained prefixes at the final position before query zero."""
    if group.history == 0:
        return None
    sample = next(histories[i] for i in group.rows if histories[i] is not None)
    source = sample.segments[0].prototype
    packed = source.new_zeros(2 * layer_count, len(group.rows), source.size(1), group.history, source.size(3))
    lengths = []
    for row, index in enumerate(group.rows):
        history = histories[index]
        lengths.append(0 if history is None else history.length)
        if history is not None:
            history.copy_tail(packed[:, row:row + 1])
    positions = torch.tensor(lengths, dtype=torch.long, device=source.device)
    columns = torch.arange(group.history, device=source.device)
    valid = columns[None, :] >= (group.history - positions[:, None])
    kv = DecoderCache(sample.owner, group.history, len(group.rows), _layer_views(packed))
    return MultimodalCache(kv, valid, positions)


class _LiveBatch:
    """Allocate each consecutive run of equal retention lengths exactly once.

    A global layer must never hold a view into an oversized buffer containing
    discarded local keys. The caller may keep this result after eviction.
    """

    def __init__(self, config, valid):
        self.config = config
        self.valid = valid
        self.groups = []
        self.latest = None

    def _allocate(self, owner, hidden, prototype):
        if self.latest is not None:
            if self.owner is not owner:
                raise ValueError("Mixed cache owners in a single suffix batch")
            return
        self.owner = owner
        self.latest = hidden.new_empty(len(self.valid), hidden.numel())
        sizes = self.config.retained_tokens(self.valid.size(1))
        first = 0
        for size, indices in groupby(range(len(sizes)), key=sizes.__getitem__):
            count = len(tuple(indices))
            buffer = prototype.new_zeros(2 * count, len(self.valid), prototype.size(1), size, prototype.size(3))
            self.groups.append((first, buffer))
            first += count

    def hit(self, index, history):
        """Read directly from tree segments into window-sized live allocations."""
        self._allocate(history.owner, history.hidden, history.segments[0].prototype)
        self.latest[index].copy_(history.hidden)
        for first, buffer in self.groups:
            history.copy_tail(buffer[:, index:index + 1], first)

    def computed(self, index, insertion):
        """Select valid columns only, excluding query padding at the right."""
        kv = insertion.past_key_values.kv
        hidden = insertion.last_hidden_state[0, -1]
        self._allocate(kv.owner, hidden, kv.layers[0]["key"])
        self.latest[index].copy_(hidden)
        for first, buffer in self.groups:
            size = min(kv.length, buffer.size(3))
            if size:
                segment = _Segment(0, kv.length, None, kv.layers)
                segment.copy(buffer[:, index:index + 1, :, -size:], first, kv.length - size, size)

    def finish(self, model, revision):
        layers = tuple(layer for _, buffer in self.groups for layer in _layer_views(buffer))
        kv = DecoderCache(self.owner, self.valid.size(1), len(self.valid), layers)
        snapshot = MultimodalCache(kv, self.valid.clone(), self.valid.long().sum(1))
        with phase("restore"):
            cache = model.restore_prefix(snapshot, revision)
        with phase("head"):
            logits = model.lm_head(self.latest)
        return logits, cache


def _extract(result, group, local, length, matched):
    """Drop padding on both sides before publishing a row into the tree."""
    start = group.history - matched
    queries = length - matched
    stop = group.history + queries
    source = result.past_key_values
    row = slice(local, local + 1)
    layers = tuple({name: x[row, :, start:stop] for name, x in layer.items()} for layer in source.kv.layers)
    kv = DecoderCache(source.kv.owner, length, 1, layers)
    snapshot = MultimodalCache(kv, source.key_mask[row, start:stop], source.next_position[row])
    return _Insertion(snapshot, result.last_hidden_state[row, :queries], result.position_ids[row, :queries])


def _publish(store, row, count, namespace, insertion):
    """Revalidate the parent after writes by earlier rows.

    If an ancestor was evicted, there is no hidden state for reconstructing
    that ancestor from suffix queries alone. Skip publication for this row.
    A different earlier row may instead have already inserted some or all
    of the missing blocks. Never overwrite those nodes or double charge them.
    """
    parent = None
    found = 0
    for block in row.blocks:
        node = store._nodes.get((namespace, parent, block.identity))
        if node is None:
            break
        parent = node
        found += 1
    if found < count or found == len(row.blocks):
        return
    if found > count:
        old = row.blocks[count - 1].stop if count else 0
        trim = parent.stop - old
        insertion = _Insertion(insertion.past_key_values, insertion.last_hidden_state[:, trim:],
                               insertion.position_ids[:, trim:])
    store._insert(row.blocks[found:], namespace, parent, insertion)


def _group_forward(store, rows, counts, histories, group, namespace, layers):
    with phase("projection_lookup"):
        inputs = store.model.grouped_suffix_inputs(
            [rows[i] for i in group.rows], [counts[i] for i in group.rows],
            group.width, store._features, namespace,
        )
    with phase("materialize"):
        previous = _pack_history(histories, group, layers)
    with phase("decoder"):
        return store.model.prefill_suffix(inputs, previous)


def suffix_prefill(store, rows, valid, namespace, options, revision):
    """Serve hot, partial and cold rows under the existing prefix lock.

    The matching snapshot precedes all writes. A duplicate cold row counts
    as a second query, but identical crops in its group are encoded once.
    The decoder processes only suffixes, with right padding removed before
    issuing results or inserting new edges.
    """
    text = store.model.config.text_config
    lengths = tuple(row.ids.numel() for row in rows)
    paths = [store._lookup(row, namespace) for row in rows]
    counts = [len(path) for path in paths]
    matched = tuple(path[-1].stop if path else 0 for path in paths)
    plan = plan_suffix_batches(lengths, matched, context=text.max_position_embeddings, config=options)
    histories = [_borrow(path) for path in paths]
    del paths
    before = store._features.info()
    live = _LiveBatch(text, valid)
    with phase("materialize"):
        for index in plan.hits:
            live.hit(index, histories[index])
            histories[index] = None
    for group in plan.groups:
        output = _group_forward(store, rows, counts, histories, group, namespace, text.num_hidden_layers)
        for local, index in enumerate(group.rows):
            histories[index] = None
            insertion = _extract(output, group, local, lengths[index], matched[index])
            live.computed(index, insertion)
            _publish(store, rows[index], counts[index], namespace, insertion)
            del insertion
        del output
    after = store._features.info()
    images = tuple(sum(b.media_count for b in row.blocks[:count] if b.kind == "image")
                   for row, count in zip(rows, counts, strict=True))
    usage = PrefixUsage(lengths, matched, images, (0,) * len(rows),
                        after.hits - before.hits, after.misses - before.misses,
                        after.coalesced - before.coalesced)
    logits, cache = live.finish(store.model, revision)
    store._hits += len(plan.hits)
    store._misses += counts.count(0)
    store._partial += len(rows) - len(plan.hits) - counts.count(0)
    return PrefixResult(logits, cache, usage, "grouped_suffix", plan)
