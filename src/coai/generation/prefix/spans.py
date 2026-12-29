"""Contiguous storage for consecutive, independently addressable KV blocks.

The logical trie still matches parent-qualified block identities, as in
vLLM. A run of newly inserted edges shares one allocation. A fork can
end inside that run without forcing a split or moving the old branch.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
https://arxiv.org/abs/2312.07104
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .profiling import measured
from .streams import Publication, published


# Limit how much an eviction can force us to recopy. An indivisible media
# block larger than the target owns its own span and is never shortened.
_TARGET_BYTES = 16 << 20


@dataclass(eq=False)
class PackedSpan:
    """One linear path segment, independent of the decoder's backing storage.

    Each node points to this object and an ordinal. No node keeps a tensor
    view. When old leaves disappear the surviving nodes can therefore switch
    to a shorter allocation without pinning any of the discarded columns.
    """

    start: int
    planes: Tensor
    boundaries: Tensor
    ready: Publication | None = None

    def acquire(self):
        """Protect both allocations before issuing a view or trimming the span."""
        if self.ready is not None:
            stream = self.ready.reader()
            if stream is not None:
                self.planes.record_stream(stream)
                self.boundaries.record_stream(stream)

    @classmethod
    @measured("span_pack")
    def capture(cls, planes, hidden, start, stop, ends, *, kv_start=0):
        # start and stop are absolute tree coordinates. A streamed forward
        # produces only local suffix columns and never repacks its parent.
        indices = torch.tensor(ends, device=hidden.device, dtype=torch.long)
        states = hidden.index_select(0, indices)
        packed = torch.stack([plane[:, :, start - kv_start:stop - kv_start] for plane in planes])
        return cls(start, packed, states, published(packed))

    @measured("span_trim")
    def retain(self, count, stop):
        """Release a removed suffix in one copy, even after multiple evictions."""
        if not 0 < count < self.boundaries.size(0) or not 0 < stop - self.start < self.planes.size(3):
            raise RuntimeError("Invalid surviving KV span")
        self.acquire()
        planes = self.planes[:, :, :, :stop - self.start].clone(memory_format=torch.contiguous_format)
        states = self.boundaries[:count].clone(memory_format=torch.contiguous_format)
        self.planes, self.boundaries, self.ready = planes, states, published(planes)


def span_groups(blocks, offset, per_token, per_hidden, remaining):
    """Yield (first, exclusive end, payload bytes) for each affordable span.

    Stop at the first block that cannot coexist with its ancestors. Skipping
    that block and inserting later entries would break causal identity.
    """
    first = end = size = 0
    for index, block in enumerate(blocks):
        charge = (block.stop - offset) * per_token + per_hidden
        if charge > remaining:
            break
        if size and size + charge > _TARGET_BYTES:
            yield first, index, size
            first, size = index, 0
        end = index + 1
        remaining -= charge
        size += charge
        offset = block.stop
    if size:
        yield first, end, size


def issue_spans(path) -> Tensor:
    """Copy exactly the matched columns into a caller-owned dense snapshot."""
    segments = []
    end = len(path)
    while end:
        tail = path[end - 1]
        span = tail.span
        span.acquire()
        length = tail.stop - span.start
        # One lookup can stop at any logical edge, even in a span that
        # continues in another branch. Never expose that branch's suffix.
        planes = span.planes
        segments.append(planes if length == planes.size(3) else planes[:, :, :, :length])
        end -= tail.ordinal + 1
    if len(segments) == 1:
        return segments[0].clone(memory_format=torch.contiguous_format)
    return torch.cat(segments[::-1], dim=3)
