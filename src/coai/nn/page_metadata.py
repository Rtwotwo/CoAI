"""Immutable device metadata for multistep private KV decoding.

The block sharing model follows PagedAttention (Kwon et al.)
https://arxiv.org/abs/2309.06180
For request reordering and page indices, see vLLM and FlashInfer
https://docs.vllm.ai/en/latest/api/vllm/v1/worker/gpu/block_table/
https://docs.flashinfer.ai/tutorials/kv_layout.html

CoAI retains a single int32 matrix per branch batch. Each request row
contains one variable-width segment per logical layer. A segment starts
with the offset of its first live token and the retained length, followed
by physical page IDs. Different local and global layers therefore pay
different storage costs. Metadata never owns a KV page or a parent batch.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from time import perf_counter_ns

import torch
from torch import Tensor


_PROFILE = ContextVar("coai_page_profile", default=None)
_FIELDS = 6
_PHASES = ("encode", "transfer", "patch", "select", "attention", "append")


@contextmanager
def profile_page_tables():
    """Measure isolated operations for diagnosis, outside latency trials.

    Each region synchronizes the current CUDA stream at both boundaries.
    Times include host execution and dispatch. Nested encoding and copying
    are subtracted from attention. The transfer count is the number of
    metadata payloads, including the host equivalents on CPU. It excludes
    token IDs, fresh KV scatter slots and application-owned tensors.
    """
    report = dict(milliseconds=dict.fromkeys(_PHASES, 0.), encoded_bytes=0,
                  transfers=0, reused_ids=0, encoded_ids=0)
    token = _PROFILE.set(report)
    try:
        yield report
    finally:
        _PROFILE.reset(token)


@contextmanager
def _measure(report, name, device):
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    times = report["milliseconds"]
    if stream is not None:
        stream.synchronize()
    before = sum(times.values())
    start = perf_counter_ns()
    try:
        yield
    finally:
        if stream is not None:
            stream.synchronize()
        elapsed = (perf_counter_ns() - start) * 1e-6
        nested = sum(times.values()) - before
        times[name] += max(0., elapsed - nested)


def phase(name, device):
    """Avoid timers, synchronization and device queries outside diagnostics."""
    report = _PROFILE.get()
    return nullcontext() if report is None else _measure(report, name, device)


def profile_attention(operation):
    """Include projections' attention reduction and exclude nested table work."""
    @wraps(operation)
    def invoke(query, *args, **kwargs):
        report = _PROFILE.get()
        if report is None:
            return operation(query, *args, **kwargs)
        with _measure(report, "attention", query.device):
            return operation(query, *args, **kwargs)
    return invoke


def _upload(host, device, encoded, reused=0):
    """Move a single contiguous payload, using the same counters on CPU."""
    report = _PROFILE.get()
    if report is not None:
        report["encoded_bytes"] += host.nbytes
        report["encoded_ids"] += encoded
        report["reused_ids"] += reused
        report["transfers"] += 1
    if host.device == device:
        return host
    with phase("transfer", device):
        return host.to(device, non_blocking=True)


def _ids(row, begin=0):
    """Validate host leases before exporting newly assigned physical IDs."""
    pool = row.pool
    size = pool.page_size
    stop = row.start + row.length
    if (not 0 <= row.start < size or row.length < 0
            or (stop + size - 1) // size != len(row.pages)):
        raise ValueError("Invalid private page span")
    ids = []
    for i in range(begin, len(row.pages)):
        page = row.pages[i]
        end = min(size, stop - i * size)
        if (page.pool is not pool or page.end != end or not 0 <= page.slot < pool.max_pages
                or end not in pool.ends.get(page.slot, ())):
            raise ValueError("Private page outside its live lease")
        ids.append(page.slot)
    return ids


def rebuild(rows, device):
    """Baseline with independent host validation and one payload per layer."""
    with phase("encode", device):
        width = max(len(row.pages) for row in rows)
        encoded = []
        count = 0
        for row in rows:
            ids = _ids(row)
            count += len(ids)
            encoded.append([row.start, row.length, *ids, *([0] * (width - len(ids)))])
        host = torch.tensor(encoded, dtype=torch.int32, device="cpu")
    return _upload(host, device, count)


def _layout(deltas):
    """Use the largest live row at each depth, including zero-history layers."""
    offsets = [0]
    for layers in zip(*(delta.layers for delta in deltas), strict=True):
        offsets.append(offsets[-1] + 2 + max(len(row.pages) for row in layers))
    if offsets[-1] * len(deltas) >= 2**31:
        raise ValueError("Combined branch metadata must fit signed 32-bit indexing")
    return tuple(offsets)


def _full_payload(deltas, offsets):
    count = 0
    rows = []
    for delta in deltas:
        fields = []
        for depth, row in enumerate(delta.layers):
            ids = _ids(row)
            count += len(ids)
            fields.extend((row.start, row.length))
            fields.extend(ids)
            fields.extend([0] * (offsets[depth + 1] - len(fields)))
        rows.append(fields)
    return torch.tensor(rows, dtype=torch.int32, device="cpu"), count


def _instructions(deltas, previous, offsets):
    """Build one copy command per child and layer plus a flat tail payload.

    The row planner already knows exactly which pages survived and which
    leading pages expired. There is no scan over inherited page IDs.
    A stable tail slot may acquire a new endpoint without changing its ID.
    """
    stride = offsets[-1]
    jobs = len(deltas) * (len(offsets) - 1)
    header = _FIELDS * jobs + 1
    dense = stride * len(deltas)
    if header >= dense:
        return None
    old = previous[0].tables
    commands, patches = [], []
    inherited = 0
    for i, (child, parent) in enumerate(zip(deltas, previous, strict=True)):
        if parent.tables is not old:
            raise ValueError("Private parent rows must come from one table snapshot")
        for depth, row in enumerate(child.layers):
            kept = row.inherited
            start = row.skipped
            source = parent.layers[depth]
            if (row.pool is not source.pool or start < 0 or not 0 <= kept <= len(row.pages)
                    or kept + start > len(source.pages)):
                raise ValueError("Inconsistent shared page interval")
            first = parent.index * old.values.size(1) + old.offsets[depth] + 2 + start
            dest = i * stride + offsets[depth]
            commands.append((dest, row.start, row.length, first, kept, header + len(patches)))
            inherited += kept
            patches.extend(_ids(row, kept))
            if header + len(patches) >= dense:
                return None
    if not inherited:
        return None
    # The final destination sentinel also supplies the last padded width.
    payload = [x for command in commands for x in command]
    payload.append(dense)
    payload.extend(patches)
    return commands, torch.tensor(payload, dtype=torch.int32, device="cpu"), len(patches), inherited


def _apply_torch(output, previous, commands, payload, size):
    """Portable oracle with only contiguous copies, even for parent repeats."""
    flat = output.view(-1)
    old = previous.view(-1)
    flat.zero_()
    for i, (dest, begin, length, source, keep, patch) in enumerate(commands):
        count = (begin + length + size - 1) // size
        flat[dest:dest + 2].copy_(payload[i * _FIELDS + 1:i * _FIELDS + 3])
        dest += 2
        if keep:
            flat[dest:dest + keep].copy_(old[source:source + keep])
        if count > keep:
            flat[dest + keep:dest + count].copy_(payload[patch:patch + count - keep])


def _apply(output, previous, commands, payload, pool):
    """Use one warp per segment on the optional NVRTC inference backend."""
    if output.is_cuda:
        from .attention.autoregressive.shared import _DECODE_BACKEND

        if _DECODE_BACKEND.get() == "cuda":
            from ..kernels.cuda.runtime import launch

            launch("branch_table_update", pool.key, (len(commands) + 3) // 4, 128,
                   output, previous, payload, len(commands), pool.page_size)
            return
    _apply_torch(output, previous, commands, payload, pool.page_size)


@dataclass(frozen=True)
class PageTables:
    """A request-major immutable matrix for one published batch.

    A child owns its completed matrix with no reference to the old one.
    The physical K/V leases are retained separately by the branch deltas.
    """

    values: Tensor
    offsets: tuple[int, ...]

    @classmethod
    def publish(cls, deltas, previous):
        """Encode a complete fork, then patch later snapshots out of place.

        Use a fresh packed upload when sending the commands and changed
        suffix would take at least as many bytes as sending the full table.
        Publication happens inside the arena's rollback boundary.
        """
        pool = deltas[0].layers[0].pool
        device = pool.device
        with phase("encode", device):
            offsets = _layout(deltas)
            updates = None if previous is None else _instructions(deltas, previous, offsets)
            if updates is None:
                host, count = _full_payload(deltas, offsets)
        if updates is None:
            return cls(_upload(host, device, count), offsets)
        commands, host, count, reused = updates
        payload = _upload(host, device, count, reused)
        with phase("patch", device):
            shape = (len(deltas), offsets[-1])
            output = payload.new_empty(shape)
            _apply(output, previous[0].tables.values, commands, payload, pool)
        return cls(output, offsets)

    def select(self, past):
        """Gather an arbitrary owner group once for all logical layers.

        A contiguous group can use a view. The common ordered single-owner
        case needs no upload, including when requests stop at the end.
        """
        device = self.values.device
        with phase("select", device):
            indices = [d.index for d in past]
            if any(d.tables is not self for d in past):
                raise ValueError("Expected a single parent metadata snapshot")
            if all(x == indices[0] + i for i, x in enumerate(indices)):
                values = self.values.narrow(0, indices[0], len(indices))
            else:
                with phase("encode", device):
                    host = torch.tensor(indices, dtype=torch.int32, device="cpu")
                rows = _upload(host, device, 0)
                values = self.values.index_select(0, rows)
            return PageTables(values, self.offsets)

    def layer(self, depth):
        """A strided view with no copy of unrelated local or global tables."""
        return self.values[:, self.offsets[depth]:self.offsets[depth + 1]]
