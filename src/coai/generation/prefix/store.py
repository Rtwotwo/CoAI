"""Byte-bounded, leaf-evicted prefix tree for causal multimodal decoding.

The design follows the prefix tree in SGLang and multimodal keys in vLLM.
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/

Each edge owns its segment of grouped keys and values, the last normalized
hidden state and any recurrent state at that boundary. No edge holds a
reference to input media or the complete parent allocation. Each caller
receives independent tensors.
"""

from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import RLock

import torch
from torch import Tensor

from ...cache_utils import DecoderCache
from ..multimodal import MultimodalCache
from .features import FeatureCacheInfo, ProjectionStore
from .plan import PrefixRow
from .profiling import measured, phase


@measured("revision", host_only=True)
def model_revision(model) -> tuple:
    """Catch optimizer steps, object replacement, precision and device changes.

    Weights created inside inference_mode have no version counters. Those
    cannot be safely tracked across requests. Construct the model outside
    that context and enable inference_mode only around its forward calls.
    """
    # Walk the module tree once. Include nonpersistent rotary tables and
    # every registration of a tied weight. state_dict() would drop the former.
    weights = tuple(t for module in model.modules()
                    for slots in (module._parameters, module._buffers)
                    for t in slots.values() if t is not None)
    if any(t.is_inference() for t in weights):
        raise ValueError("Prefix reuse requires model tensors with version counters")
    device = model.embedding.weight.device.type
    try:
        active = torch.is_autocast_enabled(device)
        cast = torch.get_autocast_dtype(device) if active else None
    except TypeError:  # PyTorch 2.2 has separate CPU and CUDA APIs.
        if device == "cpu":
            cast = torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None
        else:
            cast = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None
    return (
        id(model), id(model.config), cast, torch.get_float32_matmul_precision(),
        # A math-only validation run must not reuse a fused-backend snapshot.
        tuple(getattr(torch.backends.cuda, flag)() for flag in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled",
        ) if hasattr(torch.backends.cuda, flag)),
        tuple((id(p), p._version, p.device, p.dtype, p.data_ptr()) for p in weights),
    )


@dataclass(frozen=True)
class PrefixUsage:
    """Number of valid slots and complete media items reused in each prompt."""

    valid_tokens: tuple[int, ...]
    matched_tokens: tuple[int, ...]
    matched_images: tuple[int, ...]
    matched_videos: tuple[int, ...]
    projected_hits: int = 0
    projected_misses: int = 0
    coalesced_images: int = 0

    @property
    def computed_tokens(self) -> int:
        return sum(self.valid_tokens) - sum(self.matched_tokens)


@dataclass(frozen=True)
class PrefixResult:
    logits: Tensor
    cache: MultimodalCache
    usage: PrefixUsage


@dataclass(frozen=True)
class CacheInfo:
    blocks: int
    tensor_bytes: int
    max_bytes: int
    hits: int
    partial_hits: int
    misses: int
    evictions: int
    invalidations: int


@dataclass(eq=False)
class _Node:
    # Parent identity is part of the lookup key. Equal text after different
    # images never shares keys. All parent links point towards the root.
    key: tuple
    parent: "_Node | None"
    owner: object
    layers: tuple[dict[str, Tensor], ...]
    hidden: Tensor
    cursor: int
    stop: int
    size: int
    path_size: int
    children: int = 0
    packed: Tensor | None = None


def _planes(kv):
    """Flatten homogeneous decoder histories in stable K, V, K, V order."""
    if not kv.layers or any(layer.keys() != {"key", "value"} for layer in kv.layers):
        return None
    entries = tuple(x for layer in kv.layers for x in (layer["key"], layer["value"]))
    first = entries[0]
    if first.ndim != 4 or first.size(2) != kv.length or any(
        x.shape != first.shape or x.device != first.device or x.dtype != first.dtype for x in entries
    ):
        return None
    return entries


def _layer_views(packed):
    """Create disjoint logical layers over one owned physical allocation."""
    entries = iter(packed.unbind(0))
    return tuple({"key": k, "value": v} for k, v in zip(entries, entries, strict=True))


@measured("materialize")
def _materialize(path: list[_Node], separate_layers: bool) -> MultimodalCache:
    """Return a private contiguous decoder snapshot, including for a single edge."""
    tail = path[-1]
    if not separate_layers and all(node.packed is not None for node in path):
        # Every issue owns a copy, even when the complete prefix is one
        # edge. Returned tensors can never mutate the persistent tree.
        packed = tail.packed.clone() if len(path) == 1 else torch.cat([node.packed for node in path], dim=3)
        layers = _layer_views(packed)
    else:
        # With independent sliding windows a surviving global view could
        # pin the discarded local history if the allocation were shared.
        layers = tuple(
            {key: value.clone() for key, value in layer.items()} if "memory" in layer else
            {key: torch.cat([node.layers[i][key] for node in path], dim=2) for key in layer}
            for i, layer in enumerate(tail.layers)
        )
    kv = DecoderCache(tail.owner, tail.stop, 1, layers)
    device = tail.hidden.device
    return MultimodalCache(kv, torch.ones(1, tail.stop, dtype=torch.bool, device=device),
                           torch.tensor([tail.cursor], dtype=torch.long, device=device))


def _restore_batch(rows: list[MultimodalCache], valid: Tensor) -> MultimodalCache:
    """Map compact rows back onto the caller's physical slots and padding."""
    batch, width = valid.shape
    if batch == 1 and rows[0].length == width:
        return rows[0]
    slots = [mask.nonzero(as_tuple=True)[0] for mask in valid]
    layers = []
    for index, layer in enumerate(rows[0].kv.layers):
        if "memory" in layer:
            # Padding occupies physical attention slots only. Each recurrent
            # matrix and convolution history already represents one whole row.
            layers.append({name: torch.cat([row.kv.layers[index][name] for row in rows]) for name in layer})
            continue
        output = {}
        for name, prototype in layer.items():
            heads, dim = prototype.size(1), prototype.size(-1)
            packed = prototype.new_zeros(batch, heads, width, dim)
            for row, (source, indices) in enumerate(zip(rows, slots, strict=True)):
                packed[row].index_copy_(1, indices, source.kv.layers[index][name][0])
            output[name] = packed
        layers.append(output)
    kv = DecoderCache(rows[0].kv.owner, width, batch, tuple(layers))
    return MultimodalCache(kv, valid.clone(), torch.cat([x.next_position for x in rows]))


class MultimodalPrefixCache:
    """Reuse the longest complete sequence of matching prompt segments.

    Bind a cache to one model and supply an explicit isolation namespace on
    every call. Callers are responsible for assigning distinct namespaces
    to unrelated sessions. max_bytes counts persistent tensor payload only.
    The caller owns all output tensors, including the returned KV snapshot.
    Python metadata, temporary concatenations and issued snapshots are
    outside the budget. The store never persists input tensors.

    Set max_feature_bytes to enable a separate projected-media LRU on
    models that implement cached_suffix. The sum of the two budgets bounds
    persistent tensor bytes. A complete KV hit skips the vision LRU entirely.
    With packed_kv=True, each homogeneous edge uses one K/V allocation.
    Mixed shapes and dtypes always retain independent storage. Select
    packed_kv=False to compare with per-layer copies.

    Use eval mode. Calls on this store are serialized. Coordinate training,
    device transfers and changes to model behavior externally. Clear after
    changes to hooks, external adapters or untracked parameter storage.
    """

    def __init__(self, model, *, max_bytes: int, block_size: int = 64, max_feature_bytes: int = 0,
                 packed_kv: bool = True):
        if type(packed_kv) is not bool:
            raise ValueError("packed_kv must be a boolean")
        self._packed = packed_kv
        self._hybrid = getattr(model, "hybrid_prefix", False)
        text = getattr(getattr(model, "config", None), "text_config", None)
        self._separate_layers = getattr(text, "per_layer_window", False)
        if type(max_bytes) is not int or max_bytes <= 0 or type(block_size) is not int or block_size <= 0:
            raise ValueError("max_bytes and block_size must be positive integers")
        if not all(callable(getattr(model, name, None)) for name in ("plan_prefix", "prefill_suffix")):
            raise TypeError("This model has no prefix reuse policy")
        if type(max_feature_bytes) is not int or max_feature_bytes < 0:
            raise ValueError("max_feature_bytes must be a nonnegative integer")
        if max_feature_bytes and not callable(getattr(model, "cached_suffix", None)):
            raise TypeError("This model does not support independent image projections")
        self._features = ProjectionStore(max_feature_bytes)
        self._model = model
        self._limit = max_bytes
        self._block_size = block_size
        self._nodes = {}
        self._leaves = OrderedDict()
        self._lock = RLock()
        self._revision = None
        self._bytes = self._evictions = self._invalidations = 0
        self._hits = self._partial = self._misses = 0

    @property
    def model(self):
        return self._model

    def info(self) -> CacheInfo:
        """Report current residency and cumulative request-row counters."""
        with self._lock:
            return CacheInfo(len(self._nodes), self._bytes, self._limit, self._hits,
                             self._partial, self._misses, self._evictions, self._invalidations)

    def feature_info(self) -> FeatureCacheInfo:
        """Inspect the independent image budget and per-image work counters."""
        with self._lock:
            return self._features.info()

    def clear(self, *, namespace: str | None = None):
        """Discard one namespace or all resident blocks, keeping counters."""
        with self._lock:
            self._features.clear(namespace)
            if namespace is None:
                self._nodes.clear()
                self._leaves.clear()
                self._bytes = 0
            else:
                for key in [k for k in self._nodes if k[0] == namespace]:
                    node = self._nodes.pop(key)
                    self._leaves.pop(node, None)
                    self._bytes -= node.size

    def _reserve(self, parent, size):
        """Pin the current path and evict least-recently-used *leaves* only."""
        if size + (parent.path_size if parent else 0) > self._limit:
            return False
        if parent is not None:
            self._leaves.pop(parent, None)
        while self._bytes + size > self._limit:
            victim, _ = self._leaves.popitem(last=False)
            del self._nodes[victim.key]
            self._bytes -= victim.size
            self._evictions += 1
            ancestor = victim.parent
            if ancestor is not None:
                ancestor.children -= 1
                if not ancestor.children and ancestor is not parent:
                    self._leaves[ancestor] = None
        return True

    @measured("insert")
    def _insert(self, missing, namespace, parent, result):
        """Own new attention columns and the full state of each recurrent boundary."""
        offset = parent.stop if parent else 0
        kv = result.past_key_values.kv
        hidden = result.last_hidden_state[0]
        planes = _planes(kv) if self._packed else None
        fixed_bytes = sum(
            tensor.numel() * tensor.element_size()
            for layer in kv.layers if "memory" in layer for tensor in layer.values()
        ) if self._hybrid else 0
        bytes_per_token = (kv.nbytes - fixed_bytes) // kv.length
        hidden_bytes = hidden.size(-1) * hidden.element_size()
        ends = [item.stop - offset - 1 for item in missing]
        # Every boundary ends on a text token or a media closing symbol.
        # All three rotary axes agree there, even after a rectangular image.
        cursors = []
        if len(ends) > 1:
            positions = result.position_ids
            if positions.ndim == 3:
                positions = positions[0]  # First axis of interleaved MRoPE.
            cursors = (positions[0, ends[:-1]] + 1).tolist()
        # An image-only LoopVL prompt may end on a non-diagonal coordinate.
        # The last cursor is authoritative even for a rectangular final grid.
        cursors.append(int(result.past_key_values.next_position[0]))
        start = offset
        for item, end, cursor in zip(missing, ends, cursors, strict=True):
            size = (item.stop - start) * bytes_per_token + fixed_bytes + hidden_bytes
            if not self._reserve(parent, size):
                return None
            key = (namespace, parent, item.identity)
            try:
                if planes is not None:
                    # Stack only this edge, never a view of all prompt slots.
                    packed = torch.stack([x[:, :, start:item.stop] for x in planes])
                    layers = _layer_views(packed)
                else:
                    packed = None
                    layers = tuple(
                        {k: (v if "memory" in layer else v[:, :, start:item.stop]).clone(
                            memory_format=torch.contiguous_format)
                         for k, v in layer.items()}
                        for layer in kv.layers
                    )
                node = _Node(key, parent, kv.owner, layers, hidden[end].clone(), cursor,
                             item.stop, size, size + (parent.path_size if parent else 0), packed=packed)
            except BaseException:
                if parent is not None and not parent.children:
                    self._leaves[parent] = None
                raise
            if parent is not None:
                parent.children += 1
            self._nodes[key] = node
            self._leaves[node] = None
            self._bytes += size
            parent, start = node, item.stop
        return parent

    @measured("lookup", host_only=True)
    def _lookup(self, row: PrefixRow, namespace: str):
        path = []
        parent = None
        for item in row.blocks:
            found = self._nodes.get((namespace, parent, item.identity))
            if found is None:
                break
            path.append(found)
            parent = found
        if parent is not None and not parent.children:
            self._leaves.move_to_end(parent)
        return path

    def _suffix(self, row, matched, namespace, previous):
        with phase("projection_lookup"):
            if self._features.info().max_bytes:
                inputs = self.model.cached_suffix(row, matched, self._features, namespace)
            else:
                inputs = row.suffix(matched)
        with phase("decoder"):
            return self.model.prefill_suffix(inputs, previous)

    def _request(self, row: PrefixRow, namespace: str):
        path = self._lookup(row, namespace)
        previous = _materialize(path, self._separate_layers) if path else None
        if len(path) == len(row.blocks):
            self._hits += 1
            return path[-1].hidden, previous, len(path)
        parent = path[-1] if path else None
        missing = row.blocks[len(path):]
        if self._hybrid:
            # A final DeltaNet state cannot be sliced back to an earlier
            # boundary. Advance once per block, even when the tree fills up.
            # https://arxiv.org/abs/2412.06464
            start = parent.stop if parent else 0
            retain = True
            for block in missing:
                ids = row.ids[start:block.stop]
                segment = PrefixRow(ids, (replace(block, stop=ids.numel()),))
                result = self._suffix(segment, 0, namespace, previous)
                previous = result.past_key_values
                if retain:
                    parent = self._insert((block,), namespace, parent, result)
                    retain = parent is not None
                start = block.stop
        else:
            result = self._suffix(row, len(path), namespace, previous)
            self._insert(missing, namespace, parent, result)
        if path:
            self._partial += 1
        else:
            self._misses += 1
        return result.last_hidden_state[0, -1], result.past_key_values, len(path)

    @torch.no_grad()
    def prefill(self, prompt: dict[str, Tensor], *, namespace: str) -> PrefixResult:
        """Return last valid logits and a fully branchable cache for each request."""
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("Use an explicit nonempty namespace")
        with self._lock:
            if any(m.training for m in self.model.modules()):
                raise ValueError("Cross-request prefix reuse requires eval mode")
            version = model_revision(self.model)
            if self._revision is not None and self._revision != version:
                self.clear()
                self._invalidations += 1
            self._revision = version
            with phase("plan"):
                rows, valid = self.model.plan_prefix(prompt, self._block_size)
            before = self._features.info()
            vectors, snapshots, matches = [], [], []
            for row in rows:
                hidden, cache, count = self._request(row, namespace)
                vectors.append(hidden)
                snapshots.append(cache)
                matches.append(row.blocks[:count])
            after = self._features.info()
            usage = PrefixUsage(
                tuple(row.ids.numel() for row in rows),
                tuple(path[-1].stop if path else 0 for path in matches),
                tuple(sum(b.media_count for b in path if b.kind == "image") for path in matches),
                tuple(sum(b.kind == "video" for b in path) for path in matches),
                after.hits - before.hits, after.misses - before.misses, after.coalesced - before.coalesced,
            )
            with phase("head"):
                logits = self.model.lm_head(torch.stack(vectors))
            with phase("restore"):
                snapshot = _restore_batch(snapshots, valid)
                restore = getattr(self.model, "restore_prefix", None)
                if restore is not None:
                    snapshot = restore(snapshot, version)
            return PrefixResult(logits, snapshot, usage)
