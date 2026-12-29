"""Byte-bounded, leaf-evicted prefix tree for causal multimodal decoding.

The design follows the prefix tree in SGLang and multimodal keys in vLLM.
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/

Each edge owns its segment of grouped keys and values, the last normalized
hidden state and any recurrent state at that boundary. No edge holds a
reference to input media or the complete parent allocation. Each caller
receives independent tensors.
"""

from dataclasses import dataclass
from threading import RLock

import torch
from torch import Tensor

from ...cache_utils import DecoderCache
from ..multimodal import MultimodalCache
from .budget import NamespaceBudget, NamespaceInfo
from .checkpoint_plan import CheckpointBatch, plan_hybrid_checkpoints
from .eviction import Access, EvictionPolicy, LeafPolicy
from .features import FeatureCacheInfo, ProjectionStore, TileCacheInfo
from .hybrid import CheckpointIndex, HybridCacheInfo, HybridPolicy, checkpoint_ends, split_prefill
from .hybrid_pages import AttentionPage, HybridPagePool, restore_page_layers
from .plan import PrefixRow
from .profiling import measured, phase
from .spans import PackedSpan, issue_spans, span_groups
from .streams import Publication, published, publishing
from .suffix_plan import SuffixBatchConfig, SuffixBatchPlan


def _cuda_compute_policy() -> tuple:
    """Track independent GEMM and convolution precision controls.

    A change to cuDNN convolution precision can change the visual patch
    projection or the recurrent halo without affecting the matmul setting.
    PyTorch 2.9 introduced per-operation precision settings. Use one API
    generation per operation and never mutate a caller's global flags.
    https://docs.pytorch.org/docs/stable/notes/cuda
    """
    conv = getattr(torch.backends.cudnn, "conv", None)
    precision = getattr(conv, "fp32_precision", None)
    if precision is None:
        precision = torch.backends.cudnn.allow_tf32
    matmul = torch.backends.cuda.matmul
    return (
        precision,
        getattr(matmul, "fp32_precision", None),
        getattr(matmul, "allow_bf16_reduced_precision_reduction", None),
        getattr(matmul, "allow_fp16_reduced_precision_reduction", None),
        torch.backends.cudnn.enabled,
    )


def active_autocast_dtype(device: str):
    """Return the current inference autocast dtype without inspecting model tensors."""
    try:
        return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
    except TypeError:  # PyTorch 2.2 has separate CPU and CUDA APIs.
        if device == "cpu":
            return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None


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
    cast = active_autocast_dtype(device)
    return (
        # Legacy visual bucket boundaries use the active floating-point default.
        id(model), id(model.config), cast, torch.get_default_dtype(), torch.get_float32_matmul_precision(),
        _cuda_compute_policy() if device == "cuda" else None,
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
    tile_hits: int = 0
    tile_misses: int = 0
    coalesced_tiles: int = 0
    # Empty in whole-clip mode. Partial clips count here, never as matched videos.
    matched_video_groups: tuple[int, ...] = ()

    @property
    def computed_tokens(self) -> int:
        return sum(self.valid_tokens) - sum(self.matched_tokens)


@dataclass(frozen=True)
class PrefixResult:
    logits: Tensor
    cache: MultimodalCache
    usage: PrefixUsage
    strategy: str = "serial"
    suffix_plan: SuffixBatchPlan | None = None

    def handoff(self) -> "PrefixHandoff":
        """Publish on the producing stream before decoding on other streams.

        The result remains read-only while shared. Each consumer must call
        acquire() on its current stream before using logits or decoding.
        CPU callers can use the same interface without initializing CUDA.
        """
        return PrefixHandoff(self)


class PrefixHandoff:
    """An issued prefix that can be acquired by multiple independent readers.

    This handle orders only the issued snapshot. The caller still owns
    model placement, prompt readiness and any subsequent in-place writes.
    Use one process and one device. No tensors are copied by the handoff.
    """

    __slots__ = ("_result", "_ready")

    def __init__(self, result: PrefixResult):
        if not isinstance(result, PrefixResult):
            raise TypeError("Expected an issued PrefixResult")
        if result.logits.device != result.cache.key_mask.device:
            raise ValueError("Expected logits and KV on the same device")
        self._result = result
        self._ready = published(result.logits)

    def acquire(self) -> PrefixResult:
        """Order this reader behind the producer and register its allocations."""
        if self._ready is not None:
            stream = self._ready.reader()
            if stream is not None:
                self._result.logits.record_stream(stream)
                self._result.cache.record_stream(stream)
        return self._result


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
    summary: Tensor | None
    cursor: int
    stop: int
    size: int
    path_size: int
    children: int = 0
    packed: Tensor | None = None
    span: PackedSpan | None = None
    ordinal: int = 0
    ready: Publication | None = None
    access: Access | None = None
    pages: tuple[AttentionPage, ...] = ()

    @property
    def hidden(self) -> Tensor:
        return self.summary if self.span is None else self.span.boundaries[self.ordinal]


def _payload_costs(result, hybrid):
    """Measure attention bytes per column and the two fixed costs per edge."""
    kv = result.past_key_values.kv
    hidden = result.last_hidden_state
    fixed = sum(
        tensor.numel() * tensor.element_size()
        for layer in kv.layers if "memory" in layer for tensor in layer.values()
    ) if hybrid else 0
    return (kv.nbytes - fixed) // kv.length, fixed, hidden.size(-1) * hidden.element_size()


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


def _acquire_edges(path: list[_Node]) -> None:
    """Order reads once per writer group and protect just the matched path.

    Packed nodes have one backing storage for every key and value plane.
    Unpacked nodes can hold independent matrices, including recurrent state.
    Only the terminal normalized hidden state is read by the LM head.
    """
    previous = reader = None
    for node in path:
        if node.ready is not previous:
            previous = node.ready
            reader = previous.reader() if previous is not None else None
        if reader is not None:
            if node.packed is not None:
                node.packed.record_stream(reader)
            else:
                for layer in node.layers:
                    for tensor in layer.values():
                        tensor.record_stream(reader)
    if reader is not None:
        path[-1].summary.record_stream(reader)


@measured("materialize")
def _materialize(path: list[_Node], separate_layers: bool) -> MultimodalCache:
    """Return a private contiguous decoder snapshot, including for a single edge."""
    tail = path[-1]
    if tail.ready is not None:
        _acquire_edges(path)
    if tail.pages:
        layers = restore_page_layers(path)
    elif tail.span is not None:
        layers = _layer_views(issue_spans(path))
    elif not separate_layers and all(node.packed is not None for node in path):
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

    An optional max_namespace_bytes limits each namespace's decoder
    residency. max_namespace_feature_bytes and max_namespace_tile_bytes
    apply independently to their respective stores. A ceiling can be zero
    to serve requests without retaining their outputs in that store. The
    global eviction policy applies when the sum exceeds the physical budget.

    eviction_policy controls decoder leaves at both levels. Default "lru"
    preserves the original recency path. "fifo" uses creation order and
    "lfu" ranks by reuse count, then recency. "tlru" evicts eligible tails
    before older protected prefixes. It requires tail_threshold_tokens,
    the desired upper bound on next-turn recomputation in fused tokens.
    next_prompt_tokens estimates the upcoming input length. Neither is a
    timing guarantee. Every policy pins the current insertion path.

    Set max_feature_bytes to enable a separate projected-media LRU on
    models that implement cached_suffix. On compatible models, max_tile_bytes
    adds a separate LRU of independent patch matrices before spatial fusion.
    Either level can be enabled alone. An image hit skips the tile LRU and
    a complete KV hit skips both. Sum the three budgets for an upper bound
    on persistent tensor payload. The input tiles themselves are never kept.
    For LLaVA-NeXT, max_tiles_per_call bounds each CLIP batch after image
    and tile reuse. It is independent of the retained projection budgets
    and the number of text tokens restored from the causal prefix.
    With packed_kv=True, each homogeneous edge uses one K/V allocation.
    Mixed shapes and dtypes always retain independent storage. Select
    packed_kv=False to compare with per-layer copies.

    For homogeneous full-history decoders, coalesce_kv=True groups adjacent
    new blocks into spans. Matching, namespaces, byte limits and eviction
    still operate at block granularity. Partial eviction copies the live
    prefix of an affected span. Prefer separate edges under heavy churn.

    Set media_staging_bytes to batch raw image and mask transfers for
    models with a staged planner. Zero preserves scalar content hashing.
    This scratch budget never affects resident KV or projection limits.

    video_granularity="group" allows a supported planner to split a
    clip at independent temporal encoder boundaries. The KV path includes
    every intervening timestamp token. The projection LRU counts complete
    groups instead of clips. The default "clip" preserves the original
    atomic lookup and checkpoint schedule.

    Hybrid decoders default to saving a recurrent snapshot after every
    block. With hybrid_policy="adaptive" a cold prompt saves just the last
    state. A future divergent request replays and promotes the shared part.
    With "media", only media endpoints and request ends are persisted.
    With "terminal", an exact request or its extension may reuse the
    endpoint. A fork does not add an extra decoder pass on a partial miss.
    max_prefill_tokens bounds each call in whole blocks, except for an
    indivisible image or video. It does not set the checkpoint spacing.

    "bounded" places the fewest checkpoints that keep logical replay
    within max_replay_tokens on every retained edge. "budgeted" uses
    the same schedule when it fits. Otherwise it widens that bound
    minimally to preserve the endpoint if a complete path fits the
    namespace and global caps. If a single endpoint cannot fit, both
    policies keep only the admissible prefix. Evicted or changed blocks
    are misses, outside the replay bound.

    With share_hybrid_kv=True, attention blocks may have several owners
    even if their physical recurrent boundaries differ. Byte comparisons
    on overlapping writes require a host decision on CUDA. Reads still
    return private storage. All checkpoint policies default to private
    edges and therefore do not pay for page comparisons.

    CUDA writes publish an event per group of copies. Reads on other
    streams wait only for matching groups, including projections and
    compacted spans. Use result.handoff() when passing a private snapshot
    to a different stream for decoding. Callers must make model weights
    and input tensors ready on the stream that calls prefill().

    Use eval mode. Calls on this store are serialized. Coordinate training,
    device transfers and changes to model behavior externally. Clear after
    changes to hooks, external adapters or untracked parameter storage.
    """

    def __init__(self, model, *, max_bytes: int, block_size: int = 64, max_feature_bytes: int = 0,
                 packed_kv: bool = True, hybrid_policy: HybridPolicy = "all",
                 max_prefill_tokens: int | None = None, coalesce_kv: bool = False,
                 max_replay_tokens: int | None = None, share_hybrid_kv: bool = False,
                 media_staging_bytes: int = 0, max_tile_bytes: int = 0,
                 max_tiles_per_call: int | None = None,
                 video_granularity: str = "clip", max_namespace_bytes: int | None = None,
                 max_namespace_feature_bytes: int | None = None, max_namespace_tile_bytes: int | None = None,
                 eviction_policy: EvictionPolicy = "lru", tail_threshold_tokens: int | None = None,
                 next_prompt_tokens: int = 0):
        if video_granularity not in ("clip", "group"):
            raise ValueError("Expected video_granularity to be clip or group")
        self._video_groups = video_granularity == "group"
        if self._video_groups:
            if not getattr(model, "supports_video_groups", False):
                raise TypeError("This model cannot partition video into independent temporal groups")
            if max_tile_bytes or media_staging_bytes:
                raise ValueError("Video groups require the model's native prefix planner")
        if type(packed_kv) is not bool:
            raise ValueError("packed_kv must be a boolean")
        self._packed = packed_kv
        self._hybrid = getattr(model, "hybrid_prefix", False)
        if type(share_hybrid_kv) is not bool or (share_hybrid_kv and not self._hybrid):
            raise ValueError("share_hybrid_kv requires a boolean and a hybrid decoder when enabled")
        self._pages = HybridPagePool() if share_hybrid_kv else None
        text = getattr(getattr(model, "config", None), "text_config", None)
        # Some local attention layers restrict visibility while keeping
        # every slot. Only physical eviction requires independent storage.
        self._separate_layers = getattr(text, "separate_cache_layers", getattr(text, "per_layer_window", False))
        # InternVL's Qwen2 backbone supports windows, but the multimodal
        # configuration validates that every actual layer is full-history.
        if getattr(getattr(model, "config", None), "model_type", None) == "internvl":
            self._separate_layers = "sliding_attention" in text.layer_types
        if type(coalesce_kv) is not bool:
            raise ValueError("coalesce_kv must be a boolean")
        if coalesce_kv and (not packed_kv or self._hybrid or self._separate_layers):
            raise ValueError("Coalesced KV requires packed, full-history attention")
        self._coalesce = coalesce_kv
        if type(media_staging_bytes) is not int or media_staging_bytes < 0:
            raise ValueError("media_staging_bytes must be a nonnegative integer")
        if media_staging_bytes and not callable(getattr(model, "plan_staged_prefix", None)):
            raise ValueError("This model does not support staged media fingerprints")
        self._staging_bytes = media_staging_bytes
        if max_tiles_per_call is not None:
            if type(max_tiles_per_call) is not int or max_tiles_per_call < 1:
                raise ValueError("max_tiles_per_call must be a positive integer or None")
            if (getattr(getattr(model, "config", None), "model_type", None) != "llava_next"
                    or not callable(getattr(model, "cached_bounded_suffix", None))):
                raise TypeError("max_tiles_per_call requires a native LLaVA-NeXT image model")
        self._max_tiles_per_call = max_tiles_per_call
        if type(max_tile_bytes) is not int or max_tile_bytes < 0:
            raise ValueError("max_tile_bytes must be a nonnegative integer")
        if max_tile_bytes and not all(callable(getattr(model, name, None))
                                      for name in ("plan_tiled_prefix", "cached_tile_suffix")):
            raise TypeError("This model does not support independent tile projections")
        if max_tile_bytes and media_staging_bytes:
            raise ValueError("Choose a tile planner or a staged frame planner")
        if type(max_bytes) is not int or max_bytes <= 0 or type(block_size) is not int or block_size <= 0:
            raise ValueError("max_bytes and block_size must be positive integers")
        if not all(callable(getattr(model, name, None)) for name in ("plan_prefix", "prefill_suffix")):
            raise TypeError("This model has no prefix reuse policy")
        if type(max_feature_bytes) is not int or max_feature_bytes < 0:
            raise ValueError("max_feature_bytes must be a nonnegative integer")
        if max_feature_bytes and not callable(getattr(model, "cached_suffix", None)):
            raise TypeError("This model does not support independent image projections")
        if hybrid_policy not in ("all", "adaptive", "media", "terminal", "bounded", "budgeted"):
            raise ValueError("Unknown hybrid checkpoint policy")
        if hybrid_policy in ("bounded", "budgeted"):
            if type(max_replay_tokens) is not int or max_replay_tokens < 0:
                raise ValueError("max_replay_tokens must be a nonnegative integer for this policy")
        elif max_replay_tokens is not None:
            raise ValueError("max_replay_tokens requires the bounded or budgeted policy")
        if max_prefill_tokens is not None and (
            type(max_prefill_tokens) is not int or max_prefill_tokens < block_size
        ):
            raise ValueError("max_prefill_tokens must hold at least one complete text block")
        if not self._hybrid and (hybrid_policy != "all" or max_prefill_tokens is not None):
            raise ValueError("Hybrid checkpoint settings require a recurrent prefix model")
        self._hybrid_policy = hybrid_policy
        self._max_prefill_tokens = max_prefill_tokens
        self._max_replay_tokens = max_replay_tokens
        self._hybrid_charge = None
        self._written_recurrent_bytes = self._restored_recurrent_bytes = 0
        self._relaxed_rows = self._unretained_rows = 0
        self._index = CheckpointIndex() if hybrid_policy != "all" else None
        self._promotions = self._replayed_tokens = self._decoder_calls = 0
        self._policy = LeafPolicy(eviction_policy, tail_threshold_tokens, next_prompt_tokens)
        self._budget = NamespaceBudget(
            max_bytes, max_namespace_bytes, "max_namespace_bytes", queue_type=self._policy.queue_type,
        )
        self._features = ProjectionStore(max_feature_bytes, max_namespace_feature_bytes)
        tile_store = ProjectionStore(max_tile_bytes, max_namespace_tile_bytes, label="max_namespace_tile_bytes")
        self._tiles = tile_store if max_tile_bytes else None
        self._model = model
        self._limit = max_bytes
        self._block_size = block_size
        self._nodes = {}
        self._leaves = self._policy.queue_type()
        self._lock = RLock()
        self._revision = None
        self._bytes = self._evictions = self._invalidations = 0
        self._hits = self._partial = self._misses = 0

    @property
    def model(self):
        return self._model

    @property
    def eviction_policy(self) -> EvictionPolicy:
        """Return the immutable choice used by the two decoder queues."""
        return self._policy.name

    @property
    def hybrid_policy(self) -> HybridPolicy:
        """Return the checkpoint placement policy used for recurrent histories."""
        return self._hybrid_policy

    def info(self) -> CacheInfo:
        """Report current residency and cumulative request-row counters."""
        with self._lock:
            return CacheInfo(len(self._nodes), self._bytes, self._limit, self._hits,
                             self._partial, self._misses, self._evictions, self._invalidations)

    def namespace_info(self, namespace: str) -> NamespaceInfo:
        """Inspect one namespace under the same lock as insertion and invalidation."""
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("Use an explicit nonempty namespace")
        with self._lock:
            tiles = self._tiles.namespace_usage(namespace) if self._tiles is not None else (0, 0)
            return NamespaceInfo(*self._budget.usage(namespace), *self._features.namespace_usage(namespace), *tiles)

    def hybrid_info(self) -> HybridCacheInfo:
        """Inspect persistent cache component sizes outside the timed path."""
        if not self._hybrid:
            raise ValueError("hybrid_info requires a hybrid model")
        with self._lock:
            attention = recurrent = hidden = 0
            for node in self._nodes.values():
                hidden += node.hidden.numel() * node.hidden.element_size()
                for layer in node.layers:
                    size = sum(t.numel() * t.element_size() for t in layer.values())
                    if "memory" in layer:
                        recurrent += size
                    else:
                        attention += size
            counters = {}
            if self._pages is not None:
                physical, saved, pages, refs = self._pages.audit(self._nodes.values())
                attention += physical
                counters = dict(
                    shared_attention_bytes=saved, attention_pages=pages, page_references=refs,
                    compared_pages=self._pages.compared, mismatched_pages=self._pages.mismatched,
                    allocated_page_bytes=self._pages.allocated_bytes, reused_page_bytes=self._pages.reused_bytes,
                )
            if attention + recurrent + hidden != self._bytes:
                raise RuntimeError("Mismatched hybrid checkpoint byte accounting")
            return HybridCacheInfo(len(self._nodes), attention, recurrent, hidden,
                                   self._promotions, self._replayed_tokens, self._decoder_calls,
                                   self._written_recurrent_bytes, self._restored_recurrent_bytes,
                                   self._relaxed_rows, self._unretained_rows, **counters)

    def feature_info(self) -> FeatureCacheInfo:
        """Inspect the independent image budget and per-image work counters."""
        with self._lock:
            return self._features.info()

    def tile_info(self) -> TileCacheInfo:
        """Report current tile matrix bytes and cumulative tile reuse."""
        with self._lock:
            return TileCacheInfo.from_store(self._tiles)

    def clear(self, *, namespace: str | None = None):
        """Discard one namespace or all resident blocks, keeping counters."""
        with self._lock:
            self._budget.clear(namespace)
            self._features.clear(namespace)
            if self._tiles is not None:
                self._tiles.clear(namespace)
            if namespace is None:
                if self._index is not None:
                    # Drop snapshot references explicitly. The logical routes
                    # have parent links and may otherwise survive until GC.
                    for node in self._nodes.values():
                        self._index.discard(node)
                if self._pages is not None:
                    for node in self._nodes.values():
                        self._pages.release(node.pages)
                self._nodes.clear()
                self._leaves.clear()
                self._hybrid_charge = None
                self._bytes = 0
            else:
                for key in [k for k in self._nodes if k[0] == namespace]:
                    node = self._nodes.pop(key)
                    if self._index is not None:
                        self._index.discard(node)
                    self._leaves.discard(node)
                    self._bytes -= self._release_size(node)

    def _touch_leaf(self, node):
        rank = self._policy.rank(node)
        self._leaves.touch(node, rank)
        self._budget.touch(node.key[0], node, rank)

    def _remove_leaf(self, node):
        self._leaves.discard(node)
        self._budget.discard_candidate(node.key[0], node)

    def _release_size(self, node, pending=None):
        """Subtract only storage that has lost its last resident owner."""
        if not node.pages:
            return node.size
        return node.size - self._pages.release(node.pages, pending)

    def _reserve(self, namespace, parent, size, pending=None):
        """Protect the path and satisfy the namespace cap before the global cap."""
        if size + (parent.path_size if parent else 0) > self._budget.limit:
            return False
        if parent is not None:
            self._remove_leaf(parent)
        trim = {}
        while True:
            # A victim may have supplied the last copy of a page that
            # the incoming edge plans to reuse. Recompute its discount.
            incoming = size - pending.credit if pending is not None else size
            victim = self._budget.local_victim(namespace, incoming)
            if victim is None:
                if self._bytes + incoming <= self._limit:
                    break
                victim = self._leaves.first()
            self._remove_leaf(victim)
            released = self._release_size(victim, pending)
            self._budget.release(victim.key[0], released)
            del self._nodes[victim.key]
            if self._index is not None:
                self._index.discard(victim)
            self._bytes -= released
            self._evictions += 1
            ancestor = victim.parent
            if victim.span is not None:
                # Leaves of a linear allocation can only disappear from
                # the end. A whole-run eviction needs no tensor operation.
                if victim.ordinal:
                    trim[victim.span] = victim.ordinal, ancestor.stop
                else:
                    trim.pop(victim.span, None)
            if ancestor is not None:
                ancestor.children -= 1
                if not ancestor.children and ancestor is not parent:
                    self._touch_leaf(ancestor)
        if trim:
            try:
                for span, (count, stop) in trim.items():
                    span.retain(count, stop)
            except BaseException:
                # A partial compaction must never leave uncharged storage
                # in a surviving branch, even on allocator failure.
                self.clear()
                raise
        return True

    def _insert_spans(self, missing, namespace, parent, kv, planes, hidden,
                      per_token, per_hidden, ends, cursors, kv_start):
        """Pack each new straight path while retaining logical leaf eviction."""
        if planes is None:
            raise ValueError("Coalesced KV requires homogeneous dense key and value tensors")
        start = parent.stop if parent else 0
        remaining = self._budget.limit - (parent.path_size if parent else 0)
        for first, end, size in span_groups(missing, start, per_token, per_hidden, remaining):
            # Build the independent copies before disturbing eviction order. The
            # persistent payload is charged only when the nodes are installed.
            span = PackedSpan.capture(planes, hidden, start, missing[end - 1].stop, ends[first:end],
                                      kv_start=kv_start)
            if not self._reserve(namespace, parent, size):
                raise RuntimeError("KV group exceeds the precomputed prefix budget")
            for i in range(first, end):
                block = missing[i]
                charge = (block.stop - start) * per_token + per_hidden
                key = (namespace, parent, block.identity)
                node = _Node(key, parent, kv.owner, (), None, cursors[i], block.stop, charge,
                             charge + (parent.path_size if parent else 0), span=span, ordinal=i - first,
                             access=self._policy.insert(missing[-1].stop))
                if parent is not None:
                    parent.children += 1
                self._nodes[key] = node
                self._budget.charge(namespace, charge)
                self._bytes += charge
                parent, start = node, block.stop
            self._touch_leaf(parent)
        return parent if parent is not None and parent.stop == missing[-1].stop else None

    @measured("insert")
    def _insert(self, missing, namespace, parent, result, *, edge=None, history_tokens=None,
                page_blocks=None, kv_start=0):
        """Own new attention columns and the full state of each recurrent boundary."""
        if history_tokens is None:
            history_tokens = missing[-1].stop
        offset = parent.stop if parent else 0
        kv = result.past_key_values.kv
        # Streaming leaves already-matched columns in the parent. The
        # absolute interval must cover every block being published.
        if kv_start and (self._hybrid or not 0 <= kv_start <= offset
                         or kv_start + kv.length != missing[-1].stop):
            raise ValueError("Invalid local KV interval for prefix publication")
        hidden = result.last_hidden_state[0]
        planes = _planes(kv) if self._packed else None
        bytes_per_token, fixed_bytes, hidden_bytes = _payload_costs(result, self._hybrid)
        if self._hybrid:
            self._hybrid_charge = bytes_per_token, fixed_bytes, hidden_bytes
        # The last bounded call may return hidden states for only a tail
        # of this edge. Its K/V still span the whole physical prefix.
        ends = [-1] if edge is not None else [item.stop - offset - 1 for item in missing]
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
        if self._coalesce:
            return self._insert_spans(missing, namespace, parent, kv, planes, hidden,
                                      bytes_per_token, hidden_bytes, ends, cursors, kv_start)
        with publishing(hidden) as ready:
            start = offset
            for item, end, cursor in zip(missing, ends, cursors, strict=True):
                size = (item.stop - start) * bytes_per_token + fixed_bytes + hidden_bytes
                pending = None
                if self._pages is not None and bytes_per_token:
                    pending = self._pages.prepare(namespace, parent, page_blocks, kv)
                if not self._reserve(namespace, parent, size, pending):
                    return None
                key = (namespace, parent, item.identity if edge is None else edge)
                pages = ()
                try:
                    if pending is not None:
                        packed = None
                        pages = self._pages.allocate(pending, kv, ready)
                        layers = tuple(
                            {k: v.clone(memory_format=torch.contiguous_format) for k, v in layer.items()}
                            if "memory" in layer else {} for layer in kv.layers
                        )
                    elif planes is not None:
                        # Stack only this edge, never a view of all prompt slots.
                        packed = torch.stack([x[:, :, start - kv_start:item.stop - kv_start] for x in planes])
                        layers = _layer_views(packed)
                    else:
                        packed = None
                        layers = tuple(
                            {k: (v if "memory" in layer else v[:, :, start - kv_start:item.stop - kv_start]).clone(
                                memory_format=torch.contiguous_format)
                             for k, v in layer.items()}
                            for layer in kv.layers
                        )
                    node = _Node(key, parent, kv.owner, layers, hidden[end].clone(), cursor,
                                 item.stop, size, size + (parent.path_size if parent else 0),
                                 packed=packed, pages=pages, ready=ready, access=self._policy.insert(history_tokens))
                except BaseException:
                    if parent is not None and not parent.children:
                        self._touch_leaf(parent)
                    raise
                if parent is not None:
                    parent.children += 1
                if edge is not None:
                    self._index.register(node, edge)
                if pending is not None:
                    self._pages.commit(pending, pages)
                self._nodes[key] = node
                self._touch_leaf(node)
                charged = size - pending.credit if pending is not None else size
                self._budget.charge(namespace, charged)
                self._bytes += charged
                if self._hybrid:
                    self._written_recurrent_bytes += fixed_bytes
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
        self._policy.visit(path, row.ids.numel())
        if parent is not None and not parent.children:
            self._touch_leaf(parent)
        return path

    def _suffix(self, row, matched, namespace, previous):
        with phase("projection_lookup"):
            if self._max_tiles_per_call is not None:
                inputs = self.model.cached_bounded_suffix(
                    row, matched, self._features, self._tiles, namespace, self._max_tiles_per_call,
                )
            elif self._tiles is not None:
                inputs = self.model.cached_tile_suffix(row, matched, self._features, self._tiles, namespace)
            elif self._features.info().max_bytes:
                inputs = self.model.cached_suffix(row, matched, self._features, namespace)
            else:
                inputs = row.suffix(matched)
        with phase("decoder"):
            return self.model.prefill_suffix(inputs, previous)

    @measured("lookup", host_only=True)
    def _lookup_sparse(self, row, namespace):
        path, matched, common = self._index.lookup(namespace, row.blocks)
        self._policy.visit(path, row.ids.numel())
        if path and not path[-1].children:
            self._touch_leaf(path[-1])
        return path, matched, common

    def _run_hybrid(self, row, namespace, previous, first, end):
        """Run a nonempty interval once, possibly in several decoder calls."""
        for segment in split_prefill(row, first, end, self._max_prefill_tokens):
            result = self._suffix(segment, 0, namespace, previous)
            self._decoder_calls += 1
            previous = result.past_key_values
        return result

    def _plan_hybrid(self, row, namespace, parent, previous, matched, batch):
        """Schedule the suffix independently of the physical prefill chunks.

        A new revision has no measured layout yet. Use the first strict
        checkpoint to learn the actual tensor dtypes and shapes. Relaxing
        the bound only moves the first checkpoint to the right. Continue
        from that private state without computing any token a second time.
        """
        start = parent.stop if parent else 0
        lengths = tuple(
            row.blocks[i].stop - (row.blocks[i - 1].stop if i else 0)
            for i in range(matched, len(row.blocks))
        )
        limit = self._max_replay_tokens
        plan = plan_hybrid_checkpoints(lengths, max_replay_tokens=limit)
        processed, result = matched, None
        if self._hybrid_policy == "budgeted" and len(plan.ends) > 1:
            if self._hybrid_charge is None:
                processed += plan.ends[0]
                result = self._run_hybrid(row, namespace, previous, matched, processed)
                self._hybrid_charge = _payload_costs(result, True)
            column, fixed, summary = self._hybrid_charge
            capacity = batch.capacity(
                row.blocks[-1].stop, self._budget.limit, column, fixed + summary,
                parent.path_size if parent else 0, start,
            )
            if 0 < capacity < len(plan.ends):
                plan = plan_hybrid_checkpoints(lengths, max_replay_tokens=limit, max_checkpoints=capacity)
                self._relaxed_rows += int(plan.relaxed)
            # If even one terminal state cannot fit, retain the strict
            # schedule's longest admissible prefix and serve the rest.
        return (matched + i for i in plan.ends), processed, result

    def _advance_hybrid(self, row, namespace, parent, previous, matched, common, batch):
        """Advance unseen tokens exactly once while publishing complete edges."""
        if common > matched:
            start = row.blocks[matched - 1].stop if matched else 0
            self._replayed_tokens += row.blocks[common - 1].stop - start
        if self._max_replay_tokens is None:
            ends = checkpoint_ends(row.blocks, matched, common, self._hybrid_policy)
            processed, result = matched, None
        else:
            ends, processed, result = self._plan_hybrid(row, namespace, parent, previous, matched, batch)
            if result is not None:
                previous = result.past_key_values
        first = matched
        retain = True
        for end in ends:
            if processed < end:
                result = self._run_hybrid(row, namespace, previous, processed, end)
                previous = result.past_key_values
            if retain:
                edge = None
                if self._index is not None:
                    edge = tuple(b.identity for b in row.blocks[first:end])
                parent = self._insert((row.blocks[end - 1],), namespace, parent, result,
                                      edge=edge, history_tokens=row.ids.numel(),
                                      page_blocks=row.blocks[first:end] if self._pages is not None else None)
                retain = parent is not None
                if not retain:
                    self._unretained_rows += 1
                    if self._max_replay_tokens is not None and end < len(row.blocks):
                        # No more storage barriers are needed on this path.
                        return self._run_hybrid(row, namespace, previous, end, len(row.blocks))
                if retain and end == common and self._hybrid_policy == "adaptive":
                    self._promotions += 1
            first = processed = end
        return result

    def _request(self, row: PrefixRow, namespace: str, *, path=None, batch=None):
        if self._index is None:
            if path is None:
                path = self._lookup(row, namespace)
            matched = common = len(path)
        else:
            path, matched, common = self._lookup_sparse(row, namespace)
        previous = _materialize(path, self._separate_layers) if path else None
        if path and self._hybrid:
            # Only the tail contributes a matrix and a convolution window.
            self._restored_recurrent_bytes += self._hybrid_charge[1]
        if matched == len(row.blocks):
            self._hits += 1
            return path[-1].hidden, previous, matched
        parent = path[-1] if path else None
        if self._hybrid:
            result = self._advance_hybrid(row, namespace, parent, previous, matched, common, batch)
        else:
            result = self._suffix(row, matched, namespace, previous)
            self._insert(row.blocks[matched:], namespace, parent, result)
        if path:
            self._partial += 1
        else:
            self._misses += 1
        return result.last_hidden_state[0, -1], result.past_key_values, matched

    @torch.no_grad()
    def prefill(self, prompt: dict[str, Tensor], *, namespace: str, batch_dense: bool = False,
                max_forward_tokens: int | None = None,
                checkpoint_batch: CheckpointBatch | None = None,
                suffix_batch: SuffixBatchConfig | None = None) -> PrefixResult:
        """Return last valid logits and a fully branchable cache for each request.

        With batch_dense=True, run a single forward for a cold right-padded
        batch or restore directly into a packed destination. This opt-in path
        requires coalesced homogeneous histories without a feature LRU.
        max_forward_tokens caps a collective decoder call, retaining direct
        span reads for hits. Individual prompts must fit without splitting.

        With suffix_batch, group only missing Aya Vision queries after
        matching the entire batch. Use the options object for query and
        padding limits. All hits and partial matches are measured at entry.

        A budgeted batch reserves one terminal per row before assigning
        extra snapshots. The retained scheduler passes checkpoint_batch
        when a logical batch spans several physical calls. Direct callers
        normally leave it unset to use all visible rows in this prompt.
        """
        if suffix_batch is not None:
            if not isinstance(suffix_batch, SuffixBatchConfig):
                raise TypeError("suffix_batch must be a SuffixBatchConfig")
            if batch_dense or max_forward_tokens is not None or checkpoint_batch is not None:
                raise ValueError("Choose only suffix_batch and set limits on SuffixBatchConfig")
            if not callable(getattr(self.model, "grouped_suffix_inputs", None)):
                raise ValueError("This model does not support grouped suffix prefill")
        if type(batch_dense) is not bool:
            raise ValueError("batch_dense must be a boolean")
        if checkpoint_batch is not None and (
            self._hybrid_policy != "budgeted" or not isinstance(checkpoint_batch, CheckpointBatch)
        ):
            raise ValueError("checkpoint_batch requires a CheckpointBatch and the budgeted policy")
        if max_forward_tokens is not None and (
            not batch_dense or type(max_forward_tokens) is not int or max_forward_tokens < 1
        ):
            raise ValueError("max_forward_tokens requires a positive limit and batch_dense=True")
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
                if self._video_groups:
                    rows, valid = self.model.plan_prefix(prompt, self._block_size, video_groups=True)
                elif self._tiles is not None:
                    rows, valid = self.model.plan_tiled_prefix(prompt, self._block_size)
                elif self._staging_bytes:
                    rows, valid = self.model.plan_staged_prefix(prompt, self._block_size, self._staging_bytes)
                else:
                    rows, valid = self.model.plan_prefix(prompt, self._block_size)
            if suffix_batch is not None:
                from .suffix import suffix_prefill
                return suffix_prefill(self, rows, valid, namespace, suffix_batch, version)
            if batch_dense:
                from .batch import dense_prefill
                return dense_prefill(self, rows, valid, prompt, namespace, max_forward_tokens)
            if self._hybrid_policy == "budgeted":
                visible = sum(row.ids.numel() for row in rows)
                if checkpoint_batch is None:
                    checkpoint_batch = CheckpointBatch(len(rows), visible)
                if len(rows) > checkpoint_batch.rows or visible + checkpoint_batch.offset > checkpoint_batch.tokens:
                    raise ValueError("Prompt exceeds its logical checkpoint batch")
                offset = checkpoint_batch.offset
            before = self._features.info()
            tiles_before = self._tiles.info() if self._tiles is not None else None
            vectors, snapshots, matches = [], [], []
            for row in rows:
                batch = None
                if checkpoint_batch is not None:
                    batch = CheckpointBatch(checkpoint_batch.rows, checkpoint_batch.tokens, offset)
                    offset += row.ids.numel()
                hidden, cache, count = self._request(row, namespace, batch=batch)
                vectors.append(hidden)
                snapshots.append(cache)
                matches.append(row.blocks[:count])
            after = self._features.info()
            tiles_after = self._tiles.info() if self._tiles is not None else None
            usage = PrefixUsage(
                tuple(row.ids.numel() for row in rows),
                tuple(path[-1].stop if path else 0 for path in matches),
                tuple(sum(b.media_count for b in path if b.kind == "image") for path in matches),
                tuple(sum(b.media_count for b in path if b.kind == "video") for path in matches),
                after.hits - before.hits, after.misses - before.misses, after.coalesced - before.coalesced,
                tiles_after.hits - tiles_before.hits if tiles_after else 0,
                tiles_after.misses - tiles_before.misses if tiles_after else 0,
                tiles_after.coalesced - tiles_before.coalesced if tiles_after else 0,
                tuple(sum(b.kind == "video" for b in path) for path in matches) if self._video_groups else (),
            )
            with phase("head"):
                logits = self.model.lm_head(torch.stack(vectors))
            with phase("restore"):
                snapshot = _restore_batch(snapshots, valid)
                restore = getattr(self.model, "restore_prefix", None)
                if restore is not None:
                    snapshot = restore(snapshot, version)
            return PrefixResult(logits, snapshot, usage)
