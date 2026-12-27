"""Iteration-level image-to-text batching over full-history visual decoders.

Scheduling references
https://www.usenix.org/conference/osdi22/presentation/yu
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

One step advances every live request, reclaims finished slots, and admits
one FIFO group. The runner owns a single model and a single CUDA stream.
Separate prompt and decode budgets bound work per forward. No background
thread, request log or global model cache is needed.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
from threading import Lock
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from ..generation.decode_slots import DecodeSlot, append_slots, pack_slots
from ..generation.page_arena import PageArena, PagedSlot
from ..generation.shared_pages import PageLayout, SharedPageArena, SharedPageInfo
from ..generation.shared_prefill import PromptRequest
from ..generation.vision_budget import AnyResWorkInfo, VisionBudget, VisionWorkInfo
from ..generation.vision_suffix import VisionBatch, VisionInfo
from ..generation.prefill_inputs import collate_prompts, encode_prompts, kv_bytes_per_token
from ..generation.prefix import MultimodalPrefixCache
from ..generation.prefix.batch import needs_row_forward, visible_row
from ..generation.prefix.store import active_autocast_dtype, model_revision
from .prepared import PreparedImage, PreparedImageInfo, QueuedImageInfo, _ImageBank


@dataclass(frozen=True)
class ContinuousLimits:
    """Per-engine capacities in bytes, requests and physical token slots.

    max_kv_bytes includes the entire resident reservation plus the full
    capacity of each active slot. Prompt canvases, transient decode batches,
    per-layer workspace, metadata and weights require separate headroom.
    max_decode_tokens bounds one group including the appended column.
    Packed groups count padding. Paged groups count actual positions.
    max_waiting_bytes counts private queued CPU tensors after processing.
    Shared registered images stay charged to their original registry.
    """

    max_kv_bytes: int
    max_active: int = 8
    resident_bytes: int = 0
    max_waiting: int = 128
    max_waiting_bytes: int = 256 << 20
    max_prefill_tokens: int = 4096
    max_decode_tokens: int = 8192
    block_size: int = 16

    def __post_init__(self):
        for name in ("max_kv_bytes", "max_active", "max_waiting", "max_waiting_bytes",
                     "max_prefill_tokens", "max_decode_tokens", "block_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.resident_bytes) is not int or not 0 <= self.resident_bytes < self.max_kv_bytes:
            raise ValueError("resident_bytes must leave space for active KV")


@dataclass(frozen=True)
class TokenEvent:
    """Committed greedy text token, with timings observed at the step boundary.

    index starts at zero. logprob is conditional on suppressing media IDs.
    gap_ms is None for the first token. A terminal token is included once.
    """

    request_id: str
    index: int
    token_id: int
    logprob: float
    finish_reason: Literal["length", "eos"] | None
    prompt_tokens: int
    matched_tokens: int
    latency_ms: float
    gap_ms: float | None


@dataclass(frozen=True)
class ContinuousInfo:
    """Point-in-time accounting. No request tensors escape through this record."""

    active: int
    waiting: int
    waiting_bytes: int
    active_kv_bytes: int
    used_kv_bytes: int
    resident_bytes: int
    completed: int
    cancelled: int
    steps: int


@dataclass(frozen=True)
class Iteration:
    """Work actually executed in the most recently committed step."""

    decode_groups: tuple[tuple[str, ...], ...]
    decode_tokens: int
    prefill_group: tuple[str, ...]
    prefill_tokens: int
    prefill_strategy: str | None
    decode_ms: float
    prefill_ms: float


class AdmissionError(RuntimeError):
    """A prefill failed after a successful decode phase.

    Consume events once. The failed prompts are still queued. Cancel those
    requests or fix the underlying error before retrying. No decoded token
    will be returned twice. The original exception is available as __cause__.
    """

    def __init__(self, request_ids: tuple[str, ...], events: tuple[TokenEvent, ...]):
        super().__init__("Prefill failed. Collect committed events before retrying the queued requests.")
        self.request_ids = request_ids
        self.events = events


@dataclass(frozen=True)
class _Request:
    name: str
    namespace: str
    length: int
    limit: int
    stops: frozenset[int]
    submitted: float

    @property
    def capacity(self) -> int:
        # The final emitted word is never fed back to the model.
        return self.length + self.limit - 1


@dataclass(frozen=True)
class _Waiting:
    request: _Request
    prompt: dict[str, Tensor]
    nbytes: int
    layout: PageLayout | None = None
    handles: tuple[PreparedImage, ...] = ()
    avoided: int = 0


@dataclass(frozen=True)
class _Active:
    request: _Request
    slot: DecodeSlot | PagedSlot
    token: int
    count: int
    matched: int
    delivered: float


@dataclass(frozen=True)
class _Emission:
    request: _Request
    index: int
    token: int
    logprob: float
    matched: int
    previous: float | None

    @property
    def reason(self):
        if self.token in self.request.stops:
            return "eos"
        return "length" if self.index + 1 == self.request.limit else None

    def deliver(self, now: float) -> TokenEvent:
        gap = None if self.previous is None else (now - self.previous) * 1000
        return TokenEvent(self.request.name, self.index, self.token, self.logprob, self.reason,
                          self.request.length, self.matched, (now - self.request.submitted) * 1000, gap)


def _stops(config, token_ids):
    if token_ids is None:
        token_ids = getattr(config.text_config, "eos_token_id", None)
        if token_ids is None:
            token_ids = getattr(config, "eos_token_id", None)
        if token_ids is None:
            token_ids = ()
    if type(token_ids) is int:
        token_ids = (token_ids,)
    if not isinstance(token_ids, (list, tuple, set, frozenset)):
        raise TypeError("Expected a text stop ID or a collection of IDs")
    if any(type(x) is not int or not 0 <= x < config.vocab_size or x in config.media_ids for x in token_ids):
        raise ValueError("Every stop ID must be an ordinary vocabulary entry")
    return frozenset(token_ids)


def _name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Use an explicit nonempty {label}")


class ContinuousBatcher:
    """Serve images and token IDs with synchronous, iteration-level admission.

    Use one owning event loop. Call submit and cancel between step calls.
    A GPU engine must stay on its construction stream. Inputs are encoded
    and copied on CPU at submission. The model stays in native precision
    and evaluation mode. Call reset after changing weights or device policy.

    No prompt KV crosses namespaces. A token already returned to the caller
    cannot be withdrawn. Cancellation removes the active slot immediately
    and prevents any further event for that request. Shared prompt entries
    live until eviction, clear_namespace or reset.
    """

    def __init__(self, model, limits: ContinuousLimits, *,
                 decode_backend: Literal["packed", "paged", "paged_cuda"] = "packed",
                 page_size: int = 16, share_prefix_pages: bool = False,
                 batch_shared_prefill: bool = False, direct_suffix: bool = False,
                 batch_suffix: bool = False, max_packed_suffix_tokens: int | None = None,
                 batch_vision: bool = False, max_vision_batch_images: int = 8,
                 max_vision_batch_bytes: int | None = None,
                 max_vision_batch_patches: int | None = None,
                 max_vision_batch_tiles: int | None = None,
                 vision_cache_bytes: int = 0, max_namespace_vision_bytes: int | None = None,
                 plan_on_cpu: bool = False, max_prepared_image_bytes: int = 0,
                 max_namespace_prepared_image_bytes: int | None = None,
                 reuse_image_spans: bool = False, share_queued_images: bool = False):
        """Select dense replay, PyTorch page reads or explicit native CUDA.

        The paged paths allocate all complete pages of the active KV budget
        up front. Each active row holds its rounded maximum horizon. The
        existing packed path allocates only live reservations on demand.

        With share_prefix_pages enabled, the page pool spans max_kv_bytes.
        resident_bytes then caps reusable idle pages inside that same pool.
        Only pinned full pages are shared between concurrent decoders.
        Set batch_shared_prefill to merge independent cold requests under
        the same physical prefill limit. Dependents retain serial order.
        Leaving it disabled preserves the original singleton arithmetic.
        direct_suffix reads a matched prefix in place during an edited
        prompt's prefill. Both policies require share_prefix_pages.
        With direct_suffix, opt into batch_suffix to pack independent
        partial hits in FIFO order. Only their unpadded suffix lengths
        consume the prefill budget when all source pages are guaranteed.
        max_packed_suffix_tokens additionally caps each joint forward.
        A single larger edit still runs through the direct singleton path.

        batch_vision coalesces equal pre-fusion projections on cold and
        edited prompts. Bound each native tower call by max_vision_batch_images.
        max_vision_batch_bytes caps the source pixels and visibility masks.
        max_vision_batch_patches caps pre-merge patch positions. Either cap
        enables CPU planning, including when plan_on_cpu is omitted. Both
        include inter-image canvas padding. An indivisible projection that
        cannot fit raises BufferError during submit, even for a potential hit.
        Model activations, weights and feature storage have separate costs.
        On LLaVA-NeXT, set max_vision_batch_tiles to a positive integer
        to split the overview and detail views across CLIP invocations.
        Byte and patch limits then apply per tile group. The cache and KV
        planner always see complete images. The default keeps a whole
        image indivisible and preserves the original projection order.
        vision_cache_bytes is an additional, optional LRU payload budget.
        It is independent of both max_kv_bytes and the idle page allowance.

        plan_on_cpu performs native layout validation and hashing on the
        scheduler's owned singleton CPU tensors. It requires shared pages.
        During execution a partial match stages only the unmatched images
        and token IDs. Execution metadata can still include a full mask.

        max_prepared_image_bytes enables explicit CPU image registration.
        A namespace may use up to max_namespace_prepared_image_bytes or
        the entire registry if unspecified. By default, max_waiting_bytes
        includes a private image copy for each queued request.

        With plan_on_cpu, enable reuse_image_spans to validate each image
        at registration and retain its native projection identities. The
        scheduler resolves token positions and page boundaries per request.
        Images converted to another dtype during batching are hashed again.

        share_queued_images keeps registered media under the image budget
        until its last waiting request leaves. It requires span reuse and
        vision batching. Prompts mixing raw images or dtypes retain private
        snapshots. Shared rows still own their token IDs and token masks.
        They plan pages directly from validated image blocks, without a
        padded media canvas. Vision execution can allocate a batch later.
        """
        if not isinstance(limits, ContinuousLimits):
            raise TypeError("Expected ContinuousLimits")
        if decode_backend not in ("packed", "paged", "paged_cuda"):
            raise ValueError("Select packed, paged or paged_cuda")
        if type(page_size) is not int or not 0 < page_size < 2**30:
            raise ValueError("Invalid page_size")
        if type(share_prefix_pages) is not bool or share_prefix_pages and decode_backend == "packed":
            raise ValueError("share_prefix_pages requires a paged backend and a boolean flag")
        if type(plan_on_cpu) is not bool or plan_on_cpu and not share_prefix_pages:
            raise ValueError("plan_on_cpu requires share_prefix_pages and a boolean flag")
        budget = VisionBudget(max_vision_batch_images, max_vision_batch_bytes, max_vision_batch_patches)
        if max_vision_batch_tiles is not None:
            if type(max_vision_batch_tiles) is not int or max_vision_batch_tiles <= 0:
                raise ValueError("max_vision_batch_tiles must be a positive integer or None")
            if not batch_vision:
                raise ValueError("Enable batch_vision to set max_vision_batch_tiles")
            if getattr(getattr(model, "config", None), "model_type", None) != "llava_next":
                raise ValueError("max_vision_batch_tiles requires LLaVA-NeXT (llava_next)")
            if not callable(getattr(getattr(model, "model", None), "project_tiles", None)):
                raise TypeError("The model has no native project_tiles implementation")
        if budget.bounded and not batch_vision:
            raise ValueError("Enable batch_vision to configure projection limits")
        # Avoid an unbounded device staging pass before the vision scheduler
        # gets to split the actual tower work.
        plan_on_cpu = plan_on_cpu or budget.bounded or max_vision_batch_tiles is not None
        if plan_on_cpu and not callable(getattr(model, "_plan_cpu_prefix", None)):
            raise TypeError("The requested model has no native CPU prefix planner")
        self._plan_on_cpu = plan_on_cpu
        self._image_limits = max_prepared_image_bytes, max_namespace_prepared_image_bytes
        if type(reuse_image_spans) is not bool or reuse_image_spans and (
            not plan_on_cpu or not max_prepared_image_bytes
        ):
            raise ValueError("reuse_image_spans requires plan_on_cpu and a prepared image budget")
        self._reuse_image_spans = reuse_image_spans
        if type(share_queued_images) is not bool or share_queued_images and (
            not reuse_image_spans or not batch_vision
        ):
            raise ValueError("share_queued_images requires reuse_image_spans and batch_vision")
        self._share_queued_images = share_queued_images
        if type(batch_shared_prefill) is not bool or batch_shared_prefill and not share_prefix_pages:
            raise ValueError("batch_shared_prefill requires share_prefix_pages and a boolean flag")
        if type(direct_suffix) is not bool or direct_suffix and not share_prefix_pages:
            raise ValueError("direct_suffix requires share_prefix_pages and a boolean flag")
        if type(batch_suffix) is not bool or batch_suffix and not direct_suffix:
            raise ValueError("batch_suffix requires direct_suffix and a boolean flag")
        if max_packed_suffix_tokens is not None and (
            not batch_suffix or type(max_packed_suffix_tokens) is not int or max_packed_suffix_tokens <= 0
        ):
            raise ValueError("max_packed_suffix_tokens requires batch_suffix and a positive integer")
        self._suffix_limit = max_packed_suffix_tokens
        if type(batch_vision) is not bool or batch_vision and not direct_suffix:
            raise ValueError("batch_vision requires direct_suffix and a boolean flag")
        if type(vision_cache_bytes) is not int or vision_cache_bytes < 0:
            raise ValueError("vision_cache_bytes must be a nonnegative integer")
        if not batch_vision and (vision_cache_bytes or max_namespace_vision_bytes is not None
                                 or max_vision_batch_images != 8):
            raise ValueError("Enable batch_vision to configure projection limits")
        self._vision_policy = (
            (max_vision_batch_images, vision_cache_bytes, max_namespace_vision_bytes,
             max_vision_batch_bytes, max_vision_batch_patches, max_vision_batch_tiles)
            if batch_vision else None
        )
        self._batch_suffix = batch_suffix
        self._direct_suffix = direct_suffix
        self._batch_shared = batch_shared_prefill
        self._shared = share_prefix_pages
        self._backend = decode_backend
        self._page_size = page_size
        self._arena = None
        if not all(callable(getattr(model, method, None)) for method in ("prefill", "decode", "plan_prefix")):
            raise TypeError("Use a supported image-to-text model")
        self.model = model
        self.limits = limits
        self._lock = Lock()
        self.reset()

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or recursive access to the continuous batcher")
        try:
            yield
        finally:
            self._lock.release()

    @property
    def pool_bytes(self) -> int:
        """Bytes held by the fixed active KV pool, including its free pages."""
        with self._exclusive():
            return self._arena.nbytes if self._arena is not None else 0

    def _columns(self, capacity):
        return self._arena.columns(capacity) if self._arena is not None else capacity

    def page_info(self) -> SharedPageInfo:
        """Report physical and logical page charges for a shared pool."""
        with self._exclusive():
            if not self._shared:
                raise RuntimeError("Enable share_prefix_pages for page sharing statistics")
            return self._arena.info()

    def vision_info(self) -> VisionInfo:
        """Report vision work and payload residency separately from decoder KV."""
        with self._exclusive():
            if self._vision_policy is None:
                raise RuntimeError("Enable batch_vision for projection statistics")
            return self._arena.vision.info()

    def vision_work_info(self) -> VisionWorkInfo:
        """Return immutable per-call high-water marks and total encoder work."""
        with self._exclusive():
            if self._vision_policy is None:
                raise RuntimeError("Enable batch_vision for projection statistics")
            return self._arena.vision.work

    def anyres_work_info(self) -> AnyResWorkInfo:
        """Return immutable view counts since reset, including partial work."""
        with self._exclusive():
            if self._vision_policy is None or self._arena.vision.tile_limits is None:
                raise RuntimeError("Set max_vision_batch_tiles for AnyRes statistics")
            return self._arena.vision.tile_work

    @torch.no_grad()
    def prepare_image(self, image: Tensor, *, namespace: str) -> PreparedImage:
        """Register one CPU CHW image for repeated use in submit.

        The handle is valid only for this batcher and namespace until
        release_image, clear_namespace or reset. Full registries raise
        BufferError without evicting another client's image.
        """
        with self._exclusive():
            self._check_model()
            _name(namespace, "namespace")
            return self._images.prepare(self.model, image, namespace)

    def release_image(self, handle: PreparedImage, *, namespace: str) -> bool:
        """Revoke future use without disturbing queued requests or cached KV."""
        with self._exclusive():
            self._check_stream()
            _name(namespace, "namespace")
            return self._images.release(handle, namespace)

    def prepared_image_info(self) -> PreparedImageInfo:
        """Return live registry charges and counts since the last reset."""
        with self._exclusive():
            return self._images.info()

    def queued_image_info(self) -> QueuedImageInfo:
        """Inspect waiting readers, retired storage and avoided copies."""
        with self._exclusive():
            return self._images.queued_info()

    def _retire_pages(self, *, discard=False):
        if self._shared:
            self._arena.reconcile((row.slot for row in self._active.values()), discard=discard)
        elif self._arena is not None:
            self._arena.reconcile(row.slot for row in self._active.values())

    @property
    def idle(self):
        """Whether there is any work left to emit, excluding resident cache entries."""
        with self._exclusive():
            return not self._active and not self._waiting

    @property
    def last_step(self) -> Iteration | None:
        """Return immutable execution details, without retaining a history."""
        with self._exclusive():
            return self._last

    def info(self) -> ContinuousInfo:
        with self._exclusive():
            resident = self._store.info().tensor_bytes if self._store is not None else 0
            active = sum(a.slot.kv_bytes for a in self._active.values())
            used = sum(a.slot.length * self._unit for a in self._active.values())
            if self._shared:
                pages = self._arena.info()
                active = pages.active_pages * self._arena.page_bytes
                used -= pages.borrowed_pages * self._arena.page_bytes
                resident = pages.idle_pages * self._arena.page_bytes
            return ContinuousInfo(
                len(self._active), len(self._waiting), self._queued_bytes,
                active, used,
                resident, self._completed, self._cancelled, self._steps,
            )

    def _bindable(self):
        if any(module.training for module in self.model.modules()):
            raise ValueError("The batcher requires model.eval()")
        if active_autocast_dtype(self.model.embedding.weight.device.type) is not None:
            raise ValueError("Disable autocast and use the model's native dtype")

    def _check_stream(self):
        if self._stream is not None and torch.cuda.current_stream(self._device) != self._stream:
            raise RuntimeError("Use the CUDA stream that owns this batcher")

    def _check_model(self):
        self._check_stream()
        self._bindable()
        if model_revision(self.model) != self._revision:
            raise RuntimeError("Model or compute policy changed. Call reset() before continuing")

    def reset(self) -> None:
        """Abandon all queued and active requests, clear residency and rebind."""
        with self._exclusive():
            if hasattr(self, "_stream"):
                self._check_stream()
            self._bindable()
            unit = kv_bytes_per_token(self.model)
            revision = model_revision(self.model)
            images = _ImageBank(
                *self._image_limits, fingerprint=self._shared,
                span_size=self._page_size if self._reuse_image_spans else None,
                share_queue=self._share_queued_images,
            )
            cfg = self.limits
            store = MultimodalPrefixCache(
                self.model, max_bytes=cfg.resident_bytes, block_size=cfg.block_size, coalesce_kv=True,
            ) if cfg.resident_bytes and not self._shared else None
            if self._shared:
                self._arena = SharedPageArena(
                    self.model, cfg.max_kv_bytes, self._page_size,
                    backend="cuda" if self._backend == "paged_cuda" else "torch",
                    resident_bytes=cfg.resident_bytes, previous=self._arena,
                    direct_suffix=self._direct_suffix, batch_suffix=self._batch_suffix,
                    plan_on_cpu=self._plan_on_cpu,
                    suffix_limit=self._suffix_limit,
                    vision=VisionBatch(*self._vision_policy) if self._vision_policy is not None else None,
                )
            elif self._backend != "packed":
                self._arena = PageArena(
                    self.model, cfg.max_kv_bytes - cfg.resident_bytes, self._page_size,
                    backend="cuda" if self._backend == "paged_cuda" else "torch", previous=self._arena,
                )
            self._device = self.model.embedding.weight.device
            self._stream = torch.cuda.current_stream(self._device) if self._device.type == "cuda" else None
            self._unit, self._revision, self._store = unit, revision, store
            self._images = images
            self._waiting: dict[str, _Waiting] = {}
            self._active: dict[str, _Active] = {}
            self._queued_bytes = self._steps = self._completed = self._cancelled = 0
            self._last = None

    @torch.no_grad()
    def submit(self, request_id: str, row, *, namespace: str, max_new_tokens: int, stop_token_ids=None):
        """Queue one interleaved row. Pass an empty stop collection for fixed length.

        Identities must be unique among all live requests. Oversized requests
        fail immediately so the FIFO head can always run on an idle engine.
        A full queue raises BufferError and leaves the request unowned.
        PreparedImage handles can replace any number of image tensors.
        """
        started = perf_counter()
        with self._exclusive():
            self._check_model()
            _name(request_id, "request ID")
            _name(namespace, "namespace")
            if request_id in self._waiting or request_id in self._active:
                raise ValueError("Duplicate live request ID")
            if type(max_new_tokens) is not int or max_new_tokens < 1:
                raise ValueError("max_new_tokens must be a positive integer")
            cfg = self.limits
            if len(self._waiting) >= cfg.max_waiting:
                raise BufferError("Waiting queue is full")
            stops = _stops(self.model.config, stop_token_ids)
            uses, fingerprints, image_hints = 0, None, None
            handles, avoided = (), 0
            if isinstance(row, (list, tuple)) and any(type(p) is PreparedImage for p in row):
                assembly = self._images.assemble(
                    self.model.config, row, namespace, cfg.max_waiting_bytes - self._queued_bytes,
                    cfg.max_prefill_tokens,
                )
                prompt, uses = assembly.prompt, assembly.uses
                fingerprints, image_hints = assembly.fingerprints, assembly.hints
                handles, avoided = assembly.handles, assembly.avoided
            else:
                prompt, = encode_prompts(self.model.config, [row])
            length = prompt["input_ids"].size(1)
            req = _Request(request_id, namespace, length, max_new_tokens, stops, started)
            if req.capacity > self.model.config.text_config.max_position_embeddings:
                raise ValueError("Generation would exceed the text context")
            if length > cfg.max_prefill_tokens:
                raise ValueError("Prompt exceeds max_prefill_tokens")
            if max_new_tokens > 1 and req.capacity > cfg.max_decode_tokens:
                raise ValueError("Decode history would exceed max_decode_tokens")
            reserved = 0 if self._shared else cfg.resident_bytes
            if self._columns(req.capacity) * self._unit + reserved > cfg.max_kv_bytes:
                raise ValueError("Request cannot fit the active KV budget")
            nbytes = sum(t.numel() * t.element_size() for t in prompt.values())
            if self._queued_bytes + nbytes > cfg.max_waiting_bytes:
                raise BufferError("Queued CPU tensor budget exceeded")
            owned = prompt if handles else {
                key: value.detach().clone(memory_format=torch.contiguous_format)
                for key, value in prompt.items()
            }
            layout = None
            if self._shared:
                if fingerprints is None:
                    layout = self._arena.plan(self.model, owned, namespace)
                else:
                    layout = self._arena._plan(self.model, owned, namespace, fingerprints, image_hints)
                if self._arena.vision is not None:
                    self._arena.vision.validate(self.model.config, owned, layout)
            entry = _Waiting(req, owned, nbytes, layout, handles, avoided)
            self._waiting[request_id] = entry
            if handles:
                self._images.retain(handles, entry.avoided)
            self._queued_bytes += nbytes
            if uses:
                self._images.record_uses(uses)

    def _dequeue(self, name):
        entry = self._waiting.pop(name)
        self._queued_bytes -= entry.nbytes
        if entry.handles:
            self._images.retire(entry.handles, entry.avoided)

    def _remove(self, name):
        if name in self._waiting:
            self._dequeue(name)
        elif self._active.pop(name, None) is None:
            return False
        else:
            self._retire_pages()
        self._cancelled += 1
        return True

    def cancel(self, request_id: str) -> bool:
        """Immediately retire an active or waiting ID. Repeated cancellation is safe."""
        with self._exclusive():
            self._check_stream()
            _name(request_id, "request ID")
            return self._remove(request_id)

    def clear_namespace(self, namespace: str) -> int:
        """Retire live work, registered images and reusable state for one namespace."""
        with self._exclusive():
            self._check_stream()
            _name(namespace, "namespace")
            names = [entry.request.name for pool in (self._waiting, self._active)
                     for entry in pool.values() if entry.request.namespace == namespace]
            for name in names:
                self._remove(name)
            if self._store is not None:
                self._store.clear(namespace=namespace)
            if self._shared:
                self._arena.clear_namespace(namespace)
            self._images.clear(namespace)
            return len(names)

    def _admit(self):
        """Admit one contiguous group, keeping the oldest waiter first."""
        cfg = self.limits
        seats = cfg.max_active - len(self._active)
        if self._shared:
            # A full horizon is reserved even for partial hits. The initial
            # independent suffix group can safely spend only its new tokens
            # because all of its leases are resolved before any eviction.
            group = []
            conservative = 0
            seen = set()
            pages = self._arena.info().active_pages
            columns = 0
            for entry in self._waiting.values():
                req = entry.request
                if len(group) >= seats or group and req.namespace != group[0].request.namespace:
                    break
                pages += self._arena.admission_cost(entry.layout, req.capacity, seen)
                columns += req.length
                if pages > self._arena.num_pages:
                    break
                if columns <= cfg.max_prefill_tokens:
                    conservative += 1
                elif not self._batch_suffix:
                    break
                group.append(entry)
            if len(group) > conservative:
                return group[:self._arena.admission_count(self.model, group, conservative, cfg.max_prefill_tokens)]
            return group
        if self._store is None and needs_row_forward(self.model):
            seats = min(seats, 1)
        free = cfg.max_kv_bytes - cfg.resident_bytes - sum(a.slot.kv_bytes for a in self._active.values())
        group = []
        width = columns = 0
        for entry in self._waiting.values():
            req = entry.request
            if len(group) >= seats or group and req.namespace != group[0].request.namespace:
                break
            width = max(width, req.length)
            columns += self._columns(req.capacity)
            padded = (len(group) + 1) * width
            if padded > cfg.max_prefill_tokens or max(columns, padded) * self._unit > free:
                break
            group.append(entry)
        return group

    def _decode_groups(self):
        """Bucket by numerical compatibility, then bound padding by history length.

        Llama 4 shifts its chunk origin by leading padding, but computes
        NoPE temperature from the physical column. Two rows can share a
        left-padded single-token step only inside the same floor interval.
        https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
        """
        cfg = self.model.config
        text = cfg.text_config
        tune = self._arena is None and cfg.model_type == "llama4" and text.attn_temperature_tuning
        single = needs_row_forward(self.model)
        buckets = {}
        for row in self._active.values():
            period = (row.slot.length + 1) // text.floor_scale if tune else 0
            key = (row.request.namespace, period)
            buckets.setdefault(key, []).append(row)
        for entries in buckets.values():
            group = []
            positions = 0
            for row in sorted(entries, key=lambda item: item.slot.length):
                width = row.slot.length + 1
                cost = positions + width if self._arena is not None else (len(group) + 1) * width
                if group and (single or cost > self.limits.max_decode_tokens):
                    yield group
                    group = []
                    positions = 0
                group.append(row)
                positions += width
            if group:
                yield group

    def _greedy(self, logits: Tensor):
        """Use one FP32 text distribution per row. No per-vocabulary host copy."""
        text = logits.float().clone() if logits.dtype == torch.float32 else logits.float()
        media = [i for i in self.model.config.media_ids if 0 <= i < text.size(-1)]
        text[:, media] = -torch.inf
        values, tokens = text.log_softmax(-1).max(-1)
        scores = values.tolist()
        if not all(math.isfinite(x) for x in scores):
            raise FloatingPointError("Non-finite next-token distribution")
        return list(zip(tokens.tolist(), scores, strict=True))

    def _decode(self):
        """Stage all new tails before changing any logical step or retiring IDs.

        Until commit, a failed model call can only have written to the
        unused capacity of earlier groups. A retry overwrites those columns.
        """
        groups = []
        pending = {}
        slots_read = 0
        for group in self._decode_groups():
            groups.append(tuple(a.request.name for a in group))
            slots = tuple(a.slot for a in group)
            tokens = torch.tensor([[a.token] for a in group], device=self._device, dtype=torch.long)
            if self._arena is not None:
                slots_read += sum(s.length + 1 for s in slots)
                logits, new_slots = self._arena.decode(self.model, tokens, slots)
            else:
                snapshot = pack_slots(slots)
                slots_read += len(group) * (snapshot.length + 1)
                logits, updated = self.model.decode(tokens, snapshot)
                new_slots = append_slots(slots, updated)
                del snapshot, updated
            choices = self._greedy(logits[:, -1])
            for row, slot, (word, score) in zip(group, new_slots, choices, strict=True):
                event = _Emission(row.request, row.count, word, score, row.matched, row.delivered)
                pending[row.request.name] = event, slot
            del tokens, logits, slots, new_slots
        # Keep externally visible order independent of the grouping policy.
        events = []
        survivors = {}
        for name, row in self._active.items():
            event, slot = pending[name]
            events.append(event)
            if event.reason is None:
                survivors[name] = replace(row, slot=slot, token=event.token, count=row.count + 1)
        self._active = survivors
        self._retire_pages()
        return events, tuple(groups), slots_read

    def _prefill_shared(self, group):
        """Publish no requests until all group leases and predictions succeed."""
        events, new = [], {}
        before = self._arena.info().suffix_batches if self._batch_suffix else 0
        if self._batch_shared or self._batch_suffix:
            requests = [PromptRequest(q.prompt, q.layout, q.request.capacity) for q in group]
            results, count = self._arena.issue_group(
                self.model, requests, self._greedy, self.limits.max_prefill_tokens,
                batch_cold=self._batch_shared,
            )
        else:
            results = [self._arena.issue(self.model, q.prompt, q.layout, q.request.capacity, self._greedy)
                       for q in group]
            count = sum(q.request.length - r[2] for q, r in zip(group, results, strict=True))
        for entry, (slot, (token, score), matched) in zip(group, results, strict=True):
            req = entry.request
            event = _Emission(req, 0, token, score, matched, None)
            events.append(event)
            if event.reason is None:
                new[req.name] = _Active(req, slot, token, 1, matched, 0.)
        for entry in group:
            self._dequeue(entry.request.name)
        self._active.update(new)
        self._retire_pages()
        strategy = "shared_prefill" if self._batch_shared else "shared_pages"
        if self._batch_suffix and self._arena.info().suffix_batches > before:
            strategy = "packed_suffix"
        return events, count, strategy

    def _prefill(self, group):
        """Capture one owned slot for each survivor before consuming queue entries."""
        if self._shared:
            return self._prefill_shared(group)
        prompt = collate_prompts(self.model.config, tuple(q.prompt for q in group), device=self._device)
        count = prompt["input_ids"].numel()
        if count > self.limits.max_prefill_tokens:
            raise RuntimeError("Processor output exceeded prefill admission")
        if self._store is None:
            logits, cache = self.model.prefill(**prompt)
            matched, strategy = (0,) * len(group), "direct"
        else:
            result = self._store.prefill(prompt, namespace=group[0].request.namespace, batch_dense=True)
            logits, cache = result.logits, result.cache
            matched, strategy = result.usage.matched_tokens, result.strategy
        if cache.kv.nbytes != count * self._unit:
            raise RuntimeError("Actual KV geometry differs from the admitted cost")
        events, new = [], {}
        choices = self._greedy(logits)
        for i, (entry, (token, score)) in enumerate(zip(group, choices, strict=True)):
            req = entry.request
            event = _Emission(req, 0, token, score, matched[i], None)
            events.append(event)
            if event.reason is None:
                view = visible_row(cache, i, req.length)
                allocator = self._arena if self._arena is not None else DecodeSlot
                slot = allocator.capture(view, capacity=req.capacity)
                if slot.kv_bytes != self._unit * self._columns(req.capacity):
                    raise RuntimeError("Reserved KV differs from the admitted cost")
                new[req.name] = _Active(req, slot, token, 1, matched[i], 0.)
        for entry in group:
            self._dequeue(entry.request.name)
        self._active.update(new)
        return events, count, strategy

    def _deliver(self, events, groups, positions, admitted, count, strategy, started, decoded):
        now = perf_counter()
        for name, row in self._active.items():
            self._active[name] = replace(row, delivered=now)
        self._steps += 1
        self._completed += sum(event.reason is not None for event in events)
        self._last = Iteration(groups, positions, admitted, count, strategy, (decoded - started) * 1000,
                               (now - decoded) * 1000)
        return tuple(event.deliver(now) for event in events)

    @torch.no_grad()
    def step(self) -> tuple[TokenEvent, ...]:
        """Advance live rows once and prefill one newly admitted group.

        A decode error advances no logical state. Prefill runs only after
        decode commits and relinquishes completed slots. If prefill fails,
        AdmissionError.events carries those already committed tokens.
        No waiting entry is lost. The caller decides whether to retry.
        """
        with self._exclusive():
            if not self._waiting and not self._active:
                return ()
            started = perf_counter()
            self._check_model()
            events, groups, positions = self._decode()
            decoded = perf_counter()
            group = self._admit()
            admitted = tuple(q.request.name for q in group)
            count, strategy = 0, None
            if group:
                try:
                    initial, count, strategy = self._prefill(group)
                except Exception as exc:
                    # Discard provisional page leases from any already
                    # captured rows of a failed prefill group.
                    self._retire_pages(discard=True)
                    committed = self._deliver(events, groups, positions, (), 0, None, started, decoded)
                    raise AdmissionError(admitted, committed) from exc
                events.extend(initial)
            return self._deliver(events, groups, positions, admitted, count, strategy, started, decoded)
