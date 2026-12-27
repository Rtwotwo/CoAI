"""Bounded image/text prefill, ordered text outputs and optional continuations.

References
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py

This offline runner receives one burst of requests at a time. It reserves
persistent cache capacity before planning a single live batch. The service
boundary is a synchronous callback on a compact, read-only row. Issued KV
never needs to be concatenated across independently scheduled batches.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from threading import Lock
from time import perf_counter

import torch
from torch import Tensor

from ..generation import MultimodalPrefixCache
from ..generation.multimodal import MultimodalCache
from ..generation.prefix.batch import DENSE_FAMILIES, needs_row_forward, visible_row
from ..generation.prefix.store import active_autocast_dtype
from .prefill_inputs import PREFILL_FAMILIES, collate_prompts, encode_prompts
from .prefill_plan import PrefillLimits, plan_prefill


@dataclass(frozen=True)
class PrefillTrace:
    """One completed group. All rows share its wait, execution and peak."""

    rows: tuple[int, ...]
    strategy: str
    valid_tokens: int
    padded_tokens: int
    issued_kv_bytes: int
    resident_bytes: int
    wait_ms: float
    prefill_ms: float
    ready_ms: float
    consumer_ms: float
    peak_allocated_bytes: int | None
    incremental_peak_bytes: int | None


@dataclass(frozen=True)
class RequestTrace:
    """Per-request latency from simultaneous arrival through first token."""

    group: int
    length: int
    matched: int
    bypasses: int
    wait_ms: float
    ready_ms: float
    group_peak_bytes: int | None


@dataclass(frozen=True)
class PrefillReport:
    """CPU-only records in caller order, with separate group service order."""

    family: str
    first_tokens: tuple[int, ...]
    requests: tuple[RequestTrace, ...]
    groups: tuple[PrefillTrace, ...]
    encode_ms: float
    plan_ms: float
    elapsed_ms: float
    max_kv_bytes: int
    resident_limit: int

    def to_dict(self) -> dict:
        """Return JSON-compatible scalars without emitting images or input IDs."""
        return asdict(self)


def kv_bytes_per_token(model) -> int:
    """Dense GQA key and value payload for one physical slot across all layers."""
    config = model.config
    if config.model_type not in DENSE_FAMILIES or config.model_type not in PREFILL_FAMILIES:
        raise ValueError("Expected a supported dense visual decoder")
    text = config.text_config
    if ("sliding_attention" in getattr(text, "layer_types", ())
            and getattr(text, "separate_cache_layers", True)):
        raise ValueError("Physically trimmed sliding windows need a different prefill budget")
    weight = model.embedding.weight
    if weight.device.type not in ("cpu", "cuda") or not weight.is_floating_point():
        raise ValueError("Use floating-point embeddings on CPU or CUDA")
    return 2 * text.num_hidden_layers * text.num_key_value_heads * text.head_dim * weight.element_size()


def _elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


class PrefillRunner:
    """Serve right-padded requests from one model under a logical KV limit.

    Pass raw, interleaved image/token rows and an application-authorized
    namespace. The resident reservation includes trie boundary summaries.
    The remainder covers the padded KV of one issued batch. Model parameters,
    images, logits, temporary activations, in-flight suffixes and callback
    allocations are outside that limit. Capacity is checked before dispatch.

    The model must stay in evaluation mode at its native dtype. The runner
    rejects concurrent calls. For multiple producers, funnel work to a
    single owner and reuse its CUDA stream. Keep the callback synchronous
    and do not mutate model weights or retain views into the issued batch.
    """

    def __init__(self, model, limits: PrefillLimits, *, resident_bytes: int = 0,
                 block_size: int = 16, batch_dense: bool = True, max_forward_tokens: int | None = None):
        """Limit temporary work independently of the issued KV rectangle.

        With a dense store, oversized cold groups fill their destination
        one row at a time. Without a store, limit the rectangle itself.
        Disable batch_dense to measure the original per-row cache path.
        """
        if max_forward_tokens is not None and (type(max_forward_tokens) is not int or max_forward_tokens < 1):
            raise ValueError("Expected a positive max_forward_tokens")
        self._max_forward = max_forward_tokens
        if type(batch_dense) is not bool:
            raise TypeError("batch_dense must be a boolean")
        self._batch_dense = batch_dense
        if not isinstance(limits, PrefillLimits):
            raise TypeError("Expected PrefillLimits")
        if type(resident_bytes) is not int or not 0 <= resident_bytes < limits.max_kv_bytes:
            raise ValueError("The resident reservation must leave a positive active KV budget")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("Expected a positive block size")
        if not all(callable(getattr(model, name, None)) for name in ("prefill", "decode", "plan_prefix")):
            raise TypeError("Expected an image-to-text conditional generation model")
        self.model = model
        self.limits = limits
        self._active = replace(limits, max_kv_bytes=limits.max_kv_bytes - resident_bytes)
        if not resident_bytes and max_forward_tokens is not None:
            cap = min(max_forward_tokens, limits.max_padded_tokens or max_forward_tokens)
            self._active = replace(self._active, max_padded_tokens=cap)
        self._resident = resident_bytes
        self._lock = Lock()
        self._validate()
        self._store = MultimodalPrefixCache(
            model, max_bytes=resident_bytes, block_size=block_size, coalesce_kv=True,
        ) if resident_bytes else None

    def _validate(self):
        if any(m.training for m in self.model.modules()):
            raise ValueError("Call eval() before scheduling prefill")
        unit = kv_bytes_per_token(self.model)
        if active_autocast_dtype(self.model.embedding.weight.device.type) is not None:
            raise ValueError("Disable autocast and use the model's native dtype for KV planning")
        return unit

    def clear(self, *, namespace: str | None = None) -> None:
        """Release resident entries after external adapter or policy changes."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("PrefillRunner is busy")
        try:
            if self._store is not None:
                self._store.clear(namespace=namespace)
        finally:
            self._lock.release()

    @torch.no_grad()
    def run(
        self, rows, *, namespace: str,
        consume: Callable[[int, Tensor, MultimodalCache], None] | None = None,
        measure_peak: bool = False,
    ) -> PrefillReport:
        """Issue a burst and return its first greedy text tokens in caller order.

        consume(index, logits, cache) receives shapes [1, vocabulary] and
        [1, heads, valid_length, width] before moving to the next group.
        No padding precedes the next decoder call. Copy any data that must
        outlive a callback. A callback failure aborts remaining work. Earlier
        deliveries and valid resident entries are not rolled back.

        measure_peak resets device-wide PyTorch allocation counters per
        group. Enable it only in an isolated benchmark. CPU peaks are None.
        """
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("Use an explicit nonempty namespace")
        if consume is not None and not callable(consume):
            raise TypeError("Expected a callable consumer")
        if type(measure_peak) is not bool:
            raise TypeError("measure_peak must be a boolean")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("PrefillRunner is busy")
        try:
            return self._serve(rows, namespace, consume, measure_peak)
        finally:
            self._lock.release()

    def _serve(self, rows, namespace, consume, measure_peak):
        started = perf_counter()
        unit = self._validate()
        cfg = self.model.config
        prompts = encode_prompts(cfg, rows)
        encode_ms = _elapsed(started)
        planning = perf_counter()
        lengths = tuple(p["input_ids"].size(1) for p in prompts)
        if self._max_forward is not None and any(n > self._max_forward for n in lengths):
            raise ValueError("A single prompt exceeds max_forward_tokens")
        if any(n > cfg.text_config.max_position_embeddings for n in lengths):
            raise ValueError("Prompt exceeds the configured text context")
        limits = self._active
        if self._store is None and needs_row_forward(self.model):
            limits = replace(limits, max_batch_size=1)
        plan = plan_prefill(lengths, bytes_per_token=unit, limits=limits)
        plan_ms = _elapsed(planning)
        tokens = [None] * len(prompts)
        requests = [None] * len(prompts)
        traces = []
        for group_id, group in enumerate(plan):
            # Keep all device tensors scoped to one call. In particular,
            # Python must drop the previous result *before* the next prefill.
            trace, words, matched = self._dispatch(
                started, group, prompts, lengths, namespace, consume, measure_peak,
            )
            traces.append(trace)
            for i, index in enumerate(group.rows):
                tokens[index] = words[i]
                requests[index] = RequestTrace(group_id, lengths[index], matched[i], group.bypasses[i],
                                               trace.wait_ms, trace.ready_ms, trace.peak_allocated_bytes)
        return PrefillReport(cfg.model_type, tuple(tokens), tuple(requests), tuple(traces),
                             encode_ms, plan_ms, _elapsed(started), self.limits.max_kv_bytes, self._resident)

    def _dispatch(self, started, group, prompts, lengths, namespace, consume, measure_peak):
        device = self.model.embedding.weight.device
        profile = measure_peak and device.type == "cuda"
        if profile:
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        wait = _elapsed(started)
        cfg = self.model.config
        prompt = collate_prompts(cfg, tuple(prompts[i] for i in group.rows), device=device)
        if prompt["input_ids"].shape != (len(group.rows), group.width):
            raise RuntimeError("Collated prompt shape differs from the admitted batch")
        if self._store is None:
            logits, cache = self.model.prefill(**prompt)
            matched = (0,) * len(group.rows)
            strategy, resident = "direct", 0
        else:
            result = self._store.prefill(
                prompt, namespace=namespace, batch_dense=self._batch_dense,
                max_forward_tokens=self._max_forward if self._batch_dense else None,
            )
            logits, cache, matched = result.logits, result.cache, result.usage.matched_tokens
            strategy, resident = result.strategy, self._store.info().tensor_bytes
        payload = cache.kv.nbytes
        if payload != group.kv_bytes or payload + resident > self.limits.max_kv_bytes:
            raise RuntimeError("KV geometry or resident usage differs from the admitted budget")
        # Keep the original distribution untouched for scoring consumers.
        text = logits.clone()
        markers = [t for t in cfg.media_ids if 0 <= t < text.size(-1)]
        text[:, markers] = -torch.inf
        words = text.argmax(-1).tolist()
        if profile:
            torch.cuda.synchronize(device)
        ready = _elapsed(started)
        peak = torch.cuda.max_memory_allocated(device) if profile else None
        if consume is not None:
            for row, index in enumerate(group.rows):
                view = visible_row(cache, row, lengths[index])
                consume(index, logits[row:row + 1], view)
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
        callback_ms = _elapsed(started) - ready if consume is not None else 0.
        return PrefillTrace(
            group.rows, strategy, group.valid_tokens, group.padded_tokens, payload, resident,
            wait, ready - wait, ready, callback_ms, peak, peak - base if profile else None,
        ), words, matched
