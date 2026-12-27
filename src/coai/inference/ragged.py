"""Keep variable-length LLaVA prompts live across text-only decoder calls.

The native backbones implement LLaVA, LLaVA-NeXT and LLaVA-NeXT-Video.
This scheduler accounts for every rectangle retained by a batch, including
its continuation allowance. It can also repack completed prefixes without
projecting media or rotating an already rotated key a second time.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video
https://huggingface.co/docs/transformers/en/main_classes/pipelines#pipeline-batching
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from ..cache_utils import DecoderCache
from ..generation.multimodal import MultimodalCache
from ..generation.prefix import MultimodalPrefixCache, PrefixUsage
from ..generation.prefix.store import active_autocast_dtype, model_revision
from .ragged_inputs import collate_llava_rows, encode_llava_rows
from .ragged_plan import RaggedPlan, plan_ragged


@dataclass(frozen=True, eq=False)
class LlavaPrepared:
    """Bound host inputs or reusable device projections to one inspected model.

    Treat all contained tensors as read-only. Projected inputs retain device
    memory outside the KV allowance. Raw inputs are transferred one group at
    a time and remain eligible for a namespaced prefix lookup.
    """

    plan: RaggedPlan
    padding_side: str
    projected: bool
    _inputs: tuple[dict, ...] = field(repr=False)
    _owner: object = field(repr=False)
    _revision: tuple = field(repr=False)


@dataclass(frozen=True, eq=False)
class LlavaBatch:
    """Next-token logits in caller order with one full-history cache per group.

    The plan records the original physical widths. A masked suffix position
    occupies storage but does not advance a row's logical cursor. Call
    LlavaBatcher.repack to recover such positions and to remove finished rows.
    Snapshots can be branched. Retaining older snapshots costs additional KV.
    """

    plan: RaggedPlan
    padding_side: str
    appended: int
    logits: Tensor = field(repr=False)
    caches: tuple[MultimodalCache, ...] = field(repr=False)
    prefix_usage: tuple[PrefixUsage, ...]
    _owner: object = field(repr=False)
    _revision: tuple = field(repr=False)
    _indices: tuple[Tensor, ...] = field(repr=False)
    _media_ids: tuple[int, ...] = field(repr=False)

    @property
    def kv_bytes(self) -> int:
        """Count live grouped K and V, including holes and padding, across all calls."""
        return sum(cache.kv.nbytes for cache in self.caches)

    @property
    def matched_tokens(self) -> tuple[int, ...]:
        """Return physical prefix hits in caller order, zero for a fresh or repacked state."""
        counts = [0] * len(self.plan.lengths)
        if self.prefix_usage:
            for group, usage in zip(self.plan.groups, self.prefix_usage, strict=True):
                for row, matched in zip(group.rows, usage.matched_tokens, strict=True):
                    counts[row] = matched
        return tuple(counts)

    def greedy(self) -> Tensor:
        """Choose one text token per row without changing the saved vocabulary scores."""
        scores = self.logits.clone()
        scores[:, list(self._media_ids)] = -torch.inf
        return scores.argmax(-1, keepdim=True)


def _row_map(batch: LlavaBatch):
    """Translate original indices into a physical rectangle and lane."""
    return {row: (cache, lane) for group, cache in zip(batch.plan.groups, batch.caches, strict=True)
            for lane, row in enumerate(group.rows)}


def _compact(sources, width, padding_side):
    """Gather visible slots in time order, independently for each destination.

    Neither left padding nor holes after a continuation affect the stored
    phases. The logical position cursor is copied, never inferred from the
    physical tail. Every output plane owns its allocation, including forks.
    """
    source = sources[0][0]
    count = len(sources)
    valid = source.key_mask.new_zeros(count, width)
    slots = []
    positions = []
    for destination, (cache, lane) in enumerate(sources):
        live = cache.key_mask[lane].nonzero(as_tuple=True)[0]
        start = width - len(live) if padding_side == "left" else 0
        span = slice(start, start + len(live))
        valid[destination, span] = True
        slots.append((live, span))
        positions.append(cache.next_position[lane])
    layers = []
    for index, layer in enumerate(source.kv.layers):
        planes = {}
        for key, tensor in layer.items():
            plane = tensor.new_zeros(count, tensor.size(1), width, tensor.size(3))
            for dest, ((cache, lane), (live, span)) in enumerate(zip(sources, slots, strict=True)):
                values = cache.kv.layers[index][key][lane]
                plane[dest, :, span].copy_(values.index_select(1, live))
            planes[key] = plane
        layers.append(planes)
    kv = DecoderCache(source.kv.owner, width, count, tuple(layers))
    return MultimodalCache(kv, valid, torch.stack(positions))


class LlavaBatcher:
    """Serve a fixed group of requests under a shared KV ceiling.

    Use an evaluation-mode native CoAI model on one CPU or CUDA device.
    Construct the model outside inference_mode. Use a single owner and one
    CUDA stream per scheduler. Inputs, activations, logits, allocator slack,
    temporary copies during decode and previous snapshots are separate costs.

    max_kv_bytes includes the optional prefix store's complete decoder KV
    reservation. The image and tile LRUs keep their own separate budgets.
    The active allowance covers all groups of one returned snapshot at once.
    """

    def __init__(self, model, *, max_kv_bytes: int, max_batch_size: int = 8,
                 prefix_cache: MultimodalPrefixCache | None = None, max_tiles_per_call: int | None = None):
        config = getattr(model, "config", None)
        if getattr(config, "model_type", None) not in ("llava", "llava_next", "llava_next_video"):
            raise TypeError("Expected a native LLaVA family")
        if not all(callable(getattr(model, fn, None)) for fn in ("prefill", "decode", "get_image_features")):
            raise TypeError("Use a conditional generation model with a language head")
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        if prefix_cache is not None and (
            not isinstance(prefix_cache, MultimodalPrefixCache) or prefix_cache.model is not model
        ):
            raise ValueError("The prefix cache must belong to this model")
        if max_tiles_per_call is not None:
            if type(max_tiles_per_call) is not int or max_tiles_per_call < 1 or config.model_type != "llava_next":
                raise ValueError("max_tiles_per_call requires a positive limit and LLaVA-NeXT still images")
            if prefix_cache is not None:
                raise ValueError("Set max_tiles_per_call on the prefix cache when using shared prefixes")
        resident = prefix_cache.info().max_bytes if prefix_cache else 0
        if type(max_kv_bytes) is not int or max_kv_bytes <= resident:
            raise ValueError("max_kv_bytes must leave room after the resident prefix reservation")
        self.model = model
        self.prefix_cache = prefix_cache
        self.max_kv_bytes = max_kv_bytes
        self.active_bytes = max_kv_bytes - resident
        self.max_batch_size = max_batch_size
        self.max_tiles_per_call = max_tiles_per_call
        self._owner = object()
        self.device = model.embedding.weight.device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU or CUDA model")
        self._stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        text = config.text_config
        if "sliding_attention" in text.layer_types:
            raise ValueError("The retained batch requires full-history attention")
        self._context = getattr(config, "recipe_context_length", text.max_position_embeddings)
        self._validate()

    @property
    def bytes_per_token(self) -> int:
        """Return the grouped payload of one physical decoder slot across all layers."""
        text = self.model.config.text_config
        return (2 * text.num_hidden_layers * text.num_key_value_heads * text.head_dim
                * self.model.embedding.weight.element_size())

    def _validate(self, previous=None):
        if previous is not None and previous._owner is not self._owner:
            raise ValueError("Snapshot belongs to another batcher")
        if self.model.embedding.weight.device != self.device:
            raise ValueError("Rebuild the batcher after moving the model")
        if self._stream is not None and self._stream != torch.cuda.current_stream(self.device):
            raise RuntimeError("Use the CUDA stream that owns this batcher")
        if any(m.training for m in self.model.modules()) or active_autocast_dtype(self.device.type) is not None:
            raise ValueError("Use eval mode and native precision without autocast")
        if previous is None:
            # The byte estimate assumes every layer emits K and V in the
            # embedding dtype. Reject split or mixed parameter placement
            # before even a projected preparation can run the vision tower.
            dtype = self.model.embedding.weight.dtype
            if any(p.device != self.device or p.dtype != dtype for p in self.model.parameters()):
                raise ValueError("Expected all model parameters on one device in one native dtype")
            if any(b.device != self.device for b in self.model.buffers()):
                raise ValueError("Expected model buffers on the same device as the embedding")
        revision = model_revision(self.model)
        if previous is not None and previous._revision != revision:
            raise ValueError("Model or precision policy changed after preparation")
        return revision

    def _plan(self, lengths, reserve_tokens, policy, padding_side):
        if padding_side not in ("left", "right"):
            raise ValueError("padding_side must be left or right")
        plan = plan_ragged(lengths, max_kv_bytes=self.active_bytes, bytes_per_token=self.bytes_per_token,
                           reserve_tokens=reserve_tokens, max_batch_size=self.max_batch_size, policy=policy)
        if max(plan.lengths) + reserve_tokens > self._context:
            raise ValueError("Prompt and continuation exceed the model context")
        if self.model.config.pad_token_id is None and any(
            plan.lengths[i] != group.width for group in plan.groups for i in group.rows
        ):
            raise ValueError("Set pad_token_id or use individual requests for unequal lengths")
        return plan

    def _collate(self, prompts, group, side):
        data = collate_llava_rows(self.model.config, [prompts[i] for i in group.rows],
                                  device=self.device, padding_side=side)
        if data["input_ids"].shape != (len(group.rows), group.width):
            raise RuntimeError("Processor output differs from the admitted geometry")
        return data

    def _project(self, data):
        """Replace pixels with their model-native blocks after admission."""
        pixels = data.pop("pixel_values", None)
        if pixels is not None:
            if self.model.config.model_type == "llava":
                features = self.model.get_image_features(pixels)
            else:
                options = {} if self.max_tiles_per_call is None else {"max_tiles_per_call": self.max_tiles_per_call}
                features = self.model.get_image_features(pixels, data["image_sizes"], **options)
            data["image_hidden_states"] = features
        clips = data.pop("pixel_values_videos", None)
        if clips is not None:
            data["video_hidden_states"] = self.model.get_video_features(clips, data.get("video_frame_counts"))
        return data

    @torch.no_grad()
    def prepare(self, rows, *, reserve_tokens=0, policy="bucket", padding_side="right",
                project=False) -> LlavaPrepared:
        """Encode singleton rows and admit the entire burst before the first tower call.

        project=True precomputes device-ready inputs for repeated language-only
        runs. A prefix store instead resolves raw pixels by content on each hit.
        """
        if type(project) is not bool:
            raise TypeError("project must be boolean")
        if project and self.prefix_cache is not None:
            raise ValueError("Use raw inputs for the prefix cache")
        revision = self._validate()
        prompts = encode_llava_rows(self.model.config, rows)
        lengths = tuple(p["input_ids"].size(1) for p in prompts)
        plan = self._plan(lengths, reserve_tokens, policy, padding_side)
        if project:
            prompts = tuple(self._project(self._collate(prompts, g, padding_side)) for g in plan.groups)
        return LlavaPrepared(plan, padding_side, project, prompts, self._owner, revision)

    def _indices(self, plan):
        return tuple(torch.tensor(g.rows, device=self.device, dtype=torch.long) for g in plan.groups)

    def _issue(self, plan, side, appended, scores, caches, usage, revision, indices):
        batch = LlavaBatch(plan, side, appended, scores, tuple(caches), tuple(usage), self._owner,
                           revision, indices, tuple(self.model.config.media_ids))
        expected = plan.kv_bytes + appended * len(plan.lengths) * plan.bytes_per_token
        if batch.kv_bytes != expected or expected > self.active_bytes:
            raise RuntimeError("Issued KV differs from the admitted geometry")
        return batch

    def prefill(self, rows, *, reserve_tokens=0, policy="bucket", padding_side="right",
                namespace=None) -> LlavaBatch:
        """Prepare and issue raw interleaved prompts, optionally reusing cached prefixes."""
        prepared = self.prepare(rows, reserve_tokens=reserve_tokens, policy=policy, padding_side=padding_side)
        return self.prefill_prepared(prepared, namespace=namespace)

    @torch.no_grad()
    def prefill_prepared(self, prepared: LlavaPrepared, *, namespace=None) -> LlavaBatch:
        """Return all live KV and original-order logits after processing each bucket."""
        if not isinstance(prepared, LlavaPrepared):
            raise TypeError("Expected LlavaPrepared inputs")
        revision = self._validate(prepared)
        if self.prefix_cache is not None and (not isinstance(namespace, str) or not namespace.strip()):
            raise ValueError("Specify an isolation namespace for prefix reuse")
        if self.prefix_cache is None and namespace is not None:
            raise ValueError("A namespace requires a prefix cache")
        plan = prepared.plan
        indices = self._indices(plan)
        scores, caches, usage = None, [], []
        for i, group in enumerate(plan.groups):
            data = (prepared._inputs[i] if prepared.projected
                    else self._collate(prepared._inputs, group, prepared.padding_side))
            if self.prefix_cache is not None:
                result = self.prefix_cache.prefill(data, namespace=namespace)
                logits, cache = result.logits, result.cache
                usage.append(result.usage)
            else:
                options = {}
                if self.max_tiles_per_call is not None and "pixel_values" in data:
                    options["max_tiles_per_call"] = self.max_tiles_per_call
                logits, cache = self.model.prefill(**data, **options)
            if scores is None:
                scores = logits.new_empty(len(plan.lengths), logits.size(-1))
            scores.index_copy_(0, indices[i], logits)
            caches.append(cache)
            del data
        return self._issue(plan, prepared.padding_side, 0, scores, caches, usage, revision, indices)

    @torch.no_grad()
    def decode(self, batch: LlavaBatch, tokens: Tensor, *, attention_mask: Tensor | None = None):
        """Append a rectangular text suffix and return (all scores, new state).

        tokens and optional boolean validity have shape [requests, steps] in
        caller order. Scores at masked steps should be ignored. If a row is
        entirely masked its saved next-token logits remain unchanged.
        Reservations guarantee room for that many physical steps. Additional
        steps are accepted only if the original ceiling and context permit.
        """
        if not isinstance(batch, LlavaBatch):
            raise TypeError("Expected a live LlavaBatch")
        revision = self._validate(batch)
        count = len(batch.plan.lengths)
        if (not isinstance(tokens, Tensor) or tokens.ndim != 2 or tokens.size(0) != count
                or not tokens.size(1) or tokens.dtype not in (torch.int32, torch.long)
                or tokens.device != self.device):
            raise ValueError("Expected integer text tokens [requests, steps] on the model device")
        if attention_mask is not None and (
            not isinstance(attention_mask, Tensor) or attention_mask.dtype != torch.bool
            or attention_mask.shape != tokens.shape or attention_mask.device != self.device
        ):
            raise ValueError("Expected boolean attention_mask matching the suffix")
        plan = batch.plan
        steps = tokens.size(1)
        appended = batch.appended + steps
        if max(plan.lengths) + appended > self._context:
            raise ValueError("Suffix exceeds the model context")
        if plan.kv_bytes + count * appended * plan.bytes_per_token > self.active_bytes:
            raise ValueError("Suffix exceeds the cumulative KV allowance. Repack or shorten the batch")
        invalid = (tokens < 0) | (tokens >= self.model.config.vocab_size)
        for marker in self.model.config.media_ids:
            invalid |= tokens == marker
        if invalid.any():
            raise ValueError("Cached decoding requires in-vocabulary text tokens only")

        caches = []
        output = None
        for cache, index in zip(batch.caches, batch._indices, strict=True):
            mask = None if attention_mask is None else attention_mask.index_select(0, index)
            scores, updated = self.model.decode(tokens.index_select(0, index), cache, attention_mask=mask)
            if output is None:
                output = scores.new_empty(count, steps, scores.size(-1))
            output.index_copy_(0, index, scores)
            caches.append(updated)
        if attention_mask is None:
            last = output[:, -1].clone()
        else:
            slots = torch.arange(steps, device=self.device).expand_as(attention_mask)
            ends = slots.masked_fill(~attention_mask, -1).amax(1)
            scores = output[torch.arange(count, device=self.device), ends.clamp_min(0)]
            last = torch.where(ends[:, None] >= 0, scores, batch.logits)
        state = self._issue(plan, batch.padding_side, appended, last, caches,
                            batch.prefix_usage, revision, batch._indices)
        return output, state

    @torch.no_grad()
    def repack(self, batch: LlavaBatch, rows: Sequence[int] | None = None, *,
               reserve_tokens=None, policy="bucket", padding_side=None) -> LlavaBatch:
        """Remove hidden slots, drop rows, reorder or fork requests without a forward.

        The new row order is exactly rows, including duplicates. Admission
        uses visible lengths before allocating any replacement KV. By default
        each surviving row keeps the unused part of its original reservation.
        Both parent and result remain valid. Budget their overlap separately
        while retaining the parent for rollback or alternative decoding.
        """
        if not isinstance(batch, LlavaBatch):
            raise TypeError("Expected a live LlavaBatch")
        revision = self._validate(batch)
        size = len(batch.plan.lengths)
        if rows is None:
            rows = range(size)
        if (not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not len(rows)
                or any(type(i) is not int or not 0 <= i < size for i in rows)):
            raise ValueError("Expected at least one in-range integer request index")
        if padding_side is None:
            padding_side = batch.padding_side
        if reserve_tokens is None:
            reserve_tokens = max(0, batch.plan.reserve_tokens - batch.appended)
        # The cache may carry interior holes. A simple contiguous slice of
        # each padded rectangle would shift future visibility incorrectly.
        lookup = _row_map(batch)
        sources = tuple(lookup[i] for i in rows)
        lengths = torch.stack([c.key_mask[lane].sum() for c, lane in sources]).tolist()
        plan = self._plan(lengths, reserve_tokens, policy, padding_side)
        caches = tuple(_compact([sources[i] for i in g.rows], g.width, padding_side) for g in plan.groups)
        index = torch.tensor(tuple(rows), dtype=torch.long, device=self.device)
        scores = batch.logits.index_select(0, index)
        return self._issue(plan, padding_side, 0, scores, caches, (), revision, self._indices(plan))
