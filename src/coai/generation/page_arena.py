"""Reserved page leases for incremental image-to-text inference.

https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/paged_attention/

Allocate the active KV region once. Requests reserve a rounded horizon at
admission, so a step can never run out of pages mid-decode. A page belongs
to one request until retirement. Shared prompt residency is independent.
"""

from dataclasses import dataclass, replace
import heapq

import torch
from torch import Tensor

from ..kernels.paged_step import PagedStep
from .decode_slots import _checked_planes
from .prefill_inputs import kv_bytes_per_token


@dataclass(frozen=True, eq=False, slots=True)
class PagedSlot:
    """Immutable logical cursor. Only the arena can grant or recycle a lease."""

    lease: object
    length: int
    capacity: int
    kv_bytes: int
    cursor: Tensor


def _decoder(model):
    if model.config.model_type == "llama4":
        return model.decoder
    if model.config.model_type in ("idefics3", "smolvlm"):
        return model.model.text_model
    return model.model.language_model


class PageArena:
    """Hold each layer in two contiguous planes and share one mapping.

    Page IDs are host-managed. The free heap contains only recycled pages,
    avoiding metadata proportional to an untouched capacity. Stale leases
    cannot be used to access another request after cancellation.
    """

    def __init__(self, model, budget: int, page_size: int, *, backend: str, previous=None):
        weight = model.embedding.weight
        cfg = model.config.text_config
        unit = kv_bytes_per_token(model)
        if type(page_size) is not int or not 0 < page_size < 2**30:
            raise ValueError("page_size must be a positive integer below 2**30")
        if backend not in ("torch", "cuda"):
            raise ValueError("Unknown page backend")
        if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Paged decoding requires FP32, FP16 or BF16 weights")
        if type(budget) is not int or budget < page_size * unit:
            raise ValueError("Reserve at least one complete active KV page")
        self.page_size = page_size
        self.page_bytes = unit * page_size
        self.num_pages = budget // self.page_bytes
        self.backend = backend
        total = self.num_pages * page_size
        shape = (2 * cfg.num_hidden_layers, total, cfg.num_key_value_heads, cfg.head_dim)
        if total >= 2**30:
            raise ValueError("Too many physical KV columns")
        if backend == "cuda":
            if not weight.is_cuda or torch.version.hip:
                raise ValueError("paged_cuda requires a CUDA model on an NVIDIA device")
            if cfg.head_dim > 256 or total * cfg.num_key_value_heads * cfg.head_dim >= 2**31:
                raise ValueError("CUDA page planes require 32-bit indexing and widths up to 256")
        self._next = 0
        self._free = []
        self._leases = {}
        self._decoder = _decoder(model)
        self._owner = getattr(self._decoder, "owner", getattr(self._decoder, "_cache_owner", None))
        if self._owner is None:
            raise ValueError("Expected a decoder with an owned KV cache")
        # Resetting a warm engine must not allocate a second full arena.
        old = previous._storage if previous is not None else None
        if old is not None and old.shape == shape and old.device == weight.device and old.dtype == weight.dtype:
            self._storage = old
            previous._leases.clear()
        else:
            self._storage = weight.new_empty(shape)

    @property
    def nbytes(self):
        return self._storage.numel() * self._storage.element_size()

    @property
    def leased_pages(self):
        return self._next - len(self._free)

    def columns(self, capacity: int) -> int:
        return ((capacity + self.page_size - 1) // self.page_size) * self.page_size

    def _allocate_pages(self, count):
        if count > self.num_pages - self.leased_pages:
            raise BufferError("Insufficient free KV pages")
        recycled = min(count, len(self._free))
        ids = [heapq.heappop(self._free) for _ in range(recycled)]
        stop = self._next + count - recycled
        ids.extend(range(self._next, stop))
        self._next = stop
        return tuple(ids)

    def _return_page(self, page):
        heapq.heappush(self._free, page)

    def _reserve(self, count):
        lease = object()
        self._leases[lease] = self._allocate_pages(count)
        return lease

    def _drop(self, lease):
        for page in self._leases.pop(lease):
            self._return_page(page)

    def reconcile(self, active):
        """Release provisional or retired requests at a transaction boundary."""
        keep = {slot.lease for slot in active}
        for dead in self._leases.keys() - keep:
            self._drop(dead)

    def _validate(self, cache, capacity):
        planes = _checked_planes(cache, 1)
        n = cache.length
        if cache.kv.owner is not self._owner or not cache.key_mask.all():
            raise ValueError("Expected a visible prefix from this model")
        if type(capacity) is not int or capacity < n:
            raise ValueError("Capacity must cover the entire prompt")
        ref = planes[0]
        if (len(planes) != self._storage.size(0) or ref.device != self._storage.device
                or ref.dtype != self._storage.dtype or ref.shape[1::2] != self._storage.shape[2:]):
            raise ValueError("Captured KV layout differs from the page arena")
        return planes

    def _copy_prompt(self, planes, pages, length, indices):
        """Coalesce consecutive writes, skipping borrowed and unused pages."""
        i = 0
        while i < len(indices):
            start = indices[i]
            end = start + 1
            i += 1
            while i < len(indices) and indices[i] == end and pages[end] == pages[end - 1] + 1:
                end += 1
                i += 1
            lo, hi = start * self.page_size, min(length, end * self.page_size)
            dest = pages[start] * self.page_size
            region = self._storage[:, dest:dest + hi - lo].transpose(1, 2).unsqueeze(1)
            torch.stack([p[:, :, lo:hi] for p in planes], out=region)

    @torch.inference_mode()
    def capture(self, cache, *, capacity: int):
        planes = self._validate(cache, capacity)
        n = cache.length
        count = self.columns(capacity) // self.page_size
        lease = self._reserve(count)
        try:
            self._copy_prompt(planes, self._leases[lease], n, range(self.columns(n) // self.page_size))
            return PagedSlot(lease, n, capacity, count * self.page_bytes, cache.next_position.clone())
        except BaseException:
            self._drop(lease)
            raise

    def _table(self, slots):
        pages = []
        for slot in slots:
            if slot.lease not in self._leases or slot.length >= slot.capacity:
                raise ValueError("Stale or exhausted KV lease")
            pages.append(self._leases[slot.lease][:slot.length // self.page_size + 1])
        return PagedStep(self._storage, self.page_size, [s.length for s in slots], pages, backend=self.backend)

    @torch.inference_mode()
    def decode(self, model, tokens, slots):
        """Stage a group without publishing its lengths or freeing old pages.

        All visual injection has finished in the native prefill. Reuse the
        actual language modules, including per-head normalization, MoE,
        rotary band selection, and any per-layer sliding attention limit.
        """
        decoder = self._decoder
        if (_decoder(model) is not decoder or model.training or not slots
                or tokens.shape != (len(slots), 1) or tokens.dtype != torch.long
                or tokens.device != self._storage.device):
            raise ValueError("Expected one text token per live request on the arena device")
        table = self._table(slots)
        cursor = torch.cat([s.cursor for s in slots])[:, None]
        states = decoder.embed_tokens(tokens)
        llama4 = model.config.model_type == "llama4"
        if hasattr(model, "_branch_phases"):
            positions = cursor.unsqueeze(0).expand(3, -1, -1)
            phases = model._branch_phases(positions, decoder.config, states.dtype)
        else:
            phases = decoder.rotary_emb(cursor, states.dtype)
        physical = table.positions() if llama4 else None
        for i, block in enumerate(decoder.layers):
            attn = block.self_attn
            normalized = block.input_layernorm(states)
            if llama4:
                projected = attn.project_step(normalized, phases, physical)
                q, k, v = (x.transpose(1, 2) for x in projected)
                context = table.attend(i, q, k, v, scale=attn.head_dim ** -0.5, chunk=attn.chunk)
            else:
                q, k, v = attn.project(normalized, phases)
                context = table.attend(i, q, k, v, scale=attn.scaling, window=attn.window)
            states = states + attn.o_proj(context.transpose(1, 2).flatten(2))
            normalized = block.post_attention_layernorm(states)
            if llama4:
                update = block.feed_forward(normalized)
                if block.is_moe_layer:
                    update = update[0]
            else:
                update = block.mlp(normalized)
            states = states + update
        logits = model.lm_head(decoder.norm(states))
        next_slots = tuple(replace(s, length=s.length + 1, cursor=s.cursor + 1) for s in slots)
        return logits, next_slots
