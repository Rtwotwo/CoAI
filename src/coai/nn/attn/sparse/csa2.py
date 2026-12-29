"""Floating-point reference for DeepSeek-V4.1's shared compressed sparse attention.

The decoder creates a context for each stack pass. One source produces the
compressed history, index keys and an initial top-k. A refinement layer can
rerank the source's candidate blocks. A reuse layer consumes the latest
selection without building another index. Each layer keeps a private exact
window. No state is global or attached to the model's parameters.
"""
# DeepSeek CSA2 reference: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from ...layers import RMSNorm, RotaryEmbedding, YaRN
from .indexed import LightningIndexer, index_kl, top_indices
from .selection import gather_units


@dataclass(frozen=True)
class CompressedHistory:
    """A source's rotated rows and visible indices for one forward call.

    Candidate and selection tensors are ragged along time. Each entry has
    shape [batch, reachable_rows]. Storing compact IDs avoids padding or
    sentinel indices that could accidentally read future rows.
    """

    offset: int
    rate: int
    memory: Tensor
    keys: Tensor
    candidates: tuple[Tensor, ...]
    selected: tuple[Tensor, ...]


@dataclass
class CSA2Context:
    """Transient communication between layers within one decoder invocation."""

    history: CompressedHistory | None = None


def candidate_positions(scores: Tensor, block_size: int, top_blocks: int) -> Tensor:
    """Return position IDs for the highest scoring blocks, including the newest.

    The caller passes only visible rows. The newest block may be partial.
    Reserve it before ranking other blocks by their maximum so each batch
    item has exactly the same number of valid IDs. Earlier blocks win ties.
    """
    if scores.ndim != 2 or min(block_size, top_blocks) < 1:
        raise ValueError("Expected [batch, visible] scores and positive block budgets")
    batch, length = scores.shape
    positions = torch.arange(length, device=scores.device)
    if length <= block_size * top_blocks:
        return positions.expand(batch, -1)
    prefix = ((length - 1) // block_size) * block_size
    peaks = scores[:, :prefix].unflatten(1, (-1, block_size)).amax(2)
    chosen = top_indices(peaks, top_blocks - 1).sort(-1).values
    offsets = torch.arange(block_size, device=scores.device)
    prior = (chosen.unsqueeze(-1) * block_size + offsets).flatten(1)
    return torch.cat((prior, positions[prefix:].expand(batch, -1)), 1)


class GroupCompressor(nn.Module):
    """Channel-wise softmax pooling of disjoint groups before rotary encoding."""

    def __init__(self, dim: int, width: int, rate: int):
        super().__init__()
        if min(dim, width, rate) < 1:
            raise ValueError("Expected positive compression dimensions")
        self.rate = rate
        self.wkv = nn.Linear(dim, width, bias=False)
        self.wgate = nn.Linear(dim, width, bias=False) if rate > 1 else None
        self.norm = RMSNorm(width)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Return only newly completed rows, including any carried partial group."""
        if self.wgate is None:
            return self.norm(self.wkv(inputs))
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            features = F.linear(inputs.float(), self.wkv.weight.float())
            gates = F.linear(inputs.float(), self.wgate.weight.float())
            rows = torch.cat((features, gates), -1)
            if cache is not None and cache.offset:
                tail = cache.previous.get("pending")
                if tail is None or tail.size(1) != cache.offset % self.rate:
                    raise ValueError("Incomplete compressor snapshot")
                rows = torch.cat((tail, rows), 1)
            count = rows.size(1) // self.rate
            end = count * self.rate
            if cache is not None:
                cache.current["pending"] = rows[:, end:].clone()
            blocks = rows[:, :end].unflatten(1, (count, self.rate))
            features, logits = blocks.chunk(2, -1)
            pooled = (features * logits.softmax(2)).sum(2)
        return self.norm(pooled.to(inputs.dtype))


class DeepSeekCSA2(nn.Module):
    """Joint softmax over an exact local window and selected compressed rows.

    Use role='source' for independent operation or to publish an index to
    later layers. 'refine' gathers the published shortlist before scoring,
    and 'reuse' reads the current winner IDs. All roles project fresh local
    vectors and low-rank queries. Supply index_losses during training for
    gradients to the discrete router through a detached attention teacher.
    """

    def __init__(
        self, dim: int, heads: int, *, rank: int, rotary_dim: int, window: int,
        rate: int, top_k: int, index_heads: int, groups: int = 1,
        candidate_block_size: int = 16, candidate_blocks: int = 4,
        role: Literal["source", "refine", "reuse"] = "source",
        base: float = 40000.0, scale: float = 1.0, yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads, rank, rotary_dim, window, rate, top_k, index_heads,
               groups, candidate_block_size, candidate_blocks) < 1:
            raise ValueError("Expected positive CSA2 dimensions and budgets")
        if dim % heads or heads % groups or rotary_dim > dim // heads or rotary_dim % 2:
            raise ValueError("Invalid CSA2 grouping or rotary dimension")
        if role not in ("source", "refine", "reuse"):
            raise ValueError("Unknown compressed attention role")
        self.heads, self.width, self.groups = heads, dim // heads, groups
        self.role, self.rate = role, rate
        self.window, self.top_k, self.index_heads = window, top_k, index_heads
        self.block, self.budget = candidate_block_size, candidate_blocks
        self.rotary_dim = rotary_dim
        self.rope = RotaryEmbedding(rotary_dim, base, scale, yarn)
        self.query_down = nn.Linear(dim, rank, bias=False)
        self.query_norm = RMSNorm(rank)
        self.query_up = nn.Linear(rank, dim, bias=False)
        self.local = nn.Linear(dim, self.width, bias=False)
        self.local_norm = RMSNorm(self.width)
        if role == "source":
            self.compressor = GroupCompressor(dim, self.width, rate)
            self.index_key = nn.Linear(self.width, self.width, bias=False)
            self.index_norm = RMSNorm(self.width)
        if role != "reuse":
            self.index_query = nn.Linear(rank, index_heads * self.width, bias=False)
            self.index_weight = nn.Linear(dim, index_heads, bias=False)
        self.sink = nn.Parameter(torch.zeros(heads))
        self.output_down = nn.Parameter(
            torch.randn(groups, dim // groups, rank) * (dim // groups) ** -0.5
        )
        self.output = nn.Linear(groups * rank, dim, bias=False)

    def _rotate(self, x: Tensor, start: int, step: int = 1, *, inverse: bool = False) -> Tensor:
        """Rotate trailing channels at token or compression-group coordinates."""
        if not x.size(-2):
            return x
        tail = self.rope(x[..., -self.rotary_dim:], start, stride=step, inverse=inverse)
        return torch.cat((x[..., :-self.rotary_dim], tail), -1)

    def _source(self, inputs: Tensor, cache: LayerCache | None, offset: int) -> tuple[Tensor, Tensor]:
        """Project index keys from unrotated compressed rows exactly once."""
        latent = self.compressor(inputs, cache)
        keys = self.index_norm(self.index_key(latent))
        first = offset // self.rate * self.rate
        memory = self._rotate(latent, first, self.rate)
        keys = self._rotate(keys, first, self.rate)
        if cache is not None:
            if offset:
                for name in ("compressed", "index_keys"):
                    if name not in cache.previous or cache.previous[name].size(1) != offset // self.rate:
                        raise ValueError("Invalid compressed prefix length")
                memory = torch.cat((cache.previous["compressed"], memory), 1)
                keys = torch.cat((cache.previous["index_keys"], keys), 1)
            cache.current.update(compressed=memory, index_keys=keys)
        return memory, keys

    def _route(
        self, query: Tensor, probe: Tensor, weights: Tensor, memory: Tensor, keys: Tensor,
        allowed: Tensor | None, losses: list[Tensor] | None,
    ) -> tuple[Tensor, Tensor]:
        """Rank reachable rows and translate shortlist offsets back to global IDs."""
        visible = keys if allowed is None else gather_units(keys, allowed)
        scores = LightningIndexer.score(probe, visible, weights)
        if losses is not None and scores.size(1):
            with torch.no_grad():
                teacher_k = memory if allowed is None else gather_units(memory, allowed)
                logits = (query.float() @ teacher_k.float().transpose(1, 2)) * self.width ** -0.5
                teacher = logits.softmax(-1).mean(1)
            losses.append(index_kl(scores, teacher))
        chosen = top_indices(scores, self.top_k)
        if allowed is None:
            allowed = candidate_positions(scores, self.block, self.budget)
        else:
            chosen = allowed.gather(1, chosen)
        return allowed, chosen.sort(-1).values

    def forward(
        self, inputs: Tensor, cache: LayerCache | None = None, *,
        context: CSA2Context | None = None, index_losses: list[Tensor] | None = None,
    ) -> Tensor:
        """Read a suffix without storing duplicate compressed caches on follower layers."""
        batch, length, _ = inputs.shape
        offset = cache.offset if cache is not None else 0
        shared = None if context is None else context.history
        if self.role == "source":
            memory, keys = self._source(inputs, cache, offset)
        else:
            if (shared is None or shared.offset != offset or shared.rate != self.rate
                    or len(shared.selected) != length or shared.memory.size(0) != batch
                    or shared.memory.size(2) != self.width):
                raise ValueError("CSA2 requires a matching source earlier in this stack pass")
            memory, keys = shared.memory, shared.keys

        low = self.query_norm(self.query_down(inputs))
        q = self.query_up(low).unflatten(-1, (self.heads, self.width))
        q = self._rotate(q.transpose(1, 2), offset)
        if self.role != "reuse":
            probes = self.index_query(low).unflatten(-1, (self.index_heads, self.width))
            probes = self._rotate(probes.transpose(1, 2), offset)
            weights = self.index_weight(inputs)
        raw = self._rotate(self.local_norm(self.local(inputs)), offset)
        if cache is not None:
            if offset:
                tail = cache.previous.get("local")
                if tail is None or tail.size(1) != min(offset, self.window - 1):
                    raise ValueError("Invalid CSA2 local window")
                raw = torch.cat((tail, raw), 1)
            cache.current["local"] = raw[:, max(0, raw.size(1) - self.window + 1):].clone()

        candidates, selected, outputs = [], [], []
        sink = self.sink.float()[None, :, None].expand(batch, -1, -1)
        for t in range(length):
            count = (offset + t + 1) // self.rate
            if self.role == "reuse":
                chosen = shared.selected[t]
            else:
                allowed = None if self.role == "source" else shared.candidates[t]
                allowed, chosen = self._route(
                    q[:, :, t], probes[:, :, t], weights[:, t], memory[:, :count],
                    keys[:, :count], allowed, index_losses,
                )
                candidates.append(allowed)
                selected.append(chosen)
            # A group that closes at this very token is eligible immediately.
            past = gather_units(memory[:, :count], chosen)
            end = raw.size(1) - length + t + 1
            rows = torch.cat((raw[:, max(0, end - self.window):end], past), 1)
            logits = (q[:, :, t] @ rows.transpose(1, 2)).float() * self.width ** -0.5
            probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
            outputs.append(probs.to(rows.dtype) @ rows)

        mixed = self._rotate(torch.stack(outputs, 2), offset, inverse=True)
        grouped = mixed.transpose(1, 2).reshape(batch, length, self.groups, -1)
        result = torch.einsum("btgd,gdr->btgr", grouped, self.output_down)
        if context is not None and self.role != "reuse":
            context.history = CompressedHistory(
                offset, self.rate, memory, keys, tuple(candidates), tuple(selected),
            )
        return self.output(result.flatten(2))
