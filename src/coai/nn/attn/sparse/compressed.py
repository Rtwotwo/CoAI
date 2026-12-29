"""Overlapping sparse and non-overlapping high-compression shared-KV attention."""
# Related compressed attention designs at https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...layers import RMSNorm, RotaryEmbedding, YaRN
from .indexed import LightningIndexer, index_kl, top_indices
from .selection import gather_units


class CompressedAttention(nn.Module):
    """Combine exact local rows with block summaries in a shared key-value space.

    Sparse mode pools adjacent blocks with distinct learned offsets for the
    previous and current block. Exhaustive mode pools a single block and
    reads every completed summary. Rotary coordinates occupy the trailing
    channels. Inverse rotation after the attention read expresses that part
    of the update in the query's local frame.
    """

    def __init__(
        self, dim: int, heads: int, *, window: int, rate: int, rotary_dim: int,
        top_k: int, index_heads: int, groups: int, rank: int, sparse: bool,
        base: float = 10000., scale: float = 1., yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads, window, rate, top_k, index_heads, groups, rank, rotary_dim) < 1:
            raise ValueError("Expected positive compressor and output geometry")
        if dim % heads or heads % groups or rotary_dim > dim // heads:
            raise ValueError("Invalid head grouping or rotary slice")
        self.heads, self.width, self.rotary_dim = heads, dim // heads, rotary_dim
        self.rate, self.window, self.top_k = rate, window, top_k
        self.groups, self.sparse = groups, sparse
        self.query = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, self.width, bias=False)
        self.q_norm, self.kv_norm = RMSNorm(self.width), RMSNorm(self.width)
        self.rope = RotaryEmbedding(rotary_dim, base, scale, yarn)
        self.features = nn.Linear(dim, self.width, bias=False)
        self.gates = nn.Linear(dim, self.width, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(rate * (2 if sparse else 1), self.width))
        self.summary_norm = RMSNorm(self.width)
        self.indexer = LightningIndexer(dim, index_heads, self.width, key_dim=self.width) if sparse else None
        self.sinks = nn.Parameter(torch.zeros(heads))
        self.low_rank = nn.Parameter(torch.randn(groups, dim // groups, rank) * (dim // groups) ** -0.5)
        self.output = nn.Linear(groups * rank, dim, bias=False)

    def _rotate(self, tensor: Tensor, offset: int, *, inverse: bool = False, stride: int = 1) -> Tensor:
        """Rotate just the positional channels, including strided summary coordinates."""
        leading = tensor[..., :-self.rotary_dim]
        trailing = self.rope(tensor[..., -self.rotary_dim:], offset, inverse=inverse, stride=stride)
        return torch.cat((leading, trailing), -1)

    def _pool(self, inputs: Tensor, offset: int, cache: LayerCache | None) -> Tensor:
        """Finish pending blocks and retain at most one prior block plus a remainder."""
        rows = torch.cat((self.features(inputs), self.gates(inputs)), -1)
        start = offset // self.rate
        if cache is not None and offset:
            rows = torch.cat((cache.previous["pending"], rows), 1)
        carry = int(self.sparse and start > 0)
        completed = rows.size(1) // self.rate
        pooled = []
        for i in range(carry, completed):
            first = i - int(self.sparse and i > 0)
            block = rows[:, first * self.rate:(i + 1) * self.rate]
            features, scores = block.chunk(2, -1)
            scores = scores.float() + self.position_bias[-block.size(1):].float()
            pooled.append((features * scores.softmax(1).to(features.dtype)).sum(1))
        if pooled:
            summaries = self.summary_norm(torch.stack(pooled, 1))
            summaries = self._rotate(summaries, start * self.rate, stride=self.rate)
        else:
            summaries = rows.new_empty(rows.size(0), 0, self.width)
        if cache is not None:
            if offset:
                summaries = torch.cat((cache.previous["summaries"], summaries), 1)
            retain = max(0, completed - int(self.sparse)) * self.rate
            cache.current["pending"] = rows[:, retain:].clone()
            cache.current["summaries"] = summaries
        return summaries

    def forward(
        self, inputs: Tensor, cache: LayerCache | None = None, *,
        index_losses: list[Tensor] | None = None,
    ) -> Tensor:
        """Score only complete summaries visible at each query's absolute coordinate."""
        offset = 0 if cache is None else cache.offset
        queries = self.query(inputs).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        queries = self._rotate(self.q_norm(queries), offset)
        raw = self._rotate(self.kv_norm(self.kv(inputs)), offset)
        if cache is not None:
            if offset:
                raw = torch.cat((cache.previous["local"], raw), dim=1)
            cache.current["local"] = raw[:, max(0, raw.size(1) - self.window + 1):].clone()
        prefix = raw.size(1) - inputs.size(1)
        summaries = self._pool(inputs, offset, cache)
        if self.indexer is not None:
            probes = self.indexer.query(inputs).unflatten(-1, (self.indexer.heads, self.width))
            weights = self.indexer.weights(inputs)
            # Use the compressed space as the index input. Its projection is
            # independent of the main attention scores.
            keys = self.indexer.norm(self.indexer.key(summaries))
        outputs = []
        for t in range(inputs.size(1)):
            count = (offset + t + 1) // self.rate
            history = summaries[:, :count]
            query = queries[:, :, t]
            if self.indexer is not None and count:
                scores = self.indexer.score(probes[:, t], keys[:, :count], weights[:, t])
                if index_losses is not None:
                    with torch.no_grad():
                        logits = (query @ history.transpose(1, 2)) * self.width ** -0.5
                        teacher = logits.float().softmax(-1).mean(1)
                    index_losses.append(index_kl(scores, teacher))
                history = gather_units(history, top_indices(scores, self.top_k))
            stop = prefix + t + 1
            candidates = torch.cat((history, raw[:, max(0, stop - self.window):stop]), 1)
            logits = (query @ candidates.transpose(1, 2)).float() * self.width ** -0.5
            sinks = self.sinks.float()[None, :, None].expand(inputs.size(0), -1, -1)
            probs = torch.cat((logits, sinks), -1).softmax(-1)[..., :-1]
            outputs.append(probs.to(candidates.dtype) @ candidates)
        mixed = self._rotate(torch.stack(outputs, 2), offset, inverse=True)
        grouped = mixed.transpose(1, 2).reshape(*inputs.shape[:2], self.groups, -1)
        factors = torch.einsum("btgd,gdr->btgr", grouped, self.low_rank)
        return self.output(factors.flatten(2))
