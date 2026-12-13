"""Block routing with multi-head max scoring and a single shared KV vector."""
# MiniMax MSA2 reference: https://github.com/MiniMax-AI/MSA

import torch
from torch import Tensor, nn

from ...cache import LayerCache
from ...layers import RMSNorm, RotaryEmbedding, YaRN
from .indexed import index_kl, top_indices
from .selection import gather_units


def msa2_block_scores(probes: Tensor, summaries: Tensor, pools_per_block: int) -> Tensor:
    """Reduce index scores over heads and pooled positions within each block.

    Accept [batch, heads, time, channels] probes and [batch, pools, channels]
    pooled keys. Only complete groups belong here. The caller enforces causal
    visibility before choosing historical blocks.
    """
    if probes.ndim != 4 or summaries.ndim != 3 or pools_per_block < 1:
        raise ValueError("Invalid MSA2 probe or summary layout")
    if probes.size(0) != summaries.size(0) or probes.size(-1) != summaries.size(-1):
        raise ValueError("Inconsistent MSA2 batch or channel count")
    count, remainder = divmod(summaries.size(1), pools_per_block)
    if remainder:
        raise ValueError("Block ranking requires complete pooling groups")
    products = probes @ summaries[:, None].transpose(-2, -1)
    scores = products.unflatten(-1, (count, pools_per_block)).amax((1, 4))
    return scores.float() * probes.size(-1) ** -0.5


class MiniMaxSparseAttention2(nn.Module):
    """MSA2-style two-branch attention with learned index compression.

    A single content vector serves each query head. Its rotary slice is
    used only for scoring. The value read is the unrotated content slice.
    Every query includes its partial current block and selects at most
    top_k - 1 older complete blocks. The optional index input may come
    from an earlier layer's pre-FFN stream.
    """

    def __init__(
        self, dim: int, heads: int, *, block_size: int, pool_size: int, top_k: int,
        rotary_dim: int, index_heads: int, base: float = 10000.0, scale: float = 1.0,
        yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(heads, block_size, pool_size, top_k, index_heads, rotary_dim) < 1:
            raise ValueError("All MSA dimensions and budgets must be positive")
        if dim % heads or block_size % pool_size or rotary_dim >= dim // heads:
            raise ValueError("Expected divisible heads, whole pooling windows and nonempty values")
        self.width, self.heads = dim // heads, heads
        self.rotary_dim, self.index_heads = rotary_dim, index_heads
        self.block, self.pool, self.top_k = block_size, pool_size, top_k
        self.rope = RotaryEmbedding(rotary_dim, base, scale, yarn)
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, self.width, bias=False)
        self.index_norm = RMSNorm(dim)
        self.iq = nn.Linear(dim, index_heads * self.width, bias=False)
        self.ik = nn.Linear(dim, self.width, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.width), RMSNorm(self.width)
        self.pool_score = nn.Linear(dim, 1, bias=False)
        self.out = nn.Linear(heads * (self.width - rotary_dim), dim, bias=False)

    def _summaries(
        self, source: Tensor, offset: int, cache: LayerCache | None,
    ) -> tuple[Tensor, Tensor]:
        """Compress finished index windows once, carrying only the incomplete tail."""
        source = self.index_norm(source)
        probe = self.iq(source).unflatten(-1, (self.index_heads, self.width)).transpose(1, 2)
        probe = self.rope(self.q_norm(probe), offset)
        keys = self.rope(self.k_norm(self.ik(source)), offset)
        entries = torch.cat((keys, self.pool_score(source)), -1)
        if cache is not None and offset:
            entries = torch.cat((cache.previous["index_tail"], entries), dim=1)
        count = entries.size(1) // self.pool
        split = count * self.pool
        chunks = entries[:, :split].unflatten(1, (count, self.pool))
        weights = chunks[..., -1:].float().softmax(2).to(keys.dtype)
        pooled = (chunks[..., :-1] * weights).sum(2)
        if cache is not None:
            if offset:
                pooled = torch.cat((cache.previous["pooled_index"], pooled), 1)
            cache.current["pooled_index"] = pooled
            cache.current["index_tail"] = entries[:, split:].clone()
        return probe, pooled

    def forward(
        self, inputs: Tensor, cache: LayerCache | None = None, *,
        index_inputs: Tensor | None = None, index_losses: list[Tensor] | None = None,
    ) -> Tensor:
        """Read raw rows of selected blocks and train the indexer with optional KL."""
        offset = 0 if cache is None else cache.offset
        query = self.q(inputs).unflatten(-1, (self.heads, self.width)).transpose(1, 2)
        query = self.rope(query, offset)
        memory = self.rope(self.kv(inputs), offset)
        if cache is not None:
            memory = cache.append("shared_kv", memory)
        source = inputs if index_inputs is None else index_inputs
        if source.shape != inputs.shape:
            raise ValueError("Earlier index features must align with the current suffix")
        probes, pooled = self._summaries(source, offset, cache)
        per_block = self.block // self.pool
        offsets = torch.arange(self.block, device=inputs.device)
        scale = self.width ** -0.5
        outputs = []
        for t in range(inputs.size(1)):
            absolute = offset + t
            blocks = absolute // self.block
            split = blocks * self.block
            local = memory[:, split:absolute + 1]
            current = query[:, :, t]
            if blocks:
                scores = msa2_block_scores(
                    probes[:, :, t:t + 1], pooled[:, :blocks * per_block], per_block,
                ).squeeze(1)
                choices = top_indices(scores, self.top_k - 1)
                positions = (choices[..., None] * self.block + offsets).flatten(1)
                selected = torch.cat((gather_units(memory, positions), local), 1)
                if index_losses is not None:
                    with torch.no_grad():
                        teacher = (current @ memory[:, :split].transpose(1, 2)) * scale
                        mass = teacher.float().softmax(-1).mean(1).unflatten(-1, (blocks, self.block)).sum(-1)
                    index_losses.append(index_kl(scores, mass))
            else:
                selected = local
            weights = (current @ selected.transpose(1, 2) * scale).float().softmax(-1)
            outputs.append(weights.to(memory.dtype) @ selected[..., self.rotary_dim:])
        return self.out(torch.stack(outputs, 1).flatten(2))
