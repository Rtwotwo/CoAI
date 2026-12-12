"""Causal token, block and compressed-memory routing in pure PyTorch."""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention

from ..cache import LayerCache
from ..layers import RotaryEmbedding, YaRN

Route = Literal["dsa", "block", "csa", "hca"]


class RoutedAttention(nn.Module):
    """Reference multi-query attention over local and selected historical KV.

    DSA ranks individual tokens. Block routing ranks summaries but retrieves
    raw tokens. CSA retrieves selected summaries; HCA reads every summary.
    Local KV stays uncompressed. Scores also bias selected logits so the
    router can learn without a separate indexer distillation objective.
    This implementation prioritizes auditable causality over throughput.
    """

    def __init__(self, dim: int, heads: int, mode: Route, window: int, block_size: int,
                 top_k: int, base: float = 10000.0, scale: float = 1.0,
                 reuse: bool = False, yarn: YaRN | None = None):
        super().__init__()
        if min(heads, window, block_size, top_k) < 1 or dim % heads:
            raise ValueError("Invalid routing dimensions")
        if mode not in ("dsa", "block", "csa", "hca") or (reuse and mode != "csa"):
            raise ValueError("Only CSA supports shared routing")
        self.width, self.heads = dim // heads, heads
        self.mode, self.window, self.top_k = mode, window, top_k
        self.size = 1 if mode == "dsa" else block_size
        self.rope = RotaryEmbedding(self.width, base, scale, yarn)
        self.query = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * self.width, bias=False)
        self.pool = nn.Linear(dim, 2 * self.width, bias=False) if mode in ("csa", "hca") else None
        self.indexer = None if reuse or mode == "hca" else nn.Linear(dim, 2 * self.width, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.reuse = reuse

    def forward(self, inputs: Tensor, routes: list[Tensor] | None = None,
                cache: LayerCache | None = None) -> Tensor:
        """Read or populate per-position indices owned by one decoder pass.

        A follower reuses only integer choices. Its KV projections and pooled
        values remain layer-specific. Never retain routes across batches.
        """
        batch, suffix, _ = inputs.shape
        offset = cache.offset if cache is not None else 0
        length = offset + suffix
        if self.reuse and (routes is None or len(routes) != suffix):
            raise ValueError("CSA reuse requires routes from a preceding leader")
        if not self.reuse and routes is not None:
            routes.clear()
        query = self.rope(self.query(inputs).unflatten(-1, (self.heads, -1)).transpose(1, 2), offset)
        key, value = self.kv(inputs).chunk(2, -1)
        memory = torch.cat((self.rope(key, offset), value), -1)
        if cache is not None:
            memory = cache.append("memory", memory)
        complete = length // self.size * self.size
        if self.pool is not None:
            gates = self.pool(inputs)
            if cache is not None:
                gates = cache.append("gates", gates)
            gates = gates[:, :complete].unflatten(1, (-1, self.size))
            chunks = memory[:, :complete].unflatten(1, (-1, self.size))
            summaries = (gates.float().softmax(2).to(chunks.dtype) * chunks).sum(2)
        if self.indexer is not None:
            probes, addresses = self.indexer(inputs).chunk(2, -1)
            # Repeated tokens can have identical content but distinct rotary
            # keys. Rank them in the same coordinates as attention rather
            # than letting tiny shape-dependent GEMM errors break content ties.
            probes = self.rope(probes, offset)
            addresses = self.rope(addresses, offset)
            if cache is not None:
                addresses = cache.append("addresses", addresses)
            addresses = addresses[:, :complete].unflatten(1, (-1, self.size)).mean(2)

        rows = torch.arange(batch, device=inputs.device)[:, None]
        offsets = torch.arange(self.size, device=inputs.device)
        outputs = []
        for step in range(suffix):
            # Round down so a partially visible block stays entirely local.
            end = offset + step + 1
            count = max(0, end - self.window) // self.size
            local = memory[:, count * self.size:end]
            bias = None
            if self.mode == "hca":
                history = summaries[:, :count]
            else:
                if self.reuse:
                    indices = routes[step]
                else:
                    scores = (probes[:, step:step + 1] * addresses[:, :count]).sum(-1)
                    scores = scores.float() * self.width ** -0.5
                    # Stable sorting gives earlier blocks priority on exact ties.
                    indices = scores.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
                    if routes is not None:
                        routes.append(indices)
                    bias = scores.gather(1, indices)
                if self.mode == "csa":
                    history = summaries[rows, indices]
                else:
                    positions = (indices[..., None] * self.size + offsets).flatten(1)
                    history = memory[rows, positions]
                    bias = bias.repeat_interleave(self.size, dim=1)
                if bias is not None:
                    bias = torch.nn.functional.pad(bias, (0, local.size(1)))[:, None, None, :]
            keys, values = torch.cat((history, local), 1).unsqueeze(1).chunk(2, -1)
            outputs.append(scaled_dot_product_attention(
                query[:, :, step:step + 1], keys, values, attn_mask=bias,
            ))
        return self.output(torch.cat(outputs, 2).transpose(1, 2).flatten(2))
