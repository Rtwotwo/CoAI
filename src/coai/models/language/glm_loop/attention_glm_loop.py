"""Sparse, dual-bank MLA for the GLM-5.4 text loop.

https://docs.z.ai/guides/llm/glm-5.4
https://raw.githubusercontent.com/sgl-project/sglang/refs/pull/60922/head/python/sglang/srt/layers/attention/dsa/dsa_indexer.py
https://raw.githubusercontent.com/vllm-project/vllm/refs/pull/77220/head/vllm/models/glm_loop/nvidia/attention.py
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....nn.attention.latent import absorbed_mla
from ....nn.attention.sparse.indexed import LightningIndexer, top_indices
from ..deepseek_v3 import DeepseekV3Attention
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3BaseRotary
from .configuration_glm_loop import GlmLoopConfig


class Window(NamedTuple):
    """Per-query addresses in original history and in compact visit storage."""

    physical: Tensor
    packed: Tensor
    prefix_width: int


def local_window(visible: Tensor, active: Tensor, offset: int, width: int) -> Window:
    """Keep the last W real keys, including the query, even across padding gaps."""
    batch, steps, length = visible.shape
    slots = torch.arange(length, device=visible.device).expand_as(visible)
    recent = slots.masked_fill(~visible, -1).topk(min(width, length), dim=-1).values.flip(-1)
    prefix = min(offset, width)
    if not offset:
        return Window(recent, recent, 0)

    # Prefix vectors are right aligned in a bounded bank. Newly projected
    # suffix vectors still include every physical slot until the next commit.
    ranks = active.long().cumsum(-1)
    rank = ranks.gather(1, recent.clamp_min(0).flatten(1)).view(batch, steps, -1)
    old = prefix - 1 + rank - ranks[:, offset - 1, None, None]
    packed = torch.where(recent < offset, old, recent - offset + prefix)
    return Window(recent, packed.masked_fill(recent < 0, -1), prefix)


def _gather(memory: Tensor, indices: Tensor) -> Tensor:
    """Materialize only selected [batch, query, top-k, rank+rope] rows."""
    rows = torch.arange(memory.size(0), device=memory.device)[:, None, None]
    return memory[rows, 0, indices.clamp_min(0)]


class _Indexer(nn.Module):
    """Rectified DSA scorer with a low-rank query and a normalized shared key."""

    def __init__(self, config: GlmLoopConfig):
        super().__init__()
        self.config = config
        self.wq_b = nn.Linear(config.q_lora_rank, config.index_n_heads * config.index_head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, config.index_head_dim, bias=False)
        self.k_norm = nn.LayerNorm(config.index_head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False)

    def _rotate(self, x, phases):
        # Index heads put adjacent rotary pairs first. MLA puts them last.
        width = self.config.qk_rope_head_dim
        pairs = torch.cat((x[..., :width:2], x[..., 1:width:2]), dim=-1)
        rotated = DeepseekV3BaseRotary.apply_rotation(pairs, phases)
        return torch.cat((rotated, x[..., width:]), dim=-1)

    @torch.no_grad()
    def forward(self, states, latent, phases, visible, prefix):
        # Hard integer selection has no derivative in the language loss.
        cfg = self.config
        query = self.wq_b(latent).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
        query = self._rotate(query.transpose(1, 2), phases)
        keys = self._rotate(self.k_norm(self.wk(states))[:, None], phases)
        offset = visible.size(-1) - states.size(1)
        if offset:
            keys = DeepseekV3Attention._extend(keys, prefix.get("index_keys"), offset)
        weights = self.weights_proj(states)
        indices = []
        for t in range(states.size(1)):
            scores = LightningIndexer.score(query[:, :, t], keys[:, 0], weights[:, t])
            allowed = visible[:, t]
            ids = top_indices(scores.masked_fill(~allowed, -torch.inf), cfg.index_topk)
            indices.append(ids.masked_fill(~allowed.gather(1, ids), -1))
        return torch.stack(indices, dim=1), keys


class GlmLoopAttention(DeepseekV3Attention):
    """Project fresh KV every visit. Reuse integer routes across the loop."""

    def __init__(self, config: GlmLoopConfig, index: int):
        super().__init__(config, index)
        # SGLang's GLM MLA uses the configured epsilon for both projections.
        self.q_a_layernorm.epsilon = self.kv_a_layernorm.epsilon = config.rms_norm_eps
        self.indexer = _Indexer(config) if config.indexer_types[index] == "full" else None

    def forward(
        self, states, phases, *, prefix, visible, routes, repeated, first_bank, window, output_attentions,
    ):
        cfg = self.config
        batch, steps, length = visible.shape
        offset = length - steps
        latent = self.q_a_layernorm(self.q_a_proj(states))
        query = self.q_b_proj(latent).unflatten(-1, (cfg.num_attention_heads, cfg.qk_head_dim))
        content, rotary = query.transpose(1, 2).split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), -1)
        query = torch.cat((content, self._rotate(rotary, phases)), -1)
        snapshot = {}
        if not repeated and self.indexer is not None:
            routes, snapshot["index_keys"] = self.indexer(states, latent, phases, visible, prefix)

        memory = self.project_latent(states, phases)
        if offset:
            previous = window.prefix_width if window is not None else offset
            memory = self._extend(memory, prefix.get("latent"), previous)
        if window is None:
            selected = _gather(memory, routes)
            snapshot["latent"] = memory
            columns = routes
            columns_count = length
        else:
            local = _gather(memory, window.packed)
            # Copy just the last query's window so a long prefill allocation
            # cannot stay alive through a view held by the cache.
            snapshot["latent"] = local[:, -1:].masked_fill(window.physical[:, -1:, :, None] < 0, 0.)
            selected = torch.cat((_gather(first_bank, routes), local), dim=2)
            # Distinct columns preserve overlapping global and local tokens.
            second = torch.where(window.physical >= 0, window.physical + length, -1)
            columns = torch.cat((routes, second), dim=-1)
            columns_count = 2 * length

        # Each query has its own sparse memory. Flattening B and Q lets the
        # shared MLA kernel absorb the key matrix and normalize both banks once.
        count = batch * steps
        context, probs = absorbed_mla(
            query.transpose(1, 2).reshape(count, cfg.num_attention_heads, 1, -1),
            selected.reshape(count, 1, selected.size(2), -1), self.kv_b_proj.weight,
            content_dim=cfg.qk_nope_head_dim, scale=self.scaling,
            visible=columns.ge(0).reshape(count, 1, 1, -1), backend=cfg.attention_backend,
            dropout_p=cfg.attention_dropout if self.training else 0.,
            output_attentions=output_attentions,
        )
        if probs is not None:
            weights = probs.view(batch, steps, cfg.num_attention_heads, -1).transpose(1, 2)
            positions = columns[:, None].clamp_min(0).expand_as(weights)
            probs = weights.new_zeros(*weights.shape[:-1], columns_count).scatter_add(-1, positions, weights)
        return self.o_proj(context.reshape(batch, steps, -1)), snapshot, routes, probs
