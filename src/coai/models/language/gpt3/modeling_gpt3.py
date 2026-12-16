"""GPT-3 paper pattern with alternating full and locally banded self-attention.

Brown et al. describe alternating attention in section 2.1 of arXiv:2005.14165.
The exact local bandwidth and checkpoint layout are experimental settings here.
"""
# GPT-3 reference: https://arxiv.org/abs/2005.14165

import math

import torch
from torch import nn
from torch.nn import functional as F

from ....modeling_causal import CausalBackbone, CausalLanguageModel, history, validate_suffix, visibility
from .configuration_gpt3 import GPT3Config


class GPT3Attention(nn.Module):
    """Run global SDPA or tile queries and gather just the reachable band of keys."""

    def __init__(self, config, index):
        super().__init__()
        self.window = config.window if config.local(index) else None
        self.tile = config.block_size
        self.heads = config.heads
        self.qkv = nn.Linear(config.dim, 3 * config.dim)
        self.proj = nn.Linear(config.dim, config.dim)
        self.attention_dropout = config.attention_dropout
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, cache=None):
        """Align the first incoming query with the token following the retained prefix."""
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        k, v = history(k, v, cache, self.window)
        probability = self.attention_dropout if self.training else 0.0
        past = k.size(2) - q.size(2)
        if self.window is None:
            mixed = F.scaled_dot_product_attention(
                q, k, v, is_causal=past == 0, attn_mask=visibility(q, k) if past else None,
                dropout_p=probability,
            )
        else:
            outputs = []
            for start in range(0, q.size(2), self.tile):
                query = q[:, :, start:start + self.tile]
                left = max(0, past + start + 1 - self.window)
                right = past + start + query.size(2)
                keys = k[:, :, left:right]
                selected = visibility(query, keys, self.window)
                outputs.append(F.scaled_dot_product_attention(
                    query, keys, v[:, :, left:right], attn_mask=selected, dropout_p=probability,
                ))
            mixed = torch.cat(outputs, 2)
        return self.dropout(self.proj(mixed.transpose(1, 2).flatten(2)))


class GPT3Block(nn.Module):
    """Pre-normalized attention and feed-forward residual updates."""

    def __init__(self, config, index):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.attn = GPT3Attention(config, index)
        self.norm2 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(config.dim, config.hidden_dim), nn.GELU(approximate="tanh"),
            nn.Linear(config.hidden_dim, config.dim), nn.Dropout(config.dropout),
        )
        for projection in (self.attn.qkv, self.attn.proj, self.mlp[0], self.mlp[2]):
            std = 0.02 / math.sqrt(2 * config.layers) if projection in (self.attn.proj, self.mlp[2]) else 0.02
            nn.init.normal_(projection.weight, std=std)
            nn.init.zeros_(projection.bias)

    def forward(self, x, cache=None):
        x = x + self.attn(self.norm1(x), cache)
        return x + self.mlp(self.norm2(x))


class GPT3Model(CausalBackbone):
    """Global layers retain all keys while local layers evict older entries."""

    config_class = GPT3Config

    def __init__(self, config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.positions = nn.Embedding(config.max_positions, config.dim)
        self.blocks = nn.ModuleList(GPT3Block(config, i) for i in range(config.layers))
        self.drop = nn.Dropout(config.dropout)
        self.norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)

    def run(self, tokens, offset, caches):
        validate_suffix(tokens, offset, self.config.max_positions)
        ids = torch.arange(tokens.size(1), device=tokens.device) + offset
        x = self.drop(self.embedding(tokens) + self.positions(ids))
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.norm(x)


class GPT3ForCausalLM(CausalLanguageModel):
    """Autoregressive language modeling and few-shot prompt completion."""

    config_class = GPT3Config

    def __init__(self, config):
        super().__init__(config)
        self.backbone = GPT3Model(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
