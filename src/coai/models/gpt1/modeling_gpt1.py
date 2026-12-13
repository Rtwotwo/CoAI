"""Original GPT decoder with post-residual LayerNorm and tied token weights."""
# GPT reference: https://github.com/openai/finetune-transformer-lm

import torch
from torch import nn
from torch.nn import functional as F

from ...modeling_causal import CausalBackbone, CausalLanguageModel, history, validate_suffix, visibility
from ..gpt2.modeling_gpt2 import GPT2Conv1D
from .configuration_gpt1 import GPT1Config


class GPT1Attention(nn.Module):
    """Compute causal multi-head attention with the original Conv1D weight orientation."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.c_attn = GPT2Conv1D(config.dim, 3 * config.dim, 0.02)
        self.c_proj = GPT2Conv1D(config.dim, config.dim, 0.02)
        self.dropout = nn.Dropout(config.dropout)
        self.attn_dropout = nn.Dropout(config.attention_dropout)

    def forward(self, x, cache):
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for part in self.c_attn(x).chunk(3, -1))
        k, v = history(k, v, cache, None)
        logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
        weights = logits.float().masked_fill(~visibility(q, k), -torch.inf).softmax(-1)
        context = self.attn_dropout(weights.to(v.dtype)) @ v
        return self.dropout(self.c_proj(context.transpose(1, 2).flatten(2)))


class GPT1MLP(nn.Module):
    """Match the original OpenAI GPT tanh approximation between affine projections."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = GPT2Conv1D(config.dim, config.hidden_dim, 0.02)
        self.c_proj = GPT2Conv1D(config.hidden_dim, config.dim, 0.02)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class GPT1Block(nn.Module):
    """Normalize after each residual addition. No extra norm follows the stack."""

    def __init__(self, config):
        super().__init__()
        self.attn = GPT1Attention(config)
        self.ln_1 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.mlp = GPT1MLP(config)
        self.ln_2 = nn.LayerNorm(config.dim, eps=config.norm_eps)

    def forward(self, x, cache=None):
        x = self.ln_1(x + self.attn(x, cache))
        return self.ln_2(x + self.mlp(x))


class GPT1Model(CausalBackbone):
    """Original learned token and position embeddings with a causal Transformer stack."""

    config_class = GPT1Config

    def __init__(self, config):
        super().__init__(config)
        self.tokens_embed = nn.Embedding(config.vocab_size, config.dim)
        self.positions_embed = nn.Embedding(config.max_positions, config.dim)
        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList(GPT1Block(config) for _ in range(config.layers))
        nn.init.normal_(self.tokens_embed.weight, std=0.02)
        nn.init.normal_(self.positions_embed.weight, std=0.02)

    @property
    def blocks(self):
        return self.h

    @property
    def embedding(self):
        return self.tokens_embed

    def run(self, tokens, offset, caches):
        validate_suffix(tokens, offset, self.config.max_positions)
        ids = torch.arange(tokens.size(1), device=tokens.device) + offset
        hidden = self.drop(self.tokens_embed(tokens) + self.positions_embed(ids))
        for i, layer in enumerate(self.h):
            hidden = layer(hidden, None if caches is None else caches[i])
        return hidden


class GPT1ForCausalLM(CausalLanguageModel):
    """Tie vocabulary readout to the token table as in OpenAI GPT."""

    config_class = GPT1Config

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT1Model(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.tokens_embed.weight

    @property
    def backbone(self):
        return self.transformer
