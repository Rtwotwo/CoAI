"""GPT-OSS decoder with alternating GQA windows, softmax sinks and sparse experts.

The trainable path follows the floating-point Transformers layout. An
explicit packed_backend keeps the experts in MXFP4 for frozen inference.
The CUDA router fuses gate activation and weighted output reduction.
"""
# gpt-oss reference: https://github.com/openai/gpt-oss

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....ops.quant.mxfp4 import PackedExperts
from ....losses import router_load_balancing_loss
from ....modeling_causal import CausalBackbone, CausalLanguageModel, history, validate_suffix, visibility
from ....nn.layers import RMSNorm
from .configuration_gpt_oss import GptOssConfig


class GptOssRotary(nn.Module):
    """Apply split-half rotation using fractional YaRN frequency boundaries."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("bands", torch.arange(config.head_dim // 2), persistent=False)

    def frequencies(self):
        """Recompute from integer indices to avoid rounding frequency tables under model.half()."""
        cfg = self.config
        half = cfg.head_dim // 2
        indices = self.bands.float()
        base = cfg.rope_theta ** (-indices / half)
        if cfg.rope_factor == 1:
            return base, 1.0

        def cutoff(rotations):
            cycles = cfg.initial_context_length / (2 * math.pi * rotations)
            return half * math.log(cycles) / math.log(cfg.rope_theta)

        low, high = cutoff(cfg.beta_fast), cutoff(cfg.beta_slow)
        interpolation = ((indices - low) / (high - low)).clamp(0, 1)
        scaled = base * (1 - interpolation + interpolation / cfg.rope_factor)
        return scaled, 1 + 0.1 * math.log(cfg.rope_factor)

    def forward(self, q, k, offset):
        """Use the absolute prefix clock even if the local cache was truncated."""
        frequencies, magnitude = self.frequencies()
        t = torch.arange(q.size(2), device=q.device).float() + offset
        phase = t[:, None] * frequencies
        cos = phase.cos() * magnitude
        sin = phase.sin() * magnitude

        def rotate(x):
            left, right = x.float().chunk(2, dim=-1)
            return torch.cat((left * cos - right * sin, left * sin + right * cos), -1).to(x.dtype)

        return rotate(q), rotate(k)


class GptOssAttention(nn.Module):
    """Group queries around KV heads and normalize jointly with a zero-value sink."""

    def __init__(self, config, layer_index):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.window = None if layer_index % 2 else config.sliding_window
        self.dropout = config.attention_dropout
        self.rotary = GptOssRotary(config)
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size)
        self.sinks = nn.Parameter(torch.zeros(self.heads))

    def forward(self, hidden: Tensor, offset: int, cache=None) -> Tensor:
        batch, length, _ = hidden.shape

        def split(x):
            return x.unflatten(-1, (-1, self.width)).transpose(1, 2)

        query, key = self.rotary(split(self.q_proj(hidden)), split(self.k_proj(hidden)), offset)
        key, value = history(key, split(self.v_proj(hidden)), cache, self.window)
        groups = self.heads // self.kv_heads
        q = query.view(batch, self.kv_heads, groups, length, self.width)
        # GQA broadcasting keeps physical cache storage independent of query groups.
        scores = q @ key[:, :, None].transpose(-1, -2)
        scores = scores.flatten(1, 2).float() * self.width ** -0.5
        scores = scores.masked_fill(~visibility(query, key, self.window), -torch.inf)
        sink = self.sinks.float()[None, :, None, None].expand(batch, -1, length, -1)
        attention = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        attention = F.dropout(attention.to(value.dtype), self.dropout, self.training)
        output = attention.unflatten(1, (self.kv_heads, groups)) @ value[:, :, None]
        return self.o_proj(output.flatten(1, 2).transpose(1, 2).flatten(2))


class ExpertRoute(NamedTuple):
    """Per-token expert membership and probabilities, before and after top-k."""

    logits: Tensor
    indices: Tensor
    weights: Tensor


def gated_expert_activation(packed: Tensor, limit: float = 7.0) -> Tensor:
    """Even channels carry gates and odd channels carry shifted linear values."""
    gate = packed[..., ::2].clamp(max=limit)
    up = packed[..., 1::2].clamp(-limit, limit)
    return (up + 1) * (gate * torch.sigmoid(gate * 1.702))


class GptOssExperts(nn.Module):
    """Sparse expert dispatcher with bias terms in both affine maps."""

    def __init__(self, config):
        super().__init__()
        experts, dim, hidden = config.num_local_experts, config.hidden_size, config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(experts, dim, hidden * 2))
        self.gate_up_proj_bias = nn.Parameter(torch.zeros(experts, hidden * 2))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, dim))
        self.down_proj_bias = nn.Parameter(torch.zeros(experts, dim))
        self.limit = config.swiglu_limit
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)

    def forward(self, x: Tensor, route: ExpertRoute) -> Tensor:
        """Gather only selected rows and accumulate each weighted result in FP32."""
        output = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(self.gate_up_proj.size(0)):
            token, slot = torch.where(route.indices == expert)
            if not token.numel():
                continue
            inputs = x.index_select(0, token)
            packed = inputs @ self.gate_up_proj[expert] + self.gate_up_proj_bias[expert]
            hidden = gated_expert_activation(packed, self.limit)
            values = hidden @ self.down_proj[expert] + self.down_proj_bias[expert]
            contribution = values.float() * route.weights[token, slot, None]
            output.index_add_(0, token, contribution)
        return output.to(x.dtype)


class GptOssMoE(nn.Module):
    """Bias-enabled router with probabilities normalized over the selected experts."""

    def __init__(self, config):
        super().__init__()
        self.router = nn.Linear(config.hidden_size, config.num_local_experts)
        if config.packed_backend is None:
            self.experts = GptOssExperts(config)
        else:
            self.experts = PackedExperts(
                config.num_local_experts, config.hidden_size, config.intermediate_size,
                limit=config.swiglu_limit, backend=config.packed_backend,
            )
        self.active = config.num_experts_per_tok

    def forward(self, x, routes=None):
        tokens = x.flatten(0, 1)
        logits = self.router(tokens)
        if isinstance(self.experts, PackedExperts):
            result, indices, weights = self.experts.from_topk(tokens, logits, self.active)
            if routes is not None:
                routes.append(ExpertRoute(logits, indices, weights))
            return result.view_as(x)
        selected, indices = logits.topk(self.active, dim=1)
        route = ExpertRoute(logits, indices, selected.float().softmax(1))
        if routes is not None:
            routes.append(route)
        return self.experts(tokens, route).view_as(x)


def routing_balance(routes: list[ExpertRoute], *, token_chunk_size: int | None = None) -> Tensor:
    """Measure load and router probability across all tokens and layers."""
    if not routes:
        raise ValueError("Request routing diagnostics from a nonempty forward pass")
    # GPT-OSS diagnostics average over slots. Reuse the actual assignments,
    # including the packed dispatcher's choices at ties.
    return router_load_balancing_loss(
        [route.logits for route in routes],
        routes[0].indices.size(1),
        expert_indices=[route.indices for route in routes],
        normalize_top_k=True, token_chunk_size=token_chunk_size,
    )


class GptOssDecoderLayer(nn.Module):
    """Pre-normalize each residual branch independently."""

    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = GptOssAttention(config, index)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = GptOssMoE(config)

    def forward(self, x, offset, cache, routes):
        hidden = x + self.self_attn(self.input_layernorm(x), offset, cache)
        return hidden + self.mlp(self.post_attention_layernorm(hidden), routes)


class GptOssModel(CausalBackbone):
    """A stack of alternating local and global layers with independent experts."""

    config_class = GptOssConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(GptOssDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)

    @property
    def embedding(self):
        return self.embed_tokens

    @property
    def blocks(self):
        return self.layers

    def run(self, tokens, offset, caches, routes=None):
        validate_suffix(tokens, offset, self.config.max_position_embeddings)
        hidden = self.embed_tokens(tokens)
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, offset, None if caches is None else caches[index], routes)
        return self.norm(hidden)


class GptOssForCausalLM(CausalLanguageModel):
    """Untied vocabulary projection and optional load-balancing diagnostics."""

    config_class = GptOssConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = GptOssModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    @property
    def backbone(self):
        return self.model

    @classmethod
    def from_checkpoint(cls, directory, **options):
        """Load OpenAI or Transformers local SafeTensors shards, including MXFP4."""
        from .checkpoint import load_checkpoint

        return load_checkpoint(cls, directory, **options)

    def forward(self, tokens, *, routes=None):
        """Pass an empty list to receive per-layer routing tensors for auxiliary losses."""
        return self.lm_head(self.model.run(tokens, 0, None, routes))
