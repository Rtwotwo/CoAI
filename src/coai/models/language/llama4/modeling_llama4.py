"""Native grouped attention and sparse Llama 4 text decoder for CoAI.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py
https://arxiv.org/abs/2501.19399
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....cache_utils import DecoderCache, LayerCache
from ....modeling_causal import history
from ....nn.rotary_decoder import (
    AttentionResult,
    CausalOutput,
    DecoderRMSNorm,
    GatedMLP,
    RotaryDecoderModel,
    RotaryForCausalLM,
    next_token_loss,
)
from .configuration_llama4 import Llama4TextConfig


class Llama4TextRotaryEmbedding(nn.Module):
    """Produce FP32 adjacent-pair phases shared by all rotary layers in a call."""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        self.config = config
        # Integer bands survive .half() and .bfloat16() without rounding frequencies.
        self.register_buffer("bands", torch.arange(0, config.head_dim, 2), persistent=False)

    @property
    def inv_freq(self) -> Tensor:
        cfg = self.config
        base = 1.0 / (cfg.rope_theta ** (self.bands.float() / cfg.head_dim))
        scale = cfg.rope_scaling
        if scale is None:
            return base
        length = scale["original_max_position_embeddings"]
        low, high = scale["low_freq_factor"], scale["high_freq_factor"]
        wavelength = math.tau / base
        reduced = base / scale["factor"]
        long_waves = wavelength > length / low
        if low == high:
            # Scout Instruct has no interpolation band.
            return torch.where(long_waves, reduced, base)
        mix = (length / wavelength - low) / (high - low)
        middle = (1 - mix) * base / scale["factor"] + mix * base
        return torch.where(long_waves, reduced, torch.where(wavelength < length / high, base, middle))

    def forward(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        phases = torch.polar(torch.ones_like(angles), angles).unsqueeze(2)
        return phases, positions


def _rotate(x: Tensor, phases: Tensor) -> Tensor:
    """Pair real coordinates (0, 1), (2, 3), ... within each head."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phases).flatten(-2).to(x.dtype)


def _unit_rms(x: Tensor, eps: float) -> Tensor:
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def _visibility(
    slots: Tensor, offset: int, mask: Tensor | None, chunk: int | None, packed_positions: Tensor | None,
) -> Tensor:
    """Use physical causal slots and shift fixed chunk boundaries by leading padding only."""
    allowed = slots[None, None, :] <= slots[None, offset:, None]
    if mask is not None:
        allowed = allowed & mask[:, None, :].bool()
    if chunk is not None:
        origin = 0 if mask is None else mask.cumsum(-1).eq(0).sum(-1, keepdim=True)
        blocks = (slots[None, :] - origin) // chunk
        allowed = allowed & (blocks[:, offset:, None] == blocks[:, None, :])
    if packed_positions is not None:
        # A discontinuity starts a new packed sequence on an unmasked training pass.
        segments = F.pad(packed_positions.diff(dim=-1).ne(1).long(), (1, 0)).cumsum(-1)
        allowed = allowed & (segments[:, :, None] == segments[:, None, :])
    return allowed.unsqueeze(1)


def _key_starts(
    slots: Tensor, offset: int, batch: int, mask: Tensor | None, chunk: int | None,
    packed_positions: Tensor | None,
) -> Tensor | None:
    """Represent fixed chunks and packed sequence boundaries in linear space.

    Leading padding shifts the origin once. Internal holes invalidate
    individual keys but never restart a chunk. Temperature still uses
    the unshifted physical offset. A packed reset is a second lower bound.
    """
    lower = None
    if chunk is not None:
        origin = 0 if mask is None else mask.long().argmax(-1, keepdim=True)
        lower = slots[None, offset:] - (slots[None, offset:] - origin).remainder(chunk)
    if packed_positions is not None:
        resets = F.pad(packed_positions.diff(dim=-1).ne(1), (1, 0), value=True)
        starts = torch.where(resets, slots[None, offset:], 0).cummax(dim=1).values
        lower = starts if lower is None else lower.maximum(starts)
    return None if lower is None else lower.expand(batch, -1).to(torch.int32)


def _interval_sdpa(q, k, v, starts, mask, chunk, dropout, *, query_tile=128):
    """Apply rectangular SDPA tiles while retaining upstream finite padding semantics.

    https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

    A complete unmasked global prefill uses the implicit causal path.
    Local unpadded tiles never read earlier chunks. Keep all columns on
    padded training batches because a fully hidden row in eager attention
    has uniform probabilities over the entire physical sequence.
    """
    steps, length = q.size(2), k.size(2)
    offset = length - steps
    groups = q.size(1) // k.size(1)

    def attend(query, key, value, bias=None, causal=False):
        # Dispatch one head per KV group at a time. This retains grouped
        # KV storage on older PyTorch versions without native GQA support.
        if groups == 1:
            return F.scaled_dot_product_attention(query, key, value, bias, dropout, is_causal=causal)
        outs = [F.scaled_dot_product_attention(query[:, rank::groups], key, value, bias, dropout,
                                               is_causal=causal) for rank in range(groups)]
        return torch.stack(outs, dim=2).flatten(1, 2)

    if starts is None and mask is None and (offset == 0 or steps == 1):
        return attend(q, k, v, causal=offset == 0)
    cols = torch.arange(length, device=q.device)
    cap = torch.finfo(q.dtype).min
    outputs = []
    for first in range(0, steps, query_tile):
        end = min(steps, first + query_tile)
        left, right = 0, length
        if mask is None:
            if chunk is not None:
                left = ((offset + first) // chunk) * chunk
            right = offset + end
        keys = cols[None, None, left:right]
        valid = keys <= cols[None, offset + first:offset + end, None]
        if starts is not None:
            valid = valid & (keys >= starts[:, first:end, None])
        if mask is not None:
            valid = valid & mask[:, None, left:right].bool()
        bias = torch.zeros_like(valid, dtype=q.dtype).masked_fill_(~valid, cap)
        outputs.append(attend(q[:, :, first:end], k[:, :, left:right], v[:, :, left:right], bias[:, None]))
    return torch.cat(outputs, dim=2)


class Llama4TextAttention(nn.Module):
    """Apply post-rotation QK normalization or position-dependent NoPE temperature."""

    def __init__(self, config: Llama4TextConfig, index: int):
        super().__init__()
        self.config = config
        self.use_rope = bool(config.no_rope_layers[index])
        self.chunk = config.attention_chunk_size if config.layer_types[index] == "chunked_attention" else None
        self.groups = config.num_attention_heads // config.num_key_value_heads
        self.head_dim = config.head_dim
        q_size = config.num_attention_heads * self.head_dim
        kv_size = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.dim, q_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.dim, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.dim, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_size, config.dim, bias=config.attention_bias)

    def project_step(self, states: Tensor, rotary: tuple[Tensor, Tensor], physical: Tensor):
        """Project Q/K/V using an independent physical slot per batch row.

        The NoPE temperature uses physical columns while RoPE consumes
        the logical phases. Dense calls broadcast one physical row.
        https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
        """
        cfg = self.config
        phases, _ = rotary
        q = self.q_proj(states).unflatten(-1, (-1, self.head_dim))
        k = self.k_proj(states).unflatten(-1, (-1, self.head_dim))
        v = self.v_proj(states).unflatten(-1, (-1, self.head_dim))
        if self.use_rope:
            q, k = _rotate(q, phases), _rotate(k, phases)
            if cfg.use_qk_norm:
                q, k = _unit_rms(q, cfg.rms_norm_eps), _unit_rms(k, cfg.rms_norm_eps)
        elif cfg.attn_temperature_tuning:
            periods = ((physical.float() + 1) / cfg.floor_scale).floor()
            scale = 1 + cfg.attn_scale * torch.log1p(periods)
            q = (q * scale[..., None, None]).to(q.dtype)
        return q, k, v

    def forward(
        self, states: Tensor, rotary: tuple[Tensor, Tensor], *, offset: int,
        prefix: dict[str, Tensor] | None, attention_mask: Tensor | None,
        use_cache: bool, output_attentions: bool,
    ) -> AttentionResult:
        cfg = self.config
        _, positions = rotary
        slots = torch.arange(offset + states.size(1), device=states.device)
        q, k, v = self.project_step(states, rotary, slots[None, offset:])

        # Chunk visibility never evicts slots from a CoAI prefix snapshot.
        cache = LayerCache(prefix or {}, offset) if use_cache or prefix is not None else None
        k, v = history(k.transpose(1, 2), v.transpose(1, 2), cache, window=None)
        packed = positions if attention_mask is None and cache is None else None
        if cfg.attention_backend == "cuda" and (self.training or output_attentions):
            raise RuntimeError("CUDA attention requires eval mode without attention diagnostics")
        if cfg.attention_backend != "eager" and not output_attentions:
            starts = _key_starts(slots, offset, q.size(0), attention_mask, self.chunk, packed)
            if cfg.attention_backend == "cuda":
                from ....kernels import grouped_causal_attention

                context = grouped_causal_attention(
                    q.transpose(1, 2), k, v, backend="cuda", key_starts=starts, mean_empty=True,
                    key_mask=None if attention_mask is None else attention_mask.bool(),
                )
            else:
                context = _interval_sdpa(q.transpose(1, 2), k, v, starts, attention_mask, self.chunk,
                                         cfg.attention_dropout if self.training else 0.)
            output = self.o_proj(context.transpose(1, 2).flatten(2))
            return AttentionResult(output, cache.current if use_cache else {}, None)
        allowed = _visibility(slots, offset, attention_mask, self.chunk, packed)
        keys = k.repeat_interleave(self.groups, dim=1)
        scores = (q.transpose(1, 2) @ keys.transpose(-2, -1)) * self.head_dim ** -0.5
        # Finite additive masking preserves eager gradients on fully padded query rows.
        bias = torch.zeros_like(allowed, dtype=scores.dtype).masked_fill_(~allowed, torch.finfo(scores.dtype).min)
        weights = (scores + bias).softmax(-1)
        weights = F.dropout(weights, cfg.attention_dropout, self.training)
        context = weights @ v.repeat_interleave(self.groups, dim=1)
        output = self.o_proj(context.transpose(1, 2).flatten(2))
        return AttentionResult(output, cache.current if use_cache else {}, weights if output_attentions else None)


class Llama4TextExperts(nn.Module):
    """Dispatch only selected tokens through packed expert matrices in checkpoint orientation."""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        count, dim, width = config.num_local_experts, config.dim, config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(count, dim, 2 * width))
        self.down_proj = nn.Parameter(torch.empty(count, width, dim))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)
        self.activation = {
            "silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU,
        }.get(config.hidden_act, lambda: nn.GELU(approximate="tanh"))()

    def forward(self, tokens: Tensor, indices: Tensor, scores: Tensor) -> Tensor:
        result = torch.zeros_like(tokens)
        for expert, (gate_up, down) in enumerate(zip(self.gate_up_proj.unbind(), self.down_proj.unbind())):
            rows, ranks = torch.where(indices == expert)
            if rows.numel() == 0:
                continue
            # The selected sigmoid multiplies the input before both nonlinear branches.
            routed = tokens.index_select(0, rows) * scores[rows, ranks, None]
            gate, up = (routed @ gate_up).chunk(2, -1)
            update = (self.activation(gate) * up) @ down
            result.index_add_(0, rows, update.to(result.dtype))
        return result


class Llama4TextMoe(nn.Module):
    """Combine a dense shared expert with independently sigmoid-gated top-k routes."""

    def __init__(self, config: Llama4TextConfig):
        super().__init__()
        self.experts = Llama4TextExperts(config)
        self.router = nn.Linear(config.dim, config.num_local_experts, bias=False)
        self.shared_expert = GatedMLP(config)
        self.top_k = config.num_experts_per_tok
        self.expert_backend = config.expert_backend
        self.expert_max_rows = config.expert_max_rows

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        tokens = states.flatten(0, 1)
        logits = self.router(tokens)
        # Small CUDA inference batches benefit from avoiding one nonzero()
        # and a host dispatch decision per expert. Keep grouped token reuse
        # for longer prefills and the differentiable path for training.
        if (self.expert_backend == "cuda" and tokens.is_cuda and 0 < tokens.size(0) <= self.expert_max_rows
                and not self.training and not torch.is_grad_enabled() and not torch.is_autocast_enabled()):
            from ....kernels import cuda_routed_swiglu

            routed = cuda_routed_swiglu(
                tokens.contiguous(), logits, self.experts.gate_up_proj, self.experts.down_proj,
            )
        else:
            selected, indices = logits.topk(self.top_k, dim=-1)
            scores = selected.float().sigmoid().to(logits.dtype)
            routed = self.experts(tokens, indices, scores)
        return (self.shared_expert(tokens) + routed).view_as(states), logits


class Llama4TextDecoderLayer(nn.Module):
    """Pre-normalized residual attention followed by a sparse or dense gated MLP."""

    def __init__(self, config: Llama4TextConfig, index: int):
        super().__init__()
        self.input_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.self_attn = Llama4TextAttention(config, index)
        self.is_moe_layer = index in config.moe_layers
        if self.is_moe_layer:
            self.feed_forward = Llama4TextMoe(config)
        else:
            self.feed_forward = GatedMLP(config, intermediate_size=config.intermediate_size_mlp)

    def forward(self, states: Tensor, rotary: tuple[Tensor, Tensor], **options):
        attention = self.self_attn(self.input_layernorm(states), rotary, **options)
        residual = states + attention.states
        update = self.feed_forward(self.post_attention_layernorm(residual))
        logits = None
        if self.is_moe_layer:
            update, logits = update
        return residual + update, attention.cache, attention.probabilities, logits


class Llama4TextModel(RotaryDecoderModel):
    """Llama 4 text stack with a complete, branchable CoAI cache for each layer."""

    config_class = Llama4TextConfig
    layer_class = Llama4TextDecoderLayer
    rotary_class = Llama4TextRotaryEmbedding

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens


class Llama4ForCausalLM(RotaryForCausalLM):
    """Vocabulary projection, shifted label loss and CoAI generation for Llama 4."""

    config_class = Llama4TextConfig
    backbone_class = Llama4TextModel

    def inspect(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None, attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None, past_key_values: DecoderCache | None = None,
        use_cache: bool = False, output_hidden_states: bool = False,
        output_attentions: bool = False, output_router_logits: bool | None = None,
        logits_to_keep: int = 0,
    ) -> CausalOutput:
        """Expose router logits as diagnostics without adding a balancing term to the loss."""
        if type(logits_to_keep) is not int or logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("Use a nonnegative logits_to_keep and keep all logits with labels")
        routers = self.config.output_router_logits if output_router_logits is None else output_router_logits
        result = self.model.inspect(
            input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache, output_hidden_states=output_hidden_states,
            output_attentions=output_attentions, output_router_logits=routers,
        )
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = next_token_loss(logits, labels) if labels is not None else None
        return CausalOutput(
            logits, loss, None, result.past_key_values, result.hidden_states, result.attentions, result.router_logits,
        )

    def loss(
        self, tokens: Tensor, labels: Tensor | None = None, *, attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None, loss_fn: nn.Module | None = None,
        output_router_logits: bool | None = None,
    ) -> Tensor:
        """Shift targets once and ignore -100, optionally using a tiled vocabulary projection."""
        targets = tokens if labels is None else labels
        hidden = self.model(tokens, attention_mask=attention_mask, position_ids=position_ids)
        if loss_fn is not None:
            return loss_fn.causal(hidden, self.lm_head, targets)
        return next_token_loss(self.lm_head(hidden), targets)
