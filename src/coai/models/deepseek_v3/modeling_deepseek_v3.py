"""DeepSeek-V3 latent attention and group-limited expert decoder.

The weight layout targets the unquantized Transformers 4.57.3 model. The
reference implementation expands latent keys and values before attention.
The cached path here preserves that layout to support direct inspection of
every head and comparison with full-sequence teacher forcing.

References
----------
https://arxiv.org/abs/2412.19437
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/deepseek_v3
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...nn.rotary_decoder import (
    AttentionResult,
    DecoderRMSNorm,
    DecoderRotary,
    GatedMLP,
    RotaryDecoderModel,
    RotaryForCausalLM,
    decoder_mask,
)
from .configuration_deepseek_v3 import DeepseekV3Config


def _magnitude(factor: float, coefficient: float = 1.) -> float:
    """Return the YaRN log correction, with unit gain at the training length."""
    return 1. + 0.1 * coefficient * math.log(max(1., factor))


class DeepseekV3RotaryEmbedding(DecoderRotary):
    """Compute rotary phases for the decoupled positional subspace.

    YaRN interpolates slow channels and keeps high-frequency channels at
    their original rotation speed. Its magnitude correction has two parts.
    One affects only positional coordinates, the other rescales the entire
    attention score and is applied inside the attention module.
    """

    def __init__(self, config: DeepseekV3Config):
        super().__init__(config)
        self.gain = 1.
        options = config.rope_scaling or {}
        if options.get("rope_type", options.get("type")) != "yarn":
            return
        factor = options["factor"]
        width = config.qk_rope_head_dim
        span = options.get("original_max_position_embeddings", config.max_position_embeddings)

        def boundary(turns: float) -> float:
            rotations = span / (math.tau * turns)
            return width * math.log(rotations) / (2 * math.log(config.rope_theta))

        start = boundary(options.get("beta_fast", 32.))
        stop = boundary(options.get("beta_slow", 1.))
        if options.get("truncate", True):
            start, stop = math.floor(start), math.ceil(stop)
        start, stop = max(0, start), min(width - 1, stop)
        channels = torch.arange(width // 2, dtype=torch.float32)
        blend = ((channels - start) / (stop - start or 0.001)).clamp(0, 1)
        periods = config.rope_theta ** (channels * 2 / width)
        self.inv_freq = blend / (periods * factor) + (1 - blend) / periods
        if "attention_factor" in options:
            self.gain = options["attention_factor"]
        elif options.get("mscale") and options.get("mscale_all_dim"):
            self.gain = _magnitude(factor, options["mscale"]) / _magnitude(factor, options["mscale_all_dim"])
        else:
            self.gain = _magnitude(factor)

    def forward(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        cosine, sine = super().forward(positions, torch.float32)
        return (cosine * self.gain).to(dtype), (sine * self.gain).to(dtype)


class DeepseekV3Attention(nn.Module):
    """Project a shared latent vector into content keys and value vectors.

    The query projection can be direct or factorized. The first key/value
    projection emits one shared rotary key in addition to the latent code.
    Only the latent code passes through RMS normalization. The positional
    key is rotated once per token and expanded across the query heads.
    """

    def __init__(self, config: DeepseekV3Config, index: int):
        super().__init__()
        self.config = config
        self.layer_idx = index
        heads = config.num_attention_heads
        outputs = heads * config.qk_head_dim
        if config.q_lora_rank is None:
            self.q_proj = nn.Linear(config.hidden_size, outputs, bias=False)
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            # The compression norms use a fixed epsilon in the reference model.
            self.q_a_layernorm = DecoderRMSNorm(config.q_lora_rank, 1e-6)
            self.q_b_proj = nn.Linear(config.q_lora_rank, outputs, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, config.kv_lora_rank + config.qk_rope_head_dim, bias=config.attention_bias,
        )
        self.kv_a_layernorm = DecoderRMSNorm(config.kv_lora_rank, 1e-6)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank, heads * (config.qk_nope_head_dim + config.v_head_dim), bias=False,
        )
        self.o_proj = nn.Linear(heads * config.v_head_dim, config.hidden_size, bias=config.attention_bias)
        scaling = config.rope_scaling or {}
        correction = _magnitude(scaling.get("factor", 1.), scaling.get("mscale_all_dim", 0.))
        self.scaling = correction ** 2 / math.sqrt(config.qk_head_dim)

    def _rotate(self, states: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        """Convert adjacent pairs into half-split coordinates when required."""
        if self.config.rope_interleave:
            states = torch.cat((states[..., 0::2], states[..., 1::2]), dim=-1)
        return DecoderRotary.apply_rotation(states, phases)

    def project_queries(self, states: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        """Return [batch,heads,time,content+position] query features."""
        cfg = self.config
        if cfg.q_lora_rank is None:
            queries = self.q_proj(states)
        else:
            latent = self.q_a_layernorm(self.q_a_proj(states))
            queries = self.q_b_proj(latent)
        queries = queries.unflatten(-1, (cfg.num_attention_heads, cfg.qk_head_dim)).transpose(1, 2)
        content, positional = queries.split((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), dim=-1)
        return torch.cat((content, self._rotate(positional, phases)), dim=-1)

    def project_keys_values(self, states: Tensor, phases: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        """Split the input compression into independent latent and rotary paths."""
        cfg = self.config
        code, shared = self.kv_a_proj_with_mqa(states).split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), dim=-1)
        packed = self.kv_b_proj(self.kv_a_layernorm(code))
        packed = packed.unflatten(-1, (cfg.num_attention_heads, -1)).transpose(1, 2)
        content, value = packed.split((cfg.qk_nope_head_dim, cfg.v_head_dim), dim=-1)
        rotated = self._rotate(shared[:, None], phases)
        keys = torch.cat((content, rotated.expand(-1, cfg.num_attention_heads, -1, -1)), dim=-1)
        return keys, value

    @staticmethod
    def _extend(current: Tensor, previous: Tensor | None, offset: int) -> Tensor:
        """Validate independent key and value widths before adding a prefix."""
        expected = (*current.shape[:2], offset, current.size(-1))
        if (previous is None or previous.shape != expected or previous.device != current.device
                or previous.dtype != current.dtype):
            raise ValueError("Inconsistent DeepSeek-V3 attention prefix")
        return torch.cat((previous, current), dim=2)

    def forward(
        self,
        states: Tensor,
        phases: tuple[Tensor, Tensor],
        *,
        offset: int,
        prefix: dict[str, Tensor] | None,
        attention_mask: Tensor | None,
        use_cache: bool,
        output_attentions: bool,
    ) -> AttentionResult:
        """Evaluate the explicit causal attention matrix with FP32 softmax."""
        query = self.project_queries(states, phases)
        key, value = self.project_keys_values(states, phases)
        if offset:
            if prefix is None:
                raise ValueError("Missing DeepSeek-V3 prefix")
            key = self._extend(key, prefix.get("key"), offset)
            value = self._extend(value, prefix.get("value"), offset)
        valid = decoder_mask(query.size(2), key.size(2), key.device, None, attention_mask)
        logits = (query @ key.transpose(-1, -2)) * self.scaling
        logits = logits.masked_fill(~valid, torch.finfo(query.dtype).min)
        weights = logits.float().softmax(-1).to(query.dtype)
        weights = F.dropout(weights, p=self.config.attention_dropout, training=self.training)
        combined = (weights @ value).transpose(1, 2).flatten(2)
        cache = {"key": key, "value": value} if use_cache else {}
        return AttentionResult(self.o_proj(combined), cache, weights if output_attentions else None)


class ExpertAssignment(NamedTuple):
    """Selected expert IDs and differentiable weights per flattened token."""

    indices: Tensor
    weights: Tensor


class DeepseekV3TopkRouter(nn.Module):
    """Group-limited sigmoid routing with a persistent selection correction.

    The correction buffer affects expert ranking only. Mixing weights come
    from the original sigmoid scores so the selected paths remain trainable.
    The model loads the buffer from the checkpoint. Updating the correction
    during large-scale distributed training is an external training concern.
    """

    def __init__(self, config: DeepseekV3Config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        nn.init.normal_(self.weight, std=config.initializer_range)
        self.register_buffer("e_score_correction_bias", torch.zeros(config.n_routed_experts))

    @torch.no_grad()
    def get_topk_indices(self, scores: Tensor) -> Tensor:
        """Rank groups by the sum of their two best adjusted expert scores."""
        cfg = self.config
        adjusted = (scores + self.e_score_correction_bias).unflatten(-1, (cfg.n_group, -1))
        strength = adjusted.topk(2, dim=-1).values.sum(dim=-1)
        winners = strength.topk(cfg.topk_group, dim=-1, sorted=False).indices
        allowed = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, winners, True)
        # Match the zero sentinel used by the pinned upstream router.
        eligible = adjusted.masked_fill(~allowed.unsqueeze(-1), 0.).flatten(1)
        return eligible.topk(cfg.num_experts_per_tok, dim=-1, sorted=False).indices

    def forward(self, states: Tensor) -> ExpertAssignment:
        tokens = states.reshape(-1, self.config.hidden_size)
        scores = F.linear(tokens.float(), self.weight.float()).sigmoid()
        ids = self.get_topk_indices(scores)
        selected = scores.gather(1, ids)
        if self.config.norm_topk_prob:
            selected = selected / (selected.sum(-1, keepdim=True) + 1e-20)
        return ExpertAssignment(ids, selected * self.config.routed_scaling_factor)


class DeepseekV3MoE(nn.Module):
    """A bank of independently routed experts and a shared gated MLP."""

    def __init__(self, config: DeepseekV3Config):
        super().__init__()
        width = config.moe_intermediate_size
        self.experts = nn.ModuleList(
            GatedMLP(config, intermediate_size=width) for _ in range(config.n_routed_experts)
        )
        self.gate = DeepseekV3TopkRouter(config)
        self.shared_experts = GatedMLP(config, intermediate_size=width * config.n_shared_experts)

    def dispatch(self, tokens: Tensor, selection: ExpertAssignment) -> Tensor:
        """Accumulate routed contributions in FP32 before restoring token precision."""
        accumulated = torch.zeros_like(tokens, dtype=torch.float32)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(selection.indices == index)
            if rows.numel():
                coefficients = selection.weights[rows, slots, None]
                updates = expert(tokens.index_select(0, rows)) * coefficients
                accumulated.index_add_(0, rows, updates)
        return accumulated.to(tokens.dtype)

    def forward(self, states: Tensor) -> Tensor:
        selection = self.gate(states)
        routed = self.dispatch(states.reshape(-1, states.size(-1)), selection)
        return routed.reshape_as(states) + self.shared_experts(states)


class DeepseekV3DecoderLayer(nn.Module):
    """Replace the dense MLP after the configured prefix of decoder layers."""

    def __init__(self, config: DeepseekV3Config, index: int):
        super().__init__()
        self.self_attn = DeepseekV3Attention(config, index)
        self.input_layernorm = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = GatedMLP(config) if index < config.first_k_dense_replace else DeepseekV3MoE(config)

    def forward(self, states: Tensor, phases: tuple[Tensor, Tensor], **options):
        attention = self.self_attn(self.input_layernorm(states), phases, **options)
        states = states + attention.states
        states = states + self.mlp(self.post_attention_layernorm(states))
        return states, attention.cache, attention.probabilities, None


class DeepseekV3Model(RotaryDecoderModel):
    """DeepSeek-V3 text backbone using expanded attention keys and values."""

    config_class = DeepseekV3Config
    layer_class = DeepseekV3DecoderLayer
    rotary_class = DeepseekV3RotaryEmbedding


class DeepseekV3ForCausalLM(RotaryForCausalLM):
    """Next-token prediction with the upstream model and LM head namespace."""

    config_class = DeepseekV3Config
    backbone_class = DeepseekV3Model
