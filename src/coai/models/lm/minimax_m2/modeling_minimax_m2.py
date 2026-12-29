"""MiniMax-M2 with projection-wide QK normalization and sigmoid expert routing.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/minimax_m2/modeling_minimax_m2.py
https://huggingface.co/MiniMaxAI/MiniMax-M2
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....cache_utils import DecoderCache
from ....nn.rotary_decoder import (
    AttentionResult,
    DecoderRMSNorm,
    DecoderRotary,
    RotaryDecoderModel,
    RotaryForCausalLM,
    RotarySelfAttention,
    _activate,
    decoder_mask,
)
from .configuration_minimax_m2 import MiniMaxM2Config


class MiniMaxM2RotaryEmbedding(DecoderRotary):
    """Compute half-split phases using the width of the rotated prefix."""

    def __init__(self, config: MiniMaxM2Config):
        nn.Module.__init__(self)
        width = config.rotary_width
        powers = torch.arange(0, width, 2, dtype=torch.float32) / width
        frequency = 1.0 / (config.rope_theta ** powers)
        if config.rope_parameters["rope_type"] == "linear":
            frequency = frequency / config.rope_parameters["factor"]
        self.register_buffer("inv_freq", frequency, persistent=False)

    @staticmethod
    def rotate(states: Tensor, phases: tuple[Tensor, Tensor]) -> Tensor:
        width = phases[0].size(-1)
        rotated = DecoderRotary.apply_rotation(states[..., :width], phases)
        if width == states.size(-1):
            return rotated
        return torch.cat((rotated, states[..., width:]), dim=-1)


class MiniMaxM2Attention(RotarySelfAttention):
    """Normalize all projected channels together before partitioning heads."""

    def __init__(self, config: MiniMaxM2Config, index: int):
        super().__init__(config, index)
        self.q_norm = DecoderRMSNorm(self.q_proj.out_features, config.rms_norm_eps)
        self.k_norm = DecoderRMSNorm(self.k_proj.out_features, config.rms_norm_eps)

    def project(self, states: Tensor, phases: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q_norm(self.q_proj(states)))
        k = heads(self.k_norm(self.k_proj(states)))
        v = heads(self.v_proj(states))
        return MiniMaxM2RotaryEmbedding.rotate(q, phases), MiniMaxM2RotaryEmbedding.rotate(k, phases), v

    def _read(self, q, k, v, *, offset, prefix, attention_mask, use_cache, output_attentions):
        if attention_mask is None or (self.backend != "eager" and not output_attentions):
            return super()._read(
                q, k, v, offset=offset, prefix=prefix, attention_mask=attention_mask,
                use_cache=use_cache, output_attentions=output_attentions,
            )

        # Transformers eager attention adds a finite bias. A fully masked
        # left-padding query therefore has uniform probabilities, including
        # during backward. The shared eager path zeros these rows instead.
        if offset:
            if prefix is None:
                raise ValueError("Missing MiniMax-M2 KV prefix")
            k, v = self._append(k, v, prefix, offset)
        snapshot = self._snapshot(k, v) if use_cache else {}
        visible = decoder_mask(q.size(2), k.size(2), q.device, None, attention_mask)
        scores = (q @ k.repeat_interleave(self.groups, dim=1).transpose(-1, -2)) * self.scaling
        bias = scores.new_zeros(visible.shape).masked_fill_(~visible, torch.finfo(scores.dtype).min)
        probabilities = (scores + bias).softmax(-1, dtype=torch.float32).to(q.dtype)
        probabilities = F.dropout(probabilities, self.dropout, self.training)
        mixed = probabilities @ v.repeat_interleave(self.groups, dim=1)
        output = self.o_proj(mixed.transpose(1, 2).flatten(2))
        return AttentionResult(output, snapshot, probabilities if output_attentions else None)


class MiniMaxM2TopKRouter(nn.Linear):
    """Apply the persistent expert correction only when choosing indices."""

    def __init__(self, config: MiniMaxM2Config):
        super().__init__(config.dim, config.num_local_experts, bias=False)
        self.top_k = config.num_experts_per_tok

    def forward(self, tokens: Tensor, correction: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = super().forward(tokens.to(self.weight.dtype))
        scores = logits.float().sigmoid()
        indices = (scores + correction).topk(self.top_k, dim=-1, sorted=False).indices
        selected = scores.gather(1, indices)
        return logits, selected / selected.sum(-1, keepdim=True), indices


class MiniMaxM2Experts(nn.Module):
    """Packed gate/up and down projections indexed by expert, output, input."""

    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        count, width, dim = config.num_local_experts, config.intermediate_size, config.dim
        self.gate_up_proj = nn.Parameter(torch.empty(count, 2 * width, dim))
        self.down_proj = nn.Parameter(torch.empty(count, dim, width))
        self.activation = config.hidden_act
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)

    def forward(self, tokens: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        # Stable, slot-major grouping reproduces the upstream one-hot traversal
        # while storing only the selected token/expert pairs.
        experts, order = indices.t().reshape(-1).sort(stable=True)
        active, counts = experts.unique_consecutive(return_counts=True)
        rows = order.remainder(tokens.size(0))
        scales = weights.t().reshape(-1)[order]
        combined = torch.zeros_like(tokens)
        start = 0
        for expert, size in torch.stack((active, counts), dim=1).tolist():
            span = slice(start, start + size)
            selected = rows[span]
            gate, up = F.linear(tokens[selected], self.gate_up_proj[expert]).chunk(2, dim=-1)
            response = F.linear(_activate(self.activation, gate) * up, self.down_proj[expert])
            combined.index_add_(0, selected, (response * scales[span, None]).to(tokens.dtype))
            start += size
        return combined


class MiniMaxM2SparseMoeBlock(nn.Module):
    """Route every token and retain raw logits for the separate balancing loss."""

    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        self.gate = MiniMaxM2TopKRouter(config)
        self.experts = MiniMaxM2Experts(config)
        self.register_buffer("e_score_correction_bias", torch.zeros(config.num_local_experts))
        self.jitter_noise = config.router_jitter_noise

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and self.jitter_noise:
            states = states * torch.empty_like(states).uniform_(1 - self.jitter_noise, 1 + self.jitter_noise)
        tokens = states.flatten(0, 1)
        logits, weights, indices = self.gate(tokens, self.e_score_correction_bias)
        return self.experts(tokens, indices, weights).view_as(states), logits


class MiniMaxM2DecoderLayer(nn.Module):
    """Two pre-normalized residual updates with full attention and sparse MLP."""

    def __init__(self, config: MiniMaxM2Config, index: int):
        super().__init__()
        self.self_attn = MiniMaxM2Attention(config, index)
        self.mlp = MiniMaxM2SparseMoeBlock(config)
        self.input_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)

    def forward(self, states: Tensor, phases: tuple[Tensor, Tensor], **options):
        attended = self.self_attn(self.input_layernorm(states), phases, **options)
        residual = states + attended.states
        update, router = self.mlp(self.post_attention_layernorm(residual))
        return residual + update, attended.cache, attended.probabilities, router


def _check_slots(inputs: Tensor, cache: DecoderCache | None, cache_position: Tensor | None) -> None:
    """Physical cache slots include padding and are independent of RoPE positions."""
    if cache_position is None:
        return
    start = 0 if cache is None else cache.length
    if (inputs is None or inputs.ndim < 2 or not isinstance(cache_position, Tensor)
            or cache_position.dtype not in (torch.int32, torch.long) or cache_position.device != inputs.device
            or not torch.equal(cache_position, torch.arange(start, start + inputs.size(1), device=inputs.device))):
        raise ValueError("cache_position must enumerate consecutive physical slots after the prefix")


def _pack_original_experts(config: MiniMaxM2Config, weights: dict[str, Tensor], root: str) -> dict[str, Tensor]:
    """Translate the split expert layout written by Transformers save_pretrained.

    https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/conversion_mapping.py
    """
    if any(".mlp." in key for key in weights):
        raise ValueError("Cannot mix packed and split MiniMax-M2 experts")
    state = dict(weights)

    def take(key):
        if key not in state:
            raise RuntimeError(f"Missing key in MiniMax-M2 checkpoint: {key}")
        return state.pop(key)

    for index in range(config.layers):
        base = f"{root}layers.{index}."
        source, target = base + "block_sparse_moe.", base + "mlp."
        for name in ("gate.weight", "e_score_correction_bias"):
            state[target + name] = take(source + name)
        for name, projections in (("gate_up_proj", ("w1", "w3")), ("down_proj", ("w2",))):
            pieces = [
                take(f"{source}experts.{expert}.{projection}.weight")
                for expert in range(config.num_local_experts) for projection in projections
            ]
            if any(not isinstance(p, Tensor) or not p.is_floating_point() or p.dtype != pieces[0].dtype
                   or p.ndim != 2 for p in pieces):
                raise ValueError("Expected floating expert matrices of the same precision")
            packed = torch.stack(pieces)
            if len(projections) == 2:
                packed = packed.unflatten(0, (config.num_local_experts, 2)).flatten(1, 2)
            state[target + "experts." + name] = packed
    return state


class _MiniMaxM2ModelMixin:
    """Share checkpoint translation and slot validation across the backbone and LM."""

    @classmethod
    def from_state_dict(cls, config: MiniMaxM2Config, weights: dict[str, Tensor], *, device="cpu"):
        if isinstance(weights, dict) and any(".block_sparse_moe." in name for name in weights):
            weights = _pack_original_experts(config, weights, "model." if cls.has_lm_head else "")
        return super().from_state_dict(config, weights, device=device)

    def forward(self, input_ids=None, *, inputs_embeds=None, attention_mask=None, position_ids=None,
                cache_position=None):
        _check_slots(input_ids if input_ids is not None else inputs_embeds, None, cache_position)
        return super().forward(input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                               position_ids=position_ids)

    def inspect(self, input_ids=None, *, inputs_embeds=None, past_key_values=None, cache_position=None, **options):
        _check_slots(input_ids if input_ids is not None else inputs_embeds, past_key_values, cache_position)
        return super().inspect(input_ids, inputs_embeds=inputs_embeds, past_key_values=past_key_values, **options)


class MiniMaxM2Model(_MiniMaxM2ModelMixin, RotaryDecoderModel):
    """Text backbone with grouped, branchable KV snapshots."""

    config_class = MiniMaxM2Config
    layer_class = MiniMaxM2DecoderLayer
    rotary_class = MiniMaxM2RotaryEmbedding

    def decode_hidden(self, tokens, cache=None, *, cache_position=None, **options):
        _check_slots(tokens, cache, cache_position)
        return super().decode_hidden(tokens, cache, **options)


class MiniMaxM2ForCausalLM(_MiniMaxM2ModelMixin, RotaryForCausalLM):
    """CoAI causal decoder with the Transformers 5.5.4 packed expert namespace."""

    config_class = MiniMaxM2Config
    backbone_class = MiniMaxM2Model

    def prefill(self, input_ids, *, cache_position=None, **options):
        _check_slots(input_ids, None, cache_position)
        return super().prefill(input_ids, **options)

    def decode(self, tokens, cache=None, *, cache_position=None, **options):
        _check_slots(tokens, cache, cache_position)
        return super().decode(tokens, cache, **options)
