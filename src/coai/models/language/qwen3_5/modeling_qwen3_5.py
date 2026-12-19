"""Qwen3.5 hybrid text decoder, independent PyTorch implementation.

References
----------
https://huggingface.co/Qwen/Qwen3.5-0.8B
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5
https://arxiv.org/abs/2412.06464

Only the projection layout, mixer selection and normalization differ from
the shared rotary decoder here. Cache ownership, chunked prefill, generation,
loss, activation recomputation and checkpoint validation remain inherited.
"""

import torch
from torch import Tensor, nn

from ....cache_utils import LayerCache
from ....nn.attention.linear import QwenGatedDeltaNet
from ....nn.rotary_decoder import (
    DecoderRotary, GatedMLP, RotaryDecoderModel, RotaryForCausalLM, RotarySelfAttention,
)
from .configuration_qwen3_5 import Qwen3_5TextConfig


class Qwen3_5RMSNorm(nn.Module):
    """Store a residual gain, so a zero checkpoint tensor gives unit scale."""

    def __init__(self, width: int, epsilon: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = epsilon

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        inverse = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * inverse * (1 + self.weight.float())).to(x.dtype)


class Qwen3_5TextRotaryEmbedding(DecoderRotary):
    """Text positions coincide on every M-RoPE axis, reducing to one phase."""

    def __init__(self, config: Qwen3_5TextConfig):
        nn.Module.__init__(self)
        width = config.rotary_width
        powers = torch.arange(0, width, 2, dtype=torch.float32) / width
        self.register_buffer("inv_freq", config.rope_theta ** (-powers), persistent=False)

    @staticmethod
    def rotate(tensor, phases):
        width = phases[0].size(-1)
        rotated = DecoderRotary.apply_rotation(tensor[..., :width], phases)
        return torch.cat((rotated, tensor[..., width:]), dim=-1)


class Qwen3_5Attention(RotarySelfAttention):
    """Split packed query/gate rows inside each head before applying partial RoPE."""

    def __init__(self, config: Qwen3_5TextConfig, index: int):
        super().__init__(config, index)
        self.q_proj = nn.Linear(config.dim, 2 * self.head_dim * self.query_heads,
                                bias=config.attention_bias)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps)

    def project(self, states, phases):
        query, gate = self.q_proj(states).unflatten(-1, (self.query_heads, 2 * self.head_dim)).chunk(2, -1)
        key = self.k_proj(states).unflatten(-1, (self.kv_heads, self.head_dim))
        value = self.v_proj(states).unflatten(-1, (self.kv_heads, self.head_dim))
        q = Qwen3_5TextRotaryEmbedding.rotate(self.q_norm(query).transpose(1, 2), phases)
        k = Qwen3_5TextRotaryEmbedding.rotate(self.k_norm(key).transpose(1, 2), phases)
        return q, k, value.transpose(1, 2), gate.flatten(2)

    def forward(self, states, phases, **options):
        q, k, v, gate = self.project(states, phases)
        return self._read(q, k, v, gate=gate, **options)


class Qwen3_5LinearAttention(QwenGatedDeltaNet):
    """Adapt the shared delta rule to a branchable mixed-layer decoder snapshot.

    Physical cache length counts padded positions. Recurrent state advances
    only over visible positions, so a padding column cannot shift a convolution
    halo or decay the matrix state of a finished row.
    """

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__(
            config.dim, config.linear_num_value_heads, key_heads=config.linear_num_key_heads,
            key_dim=config.linear_key_head_dim, value_dim=config.linear_value_head_dim,
            kernel_size=config.linear_conv_kernel_dim, chunk_size=config.delta_chunk_size,
            eps=config.rms_norm_eps, backend=config.delta_backend,
            chunks_per_batch=config.delta_chunks_per_batch,
        )

    def _empty_row(self, row):
        result = {"memory": row.new_zeros(
            1, self.num_v_heads, self.head_k_dim, self.head_v_dim, dtype=torch.float32,
        )}
        halo = self.conv1d.kernel_size[0] - 1
        if halo:
            result["conv"] = row.new_zeros(1, self.conv1d.in_channels, halo)
        return result

    def read(self, states: Tensor, *, offset, prefix, attention_mask, use_cache, output_attentions):
        previous = {} if prefix is None else prefix
        valid = None if attention_mask is None else attention_mask[:, -states.size(1):].bool()
        keep_state = use_cache or offset > 0
        if valid is None or valid.all():
            snapshot = LayerCache(previous, offset) if keep_state else None
            transformed = self(states, snapshot)
            return transformed, snapshot.current if use_cache else {}

        outputs, rows = [], []
        for index, row in enumerate(states.split(1, dim=0)):
            selected = valid[index].nonzero(as_tuple=True)[0]
            old = {key: value[index:index + 1] for key, value in previous.items()}
            if selected.numel():
                snapshot = LayerCache(old, offset) if keep_state else None
                active = self(row.index_select(1, selected), snapshot)
                outputs.append(torch.zeros_like(row).index_copy(1, selected, active))
                if use_cache:
                    rows.append(snapshot.current)
            else:
                outputs.append(row * 0)
                if use_cache:
                    rows.append(old if offset else self._empty_row(row))
        cache = {name: torch.cat([r[name] for r in rows]) for name in rows[0]} if use_cache else {}
        return torch.cat(outputs, 0), cache


class Qwen3_5DecoderLayer(nn.Module):
    """Select the time mixer independently of the feed-forward implementation."""

    def __init__(self, config: Qwen3_5TextConfig, index: int):
        super().__init__()
        self.layer_type = config.layer_types[index]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5LinearAttention(config)
        else:
            self.self_attn = Qwen3_5Attention(config, index)
        self.input_layernorm = Qwen3_5RMSNorm(config.dim, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.dim, config.rms_norm_eps)
        self.mlp = self.make_feed_forward(config)

    def make_feed_forward(self, config):
        return GatedMLP(config)

    def feed_forward(self, normalized):
        return self.mlp(normalized), None

    def forward(self, states, phases, **options):
        normalized = self.input_layernorm(states)
        if self.layer_type == "linear_attention":
            update, cache = self.linear_attn.read(normalized, **options)
            probabilities = None
        else:
            update, cache, probabilities = self.self_attn(normalized, phases, **options)
        states = states + update
        update, router = self.feed_forward(self.post_attention_layernorm(states))
        return states + update, cache, probabilities, router


class Qwen3_5TextModel(RotaryDecoderModel):
    """Text backbone with one recurrent or KV snapshot per physical layer."""

    config_class = Qwen3_5TextConfig
    layer_class = Qwen3_5DecoderLayer
    rotary_class = Qwen3_5TextRotaryEmbedding
    norm_class = Qwen3_5RMSNorm


class Qwen3_5ForCausalLM(RotaryForCausalLM):
    """Language head over the text backbone with optional weight tying."""

    config_class = Qwen3_5TextConfig
    backbone_class = Qwen3_5TextModel
