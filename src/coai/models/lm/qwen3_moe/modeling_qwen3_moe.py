"""Qwen3 MoE decoder with independent, bias-free gated experts.

https://huggingface.co/Qwen/Qwen3-30B-A3B
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py
"""

import torch
from torch import Tensor, nn

from ....nn.rotary_decoder import (
    DecoderRMSNorm,
    GatedMLP,
    RotaryDecoderModel,
    RotaryForCausalLM,
    RotarySelfAttention,
)
from .configuration_qwen3_moe import Qwen3MoeConfig


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Evaluate only the selected token rows of each independent expert."""

    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.gate = nn.Linear(config.dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            GatedMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        tokens = states.flatten(0, 1)
        logits = self.gate(tokens)
        mass, choices = logits.float().softmax(-1).topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            mass = mass / mass.sum(-1, keepdim=True)

        # Sort the k * tokens assignments once. Slot-major order also keeps
        # each expert's input order stable across forward and recomputation.
        assignments = choices.t().reshape(-1)
        order = assignments.argsort(stable=True)
        counts = torch.bincount(assignments, minlength=len(self.experts)).tolist()
        rows = order.remainder(tokens.size(0))
        weights = mass.t().reshape(-1)[order].to(tokens.dtype)
        combined = torch.zeros_like(tokens)
        for expert, indices, scale in zip(self.experts, rows.split(counts), weights.split(counts), strict=True):
            if indices.numel():
                values = expert(tokens.index_select(0, indices))
                combined.index_add_(0, indices, (values * scale[:, None]).to(tokens.dtype))
        return combined.view_as(states), logits


class Qwen3MoeDecoderLayer(nn.Module):
    """Apply pre-norm GQA and the scheduled dense or expert feed-forward sublayer."""

    def __init__(self, config: Qwen3MoeConfig, index: int):
        super().__init__()
        self.input_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.self_attn = RotarySelfAttention(config, index)
        self.post_attention_layernorm = DecoderRMSNorm(config.dim, config.rms_norm_eps)
        self.sparse = config.is_sparse_layer(index)
        self.mlp = Qwen3MoeSparseMoeBlock(config) if self.sparse else GatedMLP(config)

    def forward(self, states: Tensor, phases: tuple[Tensor, Tensor], **options):
        attended = self.self_attn(self.input_layernorm(states), phases, **options)
        states = states + attended.states
        result = self.mlp(self.post_attention_layernorm(states))
        update, scores = result if self.sparse else (result, None)
        return states + update, attended.cache, attended.probabilities, scores


class Qwen3MoeModel(RotaryDecoderModel):
    """Qwen3 backbone with per-head Q/K normalization before half-split RoPE."""

    config_class = Qwen3MoeConfig
    layer_class = Qwen3MoeDecoderLayer


class Qwen3MoeForCausalLM(RotaryForCausalLM):
    """Use CoAI's joint masked routing objective, KV snapshots and generation API."""

    config_class = Qwen3MoeConfig
    backbone_class = Qwen3MoeModel
