"""Qwen3.5 sparse text decoder with grouped token dispatch and a shared expert.

References
----------
https://huggingface.co/Qwen/Qwen3.5-35B-A3B
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5_moe

The sparse family inherits the dense decoder's time mixers. Only the MLP
and its router diagnostics change. The packed expert weights use upstream
axis order for strict state-dict interchange.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....nn.rotary_decoder import GatedMLP
from ..qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5ForCausalLM, Qwen3_5TextModel
from .configuration_qwen3_5_moe import Qwen3_5MoeTextConfig


class Qwen3_5MoeExperts(nn.Module):
    """Dispatch selected token-expert pairs without a dense one-hot routing cube."""

    def __init__(self, config: Qwen3_5MoeTextConfig):
        super().__init__()
        e, d, h = config.num_experts, config.hidden_size, config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * h, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, h))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)

    def forward(self, tokens: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        # Group assignments once. A CPU list of segment sizes costs a device
        # synchronization on CUDA but avoids scanning every token per expert.
        experts, order = indices.flatten().sort(stable=True)
        active, sizes = torch.unique_consecutive(experts, return_counts=True)
        layout = torch.stack((active, sizes), dim=1).tolist()
        row_ids = order // indices.size(1)
        coefficients = weights.flatten().index_select(0, order)
        output = torch.zeros_like(tokens)
        start = 0
        for expert_id, count in layout:
            span = slice(start, start + count)
            rows = row_ids[span]
            selected = tokens.index_select(0, rows)
            gate, values = F.linear(selected, self.gate_up_proj[expert_id]).chunk(2, -1)
            response = F.linear(F.silu(gate) * values, self.down_proj[expert_id])
            contribution = response * coefficients[span, None]
            output.index_add_(0, rows, contribution.to(tokens.dtype))
            start += count
        return output


class Qwen3_5MoeSparseBlock(nn.Module):
    """Global top-k assignment with a separate sigmoid-gated shared expert."""

    def __init__(self, config: Qwen3_5MoeTextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.router_score_mode = config.router_score_mode
        self.gate = nn.Linear(config.dim, config.num_experts, bias=False)
        self.experts = Qwen3_5MoeExperts(config)
        self.shared_expert = GatedMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.dim, 1, bias=False)

    def forward(self, states: Tensor):
        flat = states.flatten(0, 1)
        logits = self.gate(flat)
        probabilities = logits.float().softmax(-1)
        selected, experts = probabilities.topk(self.top_k, dim=-1)
        weights = selected / selected.sum(-1, keepdim=True)
        routed = self.experts(flat, experts, weights)
        shared = self.shared_expert(flat) * self.shared_expert_gate(flat).sigmoid()
        # The output captured by Transformers 5.5.4 was already normalized.
        # Newer routers expose the raw gate, avoiding a second softmax in
        # the balancing objective. Neither mode changes expert dispatch.
        # https://github.com/huggingface/transformers/blob/cf82933a315976907510084fbd937499f5341c7a/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
        scores = logits if self.router_score_mode == "logits" else probabilities
        return (routed + shared).view_as(states), scores


class Qwen3_5MoeDecoderLayer(Qwen3_5DecoderLayer):
    """Retain the dense family's residuals, norms, GQA and Gated DeltaNet."""

    def make_feed_forward(self, config):
        return Qwen3_5MoeSparseBlock(config)

    def feed_forward(self, normalized):
        return self.mlp(normalized)


class Qwen3_5MoeTextModel(Qwen3_5TextModel):
    """Change the layer factory before building the stack to avoid dense allocations."""

    config_class = Qwen3_5MoeTextConfig
    layer_class = Qwen3_5MoeDecoderLayer


class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLM):
    """Hybrid text decoder with routed experts and optional load balancing."""

    config_class = Qwen3_5MoeTextConfig
    backbone_class = Qwen3_5MoeTextModel
