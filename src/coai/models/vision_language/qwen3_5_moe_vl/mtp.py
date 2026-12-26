"""Qwen3.5 MoE multi-token prediction with individually named draft experts.

The main decoder packs expert matrices. The published draft layer instead
stores gate, up and down projections for every expert in a separate module.
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/model.safetensors.index.json
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

from dataclasses import replace

import torch
from torch import Tensor, nn

from ....nn.rotary_decoder import GatedMLP
from ...language.qwen3_5_moe import Qwen3_5MoeTextConfig
from ..qwen3_5_vl.modeling_qwen3_5_vl import _initialize
from ..qwen3_5_vl.mtp import Qwen3_5MTP


class _DraftMoE(nn.Module):
    """Dispatch selected rows to the draft archive's unfused expert projections."""

    def __init__(self, config: Qwen3_5MoeTextConfig, shared_expert: GatedMLP):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            GatedMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.shared_expert = shared_expert
        self.shared_expert_gate = nn.Linear(config.dim, 1, bias=False)

    def forward(self, states: Tensor) -> Tensor:
        tokens = states.flatten(0, 1)
        scores = self.gate(tokens).float().softmax(-1)
        values, indices = scores.topk(self.top_k, dim=-1)
        weights = values / values.sum(-1, keepdim=True)

        # Group token-slot pairs once. Read the segment layout in one transfer
        # instead of synchronizing the accelerator once for every expert.
        ids, order = indices.flatten().sort(stable=True)
        active, counts = torch.unique_consecutive(ids, return_counts=True)
        rows = order // self.top_k
        coefficients = weights.flatten().index_select(0, order)
        routed = torch.zeros_like(tokens)
        start = 0
        for expert, count in torch.stack((active, counts), dim=1).tolist():
            span = slice(start, start + count)
            selected = rows[span]
            update = self.experts[expert](tokens.index_select(0, selected))
            routed.index_add_(0, selected, (update * coefficients[span, None]).to(tokens.dtype))
            start += count
        shared = self.shared_expert(tokens) * self.shared_expert_gate(tokens).sigmoid()
        return (routed + shared).view_as(states)


class Qwen3_5MoeMTP(Qwen3_5MTP):
    """Predict t+2 from the normalized state at t and the embedding at t+1.

    Share the dense draft alignment, normalization and full attention. Build
    its feed-forward layer at the shared expert width so every parameter is
    reused when adding the individually stored routed experts.
    """

    def __init__(self, text_config: Qwen3_5MoeTextConfig, num_hidden_layers: int):
        if not isinstance(text_config, Qwen3_5MoeTextConfig):
            raise TypeError("Expected a Qwen3.5 MoE text configuration")
        config = replace(text_config, intermediate_size=text_config.shared_expert_intermediate_size)
        super().__init__(config, num_hidden_layers)
        for layer in self.layers:
            layer.mlp = _DraftMoE(config, layer.mlp)
        self.apply(lambda module: _initialize(module, config.initializer_range))
