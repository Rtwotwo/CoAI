"""Jamba-style hybrid blocks using CoAI SSD, attention and MoE implementations."""

from typing import NamedTuple

import torch
from torch import Tensor

from ..coai.modeling_coai import CoAIForCausalLM, CoAIModel
from .configuration_jamba import JambaConfig


class LayerLayout(NamedTuple):
    """Concrete mixer and expert placement for one physical layer."""

    index: int
    mixer: str
    routed: bool


class JambaModel(CoAIModel):
    """Hybrid backbone with an inspectable two-axis schedule."""

    config_class = JambaConfig

    @property
    def layout(self) -> tuple[LayerLayout, ...]:
        return tuple(
            LayerLayout(i, block.pattern, self.config.uses_experts(i))
            for i, block in enumerate(self.blocks)
        )


class JambaForCausalLM(CoAIForCausalLM, JambaModel):
    """Hybrid LM with per-layer expert accounting for full unpadded passes."""

    config_class = JambaConfig

    @torch.no_grad()
    def expert_counts(self, tokens: Tensor) -> dict[int, Tensor]:
        """Collect per-expert assignments, summing repeated stack passes."""
        routes = []
        self.encode(tokens, diagnostics=routes)
        indices = [layer.index for layer in self.layout if layer.routed]
        if len(routes) != len(indices) * self.config.depth_steps:
            raise RuntimeError("Inconsistent router diagnostics")
        return {
            index: torch.stack([r.counts for r in routes[i::len(indices)]]).sum(0)
            for i, index in enumerate(indices)
        }
