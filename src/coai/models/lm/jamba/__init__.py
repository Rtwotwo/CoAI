"""Jamba

Interleave attention and state space layers with dense or sparsely routed feed-forward
blocks.

Reference: https://arxiv.org/abs/2403.19887
"""

from .configuration_jamba import JambaConfig
from .modeling_jamba import (
    JambaModel, JambaForCausalLM,
)

__all__ = [
    "JambaConfig", "JambaModel", "JambaForCausalLM",
]
