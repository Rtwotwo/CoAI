"""Mamba-2

Compare chunked state space duality with recurrent updates and isolate packed document
boundaries.

Reference: https://arxiv.org/abs/2405.21060
"""

from .configuration_mamba2 import Mamba2Config
from .modeling_mamba2 import (
    Mamba2Model, Mamba2ForCausalLM,
)

__all__ = [
    "Mamba2Config", "Mamba2Model", "Mamba2ForCausalLM",
]
