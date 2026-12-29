"""Huginn

A causal language model with a recurrent Transformer core, an input injection
adapter, truncated backpropagation and separate KV histories at each visit.
"""

from .configuration_huginn import HuginnConfig
from .modeling_huginn import (
    HuginnCache,
    HuginnForCausalLM,
    HuginnModel,
    HuginnOutput,
    sample_depth,
)

__all__ = [
    "HuginnCache", "HuginnConfig", "HuginnForCausalLM", "HuginnModel",
    "HuginnOutput", "sample_depth",
]
