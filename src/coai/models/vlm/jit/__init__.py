"""JiT

Predict clean pixels, derive velocities and learn interval-dependent flows.

Reference: https://arxiv.org/abs/2511.13720
"""

from .configuration_jit import JiTConfig
from .modeling_jit import JiTModel, JiTForImageGeneration

__all__ = ["JiTConfig", "JiTModel", "JiTForImageGeneration"]
