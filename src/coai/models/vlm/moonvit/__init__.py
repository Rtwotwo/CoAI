"""MoonViT

Axial rotary embeddings and temporal pooling turn variable-resolution frames into visual
prefixes.

Reference: https://arxiv.org/abs/2504.07491
"""

from .configuration_moonvit import MoonViTConfig
from .modeling_moonvit import AxialRotaryAttention, MoonViTBatch, MoonViTModel

__all__ = ["AxialRotaryAttention", "MoonViTBatch", "MoonViTConfig", "MoonViTModel"]
