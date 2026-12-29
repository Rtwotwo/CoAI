"""Normalization and residual fusion.

Modules
-------
normalization
    Explicit opt-in binding to the fused CUDA residual RMS normalization kernel.
layer_norm
    Explicit CUDA LayerNorm for trainable Transformer and JEPA blocks.
"""

from .layer_norm import CUDALayerNorm, enable_cuda_layer_norm, layer_norm
from .normalization import residual_rms_norm
