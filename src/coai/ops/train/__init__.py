"""Training primitives for activations, normalization and rotary positions.

Modules
-------
training
    Differentiable training primitives with explicit PyTorch and CUDA implementations.
"""

from .training import fused_add_rms_norm, gated_activation, rotary_pairs, token_cross_entropy
