"""Optional low-level operators with explicit device and precision contracts."""

from .attention import BlockLayout, grouped_causal_attention, paged_causal_attention
from .delta import cuda_delta_scan
from .normalization import residual_rms_norm
from .training import fused_add_rms_norm, gated_activation, rotary_pairs, token_cross_entropy

__all__ = [
    "cuda_delta_scan",
    "BlockLayout", "grouped_causal_attention", "paged_causal_attention",
    "fused_add_rms_norm", "gated_activation", "residual_rms_norm", "rotary_pairs", "token_cross_entropy",
]
