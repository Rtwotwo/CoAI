"""Optional low-level operators with explicit device and precision contracts."""

from .attn.attention import BlockLayout, decode_splits, grouped_causal_attention, paged_causal_attention
from .attn.delta import cuda_delta_scan
from .norm.layer_norm import CUDALayerNorm, enable_cuda_layer_norm, layer_norm
from .loss.linear_ce import linear_cross_entropy as cuda_linear_cross_entropy
from .attn.mla import cuda_mla_read
from .quant.mxfp4 import MXFP4Linear, PackedExperts, mxfp4_linear, mxfp4_mm, pack_mxfp4, unpack_mxfp4
from .norm.normalization import residual_rms_norm
from .attn.paged_scatter import scatter_prompt_pages
from .attn.paged_extend import PagedExtend
from .moe.routed_swiglu import cuda_routed_swiglu
from .loss.sigreg import characteristic_sums
from .train.training import fused_add_rms_norm, gated_activation, rotary_pairs, token_cross_entropy

__all__ = [
    "PagedExtend",
    "scatter_prompt_pages",
    "CUDALayerNorm", "enable_cuda_layer_norm", "layer_norm",
    "MXFP4Linear", "PackedExperts", "mxfp4_linear", "mxfp4_mm",
    "pack_mxfp4", "unpack_mxfp4",
    "cuda_linear_cross_entropy", "cuda_delta_scan", "cuda_mla_read", "characteristic_sums",
    "cuda_routed_swiglu",
    "BlockLayout", "decode_splits", "grouped_causal_attention", "paged_causal_attention",
    "fused_add_rms_norm", "gated_activation", "residual_rms_norm", "rotary_pairs", "token_cross_entropy",
]
