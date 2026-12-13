"""Resolve a decoder schedule into independent token mixer modules."""

from torch import nn

from ...nn import (
    DeltaAttention, DifferentialAttention, LatentAttention, LinearAttention,
    NativeSparseAttention, RoutedAttention, RWKVTimeMix, SelectiveStateSpace, SelfAttention,
)
from ...nn.attention.sparse import CompressedAttention, IndexedLatentAttention, MaxBlockAttention
from .configuration_coai import CoAIConfig, Mixer
from ...nn.recurrent.mamba2 import Mamba2Mixer


def build_attention(config: CoAIConfig, pattern: Mixer, index: int = 0) -> nn.Module:
    """Dispatch by algorithm family rather than by checkpoint vendor."""
    if pattern in ("v4_csa", "v4_hca", "indexed_mla", "indexed_mla_reuse", "msa2"):
        width = config.dim // config.heads
        rotary = config.rotary_dim if config.rotary_dim is not None else 2 * max(1, width // 4)
        options = dict(
            dim=config.dim, heads=config.heads, rotary_dim=rotary, index_heads=config.index_heads,
            top_k=config.top_k, base=config.rope_base, scale=config.rope_scale, yarn=config.yarn,
        )
        if pattern == "msa2":
            return MaxBlockAttention(**options, block_size=config.block_size, pool_size=config.index_pool_size)
        if pattern.startswith("indexed_mla"):
            return IndexedLatentAttention(**options, rank=config.latent_rank, reuse=pattern.endswith("_reuse"))
        sparse = pattern == "v4_csa"
        rate = config.compression_rate if sparse else config.heavy_compression_rate
        return CompressedAttention(
            **options, sparse=sparse, rate=rate, window=config.window,
            groups=config.output_groups, rank=config.latent_rank,
        )
    if pattern == "rwkv":
        return RWKVTimeMix(config.dim)
    if pattern == "mamba2":
        return Mamba2Mixer(
            config.dim, config.heads, config.state_dim, config.state_expansion,
            config.ssd_groups, config.ssd_kernel_size, config.scan_chunk_size,
        )
    if pattern == "ssm":
        return SelectiveStateSpace(
            config.dim, config.state_dim, config.state_expansion, chunk_size=config.scan_chunk_size,
        )
    if pattern in ("linear", "gla", "retention"):
        return LinearAttention(
            config.dim, config.heads, pattern, chunk_size=config.scan_chunk_size,
            base=config.rope_base, scale=config.rope_scale, yarn=config.yarn,
        )
    if pattern == "diff":
        return DifferentialAttention(
            config.dim, config.heads, index, base=config.rope_base,
            scale=config.rope_scale, yarn=config.yarn,
        )
    if pattern == "nsa":
        return NativeSparseAttention(
            config.dim, config.heads, config.window, config.block_size, config.top_k,
            base=config.rope_base, scale=config.rope_scale, yarn=config.yarn,
        )
    if pattern in ("kda", "delta"):
        return DeltaAttention(config.dim, config.heads, channelwise=pattern == "kda",
                              chunk_size=config.delta_chunk_size)
    if pattern in ("mla", "mla_nope"):
        width = config.rotary_dim if config.rotary_dim is not None else 16
        return LatentAttention(config.dim, config.heads, config.latent_rank,
                               width if pattern == "mla" else 0, config.rope_base,
                               config.rope_scale, config.yarn)
    if pattern in ("dsa", "block", "csa", "hca", "csa_reuse"):
        return RoutedAttention(
            config.dim, config.heads, "csa" if pattern == "csa_reuse" else pattern,
            config.window, config.block_size, config.top_k, config.rope_base,
            config.rope_scale, reuse=pattern == "csa_reuse", yarn=config.yarn,
        )
    return SelfAttention(
        config.dim, config.heads, config.kv_heads, pattern=pattern,
        window=config.window, block_size=config.block_size, sinks=config.sinks,
        stride=config.stride, rotary_dim=config.rotary_dim,
        rope_base=config.rope_base, rope_scale=config.rope_scale,
        yarn=config.yarn, backend=config.backend, qk_norm=config.qk_norm, output_gate=config.output_gate,
        dilation_rates=config.dilation_rates, relative_buckets=config.relative_buckets,
        relative_max_distance=config.relative_max_distance,
    )
