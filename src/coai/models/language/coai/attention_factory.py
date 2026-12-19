"""Resolve a decoder schedule into independent token mixer modules."""

from torch import nn

from ....nn import (
    DeltaAttention, DifferentialAttention, LatentAttention, LinearAttention,
    NativeSparseAttention, RoutedAttention, RWKVTimeMix, SelectiveStateSpace, SelfAttention,
)
from ....nn.attention.sparse import CompressedAttention, IndexedLatentAttention, MaxBlockAttention
from .configuration_coai import CoAIConfig, Mixer
from ....nn.recurrent.mamba2 import Mamba2Mixer


def build_attention(config: CoAIConfig, pattern: Mixer, index: int = 0) -> nn.Module:
    """Dispatch by algorithm family rather than by checkpoint vendor."""
    # Local imports also work when this function is expanded into a family file.
    from ....nn.attention import (
        DeepSeekCSA2, GatedLatentAttention, KimiDeltaAttention,
        MiniMaxLightningAttention, QwenGatedDeltaNet,
    )

    if pattern in ("kimi_linear", "kimi_k3"):
        return KimiDeltaAttention(
            config.dim, config.heads, kernel_size=config.linear_kernel_size,
            chunk_size=config.delta_chunk_size, full_rank_gate=pattern == "kimi_k3",
            lower_bound=-5.0 if pattern == "kimi_k3" else None,
            backend=config.delta_backend, chunks_per_batch=config.delta_chunks_per_batch,
        )
    if pattern == "qwen_gdn":
        return QwenGatedDeltaNet(
            config.dim, config.heads, key_heads=config.linear_key_heads,
            key_dim=config.linear_key_dim, value_dim=config.linear_value_dim,
            kernel_size=config.linear_kernel_size, chunk_size=config.delta_chunk_size,
            backend=config.delta_backend, chunks_per_batch=config.delta_chunks_per_batch,
        )
    if pattern == "lightning":
        return MiniMaxLightningAttention(
            config.dim, config.heads, layer_index=index, layers=config.layers, block_size=config.block_size,
        )
    if pattern == "gated_mla":
        return GatedLatentAttention(
            config.dim, config.heads, rank=config.latent_rank,
            shared_dim=max(1, config.dim // config.heads // 2),
        )
    if pattern in ("csa2", "csa2_refine", "csa2_reuse"):
        rotary = config.rotary_dim if config.rotary_dim is not None else 2 * max(1, config.dim // config.heads // 4)
        return DeepSeekCSA2(
            config.dim, config.heads, rank=config.latent_rank, rotary_dim=rotary,
            window=config.window, rate=config.compression_rate, top_k=config.top_k,
            index_heads=config.index_heads, groups=config.output_groups,
            candidate_blocks=config.candidate_blocks, candidate_block_size=config.candidate_block_size,
            role={"csa2": "source", "csa2_refine": "refine", "csa2_reuse": "reuse"}[pattern],
            base=config.rope_base, scale=config.rope_scale, yarn=config.yarn,
        )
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
                              chunk_size=config.delta_chunk_size, chunks_per_batch=config.delta_chunks_per_batch)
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
