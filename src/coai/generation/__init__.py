"""Autoregressive sampling and decoding."""

from .autoregressive import AutoregressiveDecoder, DecodeState
from .beam_search import BeamSearchOutput, beam_search
from .branches import BranchBatch, BranchGroup, BranchPrefill, advance_branches, plan_branches
from .branch_stream import BranchGeneration, BranchStep, generate_branches
from ..nn.branch_pages import BranchPagePlan, BranchPageStats
from .configuration_utils import GenerationConfig
from .prefix import (
    CacheInfo, EvictionPolicy, HybridCacheInfo, HybridCheckpointPlan, HybridPolicy, MultimodalPrefixCache,
    SuffixBatchConfig, SuffixBatchPlan, SuffixGroup, plan_suffix_batches,
    NamespaceInfo, PrefixHandoff, PrefixResult, PrefixUsage, TileCacheInfo, plan_hybrid_checkpoints,
)
from .sampling import sample_next
from .speculative import SpeculativeOutput, speculative_generate
from .utils import GenerationMixin

__all__ = [
    "BranchGeneration", "BranchPagePlan", "BranchPageStats", "BranchStep", "generate_branches",
    "BranchBatch", "BranchGroup", "BranchPrefill", "advance_branches", "plan_branches",
    "HybridCacheInfo", "HybridPolicy", "NamespaceInfo", "EvictionPolicy",
    "HybridCheckpointPlan", "plan_hybrid_checkpoints",
    "SuffixBatchConfig", "SuffixBatchPlan", "SuffixGroup", "plan_suffix_batches",
    "CacheInfo", "TileCacheInfo", "MultimodalPrefixCache", "PrefixHandoff", "PrefixResult", "PrefixUsage",
    "SpeculativeOutput", "speculative_generate",
    "AutoregressiveDecoder", "BeamSearchOutput", "DecodeState",
    "GenerationConfig", "GenerationMixin", "beam_search", "sample_next",
]
