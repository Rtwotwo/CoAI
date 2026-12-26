"""Autoregressive sampling and decoding."""

from .autoregressive import AutoregressiveDecoder, DecodeState
from .beam_search import BeamSearchOutput, beam_search
from .configuration_utils import GenerationConfig
from .prefix import CacheInfo, MultimodalPrefixCache, PrefixResult, PrefixUsage
from .sampling import sample_next
from .speculative import SpeculativeOutput, speculative_generate
from .utils import GenerationMixin

__all__ = [
    "CacheInfo", "MultimodalPrefixCache", "PrefixResult", "PrefixUsage",
    "SpeculativeOutput", "speculative_generate",
    "AutoregressiveDecoder", "BeamSearchOutput", "DecodeState",
    "GenerationConfig", "GenerationMixin", "beam_search", "sample_next",
]
