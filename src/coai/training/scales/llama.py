"""Native base-model training geometries for Llama 3.1 and 3.2.

Meta's architecture definitions and the conversion rules for RoPE, base
token IDs and tied embeddings are available at
https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py
https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/convert_llama_weights_to_hf.py
"""

from collections.abc import Callable
from functools import partial

from ...models.language.llama import LlamaConfig


def _base(*, layers: int, width: int, ffn: int, heads: int, factor: float, tied: bool) -> LlamaConfig:
    """Construct a fresh native config, including its mutable frequency settings."""
    return LlamaConfig(
        vocab_size=128_256,
        hidden_size=width,
        intermediate_size=ffn,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=8,
        head_dim=width // heads,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        attention_dropout=0.0,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        max_position_embeddings=131_072,
        rope_theta=500_000.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
        bos_token_id=128_000,
        eos_token_id=128_001,
        pad_token_id=None,
        tie_word_embeddings=tied,
    )


_llama31 = partial(_base, factor=8.0, tied=False)
_llama32 = partial(_base, factor=32.0, tied=True)

PROFILES: dict[str, tuple[Callable[[], LlamaConfig], str]] = {
    "llama-3.1-8b": (
        partial(_llama31, layers=32, width=4096, ffn=14336, heads=32),
        "https://huggingface.co/meta-llama/Llama-3.1-8B",
    ),
    "llama-3.1-70b": (
        partial(_llama31, layers=80, width=8192, ffn=28672, heads=64),
        "https://huggingface.co/meta-llama/Llama-3.1-70B",
    ),
    # Standard eight-KV-head release. Meta also lists an MP16-specific layout.
    "llama-3.1-405b": (
        partial(_llama31, layers=126, width=16384, ffn=53248, heads=128),
        "https://huggingface.co/meta-llama/Llama-3.1-405B",
    ),
    "llama-3.2-1b": (
        partial(_llama32, layers=16, width=2048, ffn=8192, heads=32),
        "https://huggingface.co/meta-llama/Llama-3.2-1B",
    ),
    "llama-3.2-3b": (
        partial(_llama32, layers=28, width=3072, ffn=8192, heads=24),
        "https://huggingface.co/meta-llama/Llama-3.2-3B",
    ),
}
