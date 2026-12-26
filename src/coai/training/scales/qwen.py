"""Native Qwen3 text configurations for the original dense and MoE releases.

Each profile pairs a zero-argument config factory with its official config.json.
Factories create no weights. Use torch.device("meta") for full-size model inspection.
The family architecture is described at https://arxiv.org/abs/2505.09388
"""

from dataclasses import replace

from ...models.language.qwen3 import Qwen3Config
from ...models.language.qwen3_moe import Qwen3MoeConfig


def _dense(hidden: int, intermediate: int, layers: int, heads: int, *, tied: bool) -> Qwen3Config:
    # Qwen3 fixes head width even when the query projection is wider than the residual stream.
    return Qwen3Config(
        vocab_size=151936, bos_token_id=151643, eos_token_id=151645, pad_token_id=None,
        hidden_size=hidden, intermediate_size=intermediate, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=8, head_dim=128,
        max_position_embeddings=40960, rope_theta=1_000_000.0, rope_scaling=None,
        use_sliding_window=False, sliding_window=None, max_window_layers=layers,
        tie_word_embeddings=tied, hidden_act="silu", rms_norm_eps=1e-6,
        attention_bias=False, attention_dropout=0.0, initializer_range=0.02,
    )


def _moe_235b() -> Qwen3MoeConfig:
    # Recompute the derived attention schedule when extending the 48-layer release.
    return replace(
        Qwen3MoeConfig.released(),
        hidden_size=4096, intermediate_size=12288, moe_intermediate_size=1536,
        num_hidden_layers=94, num_attention_heads=64, max_window_layers=94, layer_types=None,
    )


PROFILES = {
    "qwen3-0.6b": (
        lambda: _dense(1024, 3072, 28, 16, tied=True),
        "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json",
    ),
    "qwen3-1.7b": (
        lambda: _dense(2048, 6144, 28, 16, tied=True),
        "https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json",
    ),
    "qwen3-4b": (
        lambda: _dense(2560, 9728, 36, 32, tied=True),
        "https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json",
    ),
    "qwen3-8b": (
        lambda: _dense(4096, 12288, 36, 32, tied=False),
        "https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json",
    ),
    "qwen3-14b": (
        lambda: _dense(5120, 17408, 40, 40, tied=False),
        "https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json",
    ),
    "qwen3-32b": (
        lambda: _dense(5120, 25600, 64, 64, tied=False),
        "https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json",
    ),
    "qwen3-30b-a3b": (
        Qwen3MoeConfig.released,
        "https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json",
    ),
    "qwen3-235b-a22b": (
        _moe_235b,
        "https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json",
    ),
}
