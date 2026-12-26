"""Official expert decoder sizes for native floating-point CoAI training.

Factories create fresh configurations only. Quantized weight formats and
auxiliary multi-token prediction heads are outside these causal LM profiles.
Use torch.device("meta") for model inspection at release scale.
"""

from dataclasses import replace

from ...models.language.deepseek_v3 import DeepseekV3Config
from ...models.language.gpt_oss import GptOssConfig
from ...models.language.kimi_k2 import KimiK2Config
from ...models.language.minimax_m2 import MiniMaxM2Config


def _gpt_oss(size: str) -> GptOssConfig:
    """Use the native YaRN and token defaults, including after JSON reload."""
    return GptOssConfig.released(size)


def _deepseek_v3() -> DeepseekV3Config:
    """Build the 61-layer main model with the checkpoint's extended context."""
    return DeepseekV3Config(
        vocab_size=129280, bos_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        hidden_size=7168, intermediate_size=18432, num_hidden_layers=61,
        num_attention_heads=128, num_key_value_heads=128, q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        first_k_dense_replace=3, moe_intermediate_size=2048, n_shared_experts=1,
        n_routed_experts=256, num_experts_per_tok=8, n_group=8, topk_group=4,
        norm_topk_prob=True, routed_scaling_factor=2.5,
        max_position_embeddings=163840, rope_theta=10000.0,
        rope_scaling={
            "type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096,
            "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
        },
    )


def _minimax_m2() -> MiniMaxM2Config:
    """Apply the original checkpoint's 64-channel rotary prefix to the native preset."""
    # Clear the preset's derived RoPE dictionary so the new fraction takes effect.
    # Both IDs are null in config.json. Use the release's generation defaults:
    # https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/generation_config.json
    config = MiniMaxM2Config.released()
    return replace(
        config, rope_parameters=None, partial_rotary_factor=64 / config.head_dim,
        bos_token_id=200019, eos_token_id=200020, tie_word_embeddings=False,
    )


PROFILES = {
    "gpt-oss-20b": (
        lambda: _gpt_oss("20b"),
        "https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json",
    ),
    "gpt-oss-120b": (
        lambda: _gpt_oss("120b"),
        "https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json",
    ),
    "deepseek-v3-671b": (
        _deepseek_v3,
        "https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json",
    ),
    "minimax-m2-230b": (
        _minimax_m2,
        "https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json",
    ),
    "kimi-k2-base-1t": (
        KimiK2Config,
        "https://huggingface.co/moonshotai/Kimi-K2-Base/raw/main/config.json",
    ),
}
