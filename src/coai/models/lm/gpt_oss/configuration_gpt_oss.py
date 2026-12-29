"""GPT-OSS decoder geometry and released model presets."""
# gpt-oss reference: https://github.com/openai/gpt-oss

from dataclasses import dataclass
import math

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class GptOssConfig(PretrainedConfig):
    """Small defaults keep local testing independent of large checkpoints."""

    model_type = "coai_gpt_oss"
    vocab_size: int
    hidden_size: int = 128
    intermediate_size: int = 192
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 16
    num_local_experts: int = 8
    num_experts_per_tok: int = 2
    sliding_window: int = 128
    max_position_embeddings: int = 131072
    initial_context_length: int = 4096
    rope_theta: float = 150000.0
    rope_factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    rms_norm_eps: float = 1e-5
    swiglu_limit: float = 7.0
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    packed_backend: str | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if self.tie_word_embeddings is not False:
            raise ValueError("GPT-OSS uses an untied LM head")
        for value in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
            if value is not None and (type(value) is not int or not 0 <= value < self.vocab_size):
                raise ValueError("Special token ID outside the GPT-OSS vocabulary")
        sizes = (self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers,
                 self.num_attention_heads, self.num_key_value_heads, self.head_dim, self.num_local_experts,
                 self.num_experts_per_tok, self.sliding_window, self.max_position_embeddings,
                 self.initial_context_length)
        if any(type(x) is not int or x < 1 for x in sizes):
            raise ValueError("All layer dimensions and budgets must be positive integers")
        if self.packed_backend is not None:
            if self.packed_backend not in ("torch", "cuda"):
                raise ValueError("Expected an explicit torch or cuda packed expert backend")
            if self.hidden_size % 32 or self.intermediate_size % 32:
                raise ValueError("Packed expert input widths must be divisible by 32")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Expected grouped heads and pairwise rotary channels")
        if self.num_experts_per_tok > self.num_local_experts:
            raise ValueError("Routing budget exceeds the expert count")
        if not 0 <= self.attention_dropout < 1 or not 0 < self.beta_slow < self.beta_fast < math.inf:
            raise ValueError("Invalid dropout or YaRN boundaries")
        if not 1 < self.rope_theta < math.inf or not 1 <= self.rope_factor < math.inf:
            raise ValueError("Invalid rotary base or extension factor")
        if not all(0 < v < math.inf for v in (self.rms_norm_eps, self.swiglu_limit, self.initializer_range)):
            raise ValueError("Expected positive finite normalization and initialization scales")

    @property
    def dim(self):
        return self.hidden_size

    @classmethod
    def released(cls, size: str):
        """Describe the public configurations only. No weights are downloaded."""
        if size not in ("20b", "120b"):
            raise ValueError("Choose 20b or 120b")
        layers, experts = (24, 32) if size == "20b" else (36, 128)
        return cls(
            201088, hidden_size=2880, intermediate_size=2880, num_hidden_layers=layers,
            num_attention_heads=64, num_key_value_heads=8, head_dim=64,
            num_local_experts=experts, num_experts_per_tok=4, rope_factor=32.0,
            # EOS and padding follow the base config. BOS is a generation default.
            # https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json
            # https://huggingface.co/openai/gpt-oss-20b/raw/main/generation_config.json
            bos_token_id=199998, eos_token_id=200002, pad_token_id=199999,
        )
