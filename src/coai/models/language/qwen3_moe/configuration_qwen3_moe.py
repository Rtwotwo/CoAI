"""Small Qwen3 MoE defaults and the public Qwen3-30B-A3B geometry.

https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_moe/configuration_qwen3_moe.py
"""

from dataclasses import dataclass, field

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Qwen3MoeConfig(RotaryDecoderConfig):
    """Configure full-width rotary GQA and periodic, token-selected experts."""

    model_type = "qwen3_moe"
    normalize_qk = True
    supports_window = True

    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 192
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int | None = 2
    max_position_embeddings: int = 512
    rope_theta: float = 1_000_000.0
    sliding_window: int | None = 4096
    use_cache: bool = True

    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    moe_intermediate_size: int = 24
    num_experts: int = 4
    num_local_experts: int = field(init=False, default=0)
    norm_topk_prob: bool = True
    router_token_chunk_size: int | None = None

    @property
    def sparse(self) -> bool:
        return self.num_experts > 0

    def is_sparse_layer(self, index: int) -> bool:
        """Count the stride from one and dense exceptions from zero."""
        return self.sparse and (index + 1) % self.decoder_sparse_step == 0 and index not in self.mlp_only_layers

    def __post_init__(self):
        if type(self.num_experts) is not int or self.num_experts < 0:
            raise ValueError("num_experts must be a nonnegative integer")
        sizes = (self.decoder_sparse_step, self.moe_intermediate_size, self.num_experts_per_tok)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Sparse stride, expert width and top-k must be positive integers")
        if self.router_jitter_noise:
            raise ValueError("Qwen3 MoE routes without jitter")
        flags = (self.norm_topk_prob, self.output_router_logits, self.attention_bias, self.use_sliding_window)
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("Routing and attention flags must be boolean")
        object.__setattr__(self, "num_local_experts", self.num_experts)
        if not self.use_sliding_window:
            object.__setattr__(self, "sliding_window", None)

        super().__post_init__()

        dense = () if self.mlp_only_layers is None else self.mlp_only_layers
        if not isinstance(dense, (list, tuple)) or any(type(i) is not int or not 0 <= i < self.layers for i in dense):
            raise ValueError("mlp_only_layers must contain zero-based decoder indices")
        if len(set(dense)) != len(dense):
            raise ValueError("Duplicate layer in mlp_only_layers")
        object.__setattr__(self, "mlp_only_layers", tuple(dense))

    @classmethod
    def from_dict(cls, values: dict):
        data = dict(values)
        if data.pop("num_local_experts", None) not in (None, data.get("num_experts", cls.num_experts)):
            raise ValueError("Conflicting expert counts")
        return super().from_dict(data)

    def to_dict(self) -> dict:
        """Keep only the source fields for expert count and window policy."""
        data = super().to_dict()
        data.pop("num_local_experts")
        data.pop("layer_types")
        data["mlp_only_layers"] = list(self.mlp_only_layers)
        return data

    @classmethod
    def released(cls):
        """Describe Qwen3-30B-A3B without allocating weights or contacting the Hub."""
        return cls(
            vocab_size=151936, hidden_size=2048, intermediate_size=6144,
            num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4, head_dim=128,
            max_position_embeddings=40960, max_window_layers=48, bos_token_id=151643, eos_token_id=151645,
            num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768,
        )
