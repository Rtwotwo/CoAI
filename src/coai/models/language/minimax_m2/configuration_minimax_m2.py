"""MiniMax-M2 text geometry with small offline defaults.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/minimax_m2/configuration_minimax_m2.py
https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json
"""

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class MiniMaxM2Config(RotaryDecoderConfig):
    """Every layer uses full attention and a bank of token-selected experts."""

    model_type = "minimax_m2"
    sparse = True
    normalize_qk = True

    vocab_size: int = 256
    hidden_size: int = 32
    intermediate_size: int = 16
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int | None = 2
    head_dim: int | None = 16
    max_position_embeddings: int = 512
    rope_theta: float = 5_000_000.0
    partial_rotary_factor: float = 1.0
    rope_parameters: dict | None = None
    num_local_experts: int = 4
    num_experts_per_tok: int = 2
    router_token_chunk_size: int | None = None
    use_cache: bool = True

    @property
    def num_experts(self) -> int:
        """Transformers exposes this alias for num_local_experts."""
        return self.num_local_experts

    @property
    def rotary_width(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def __post_init__(self):
        if any(type(n) is not int for n in (self.num_local_experts, self.num_experts_per_tok)):
            raise ValueError("Expert count and top-k must be integers")
        if any(type(flag) is not bool for flag in (self.output_router_logits, self.use_cache, self.tie_word_embeddings)):
            raise ValueError("Router output, caching and weight tying must be boolean")

        # The v5 schema nests the base and rotary fraction with the scaling policy.
        if self.rope_parameters is not None and self.rope_scaling is not None:
            raise ValueError("Supply only one rotary parameter dictionary")
        rope = self.rope_parameters if self.rope_parameters is not None else self.rope_scaling
        if rope is None:
            rope = {}
        if not isinstance(rope, dict):
            raise ValueError("Expected a rotary parameter dictionary")
        kind = rope.get("rope_type", rope.get("type", "default"))
        if kind not in ("default", "linear"):
            raise ValueError(f"Unsupported MiniMax-M2 RoPE type {kind!r}")
        theta = rope.get("rope_theta", self.rope_theta)
        fraction = rope.get("partial_rotary_factor", self.partial_rotary_factor)
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError("Expected a rotary fraction in (0, 1]")
        params = {"rope_type": kind, "rope_theta": theta, "partial_rotary_factor": fraction}
        if kind == "linear":
            params["factor"] = rope.get("factor", 0)
        object.__setattr__(self, "rope_theta", theta)
        object.__setattr__(self, "partial_rotary_factor", fraction)
        object.__setattr__(self, "rope_parameters", params)
        object.__setattr__(self, "rope_scaling", None)
        super().__post_init__()
        if self.rotary_width < 2 or self.rotary_width % 2:
            raise ValueError("The rotary prefix must contain complete coordinate pairs")
        if kind == "linear" and not 1 <= params["factor"] < float("inf"):
            raise ValueError("Invalid linear RoPE factor")

    @classmethod
    def from_dict(cls, values: dict):
        """Translate v5 RoPE metadata before running the shared checkpoint checks."""
        data = dict(values)
        if "num_experts" in data:
            count = data.pop("num_experts")
            if data.setdefault("num_local_experts", count) != count:
                raise ValueError("Conflicting MiniMax-M2 expert counts")
        rope = data.pop("rope_parameters", None)
        if rope is not None:
            if data.get("rope_scaling") is not None:
                raise ValueError("Supply only one rotary parameter dictionary")
            data["rope_scaling"] = rope
        return super().from_dict(data)

    def to_dict(self) -> dict:
        data = super().to_dict()
        for key in ("rope_scaling", "rope_theta", "partial_rotary_factor", "layer_types"):
            data.pop(key)
        return data

    @classmethod
    def released(cls):
        """Describe the Transformers 5.5.4 reference geometry without allocating weights."""
        return cls(
            vocab_size=200064, hidden_size=3072, intermediate_size=1536, num_hidden_layers=62,
            num_attention_heads=48, num_key_value_heads=8, head_dim=128, max_position_embeddings=196608,
            num_local_experts=256, num_experts_per_tok=8, bos_token_id=200034, eos_token_id=200020,
        )
