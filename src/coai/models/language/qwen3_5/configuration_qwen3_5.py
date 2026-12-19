"""Text-only Qwen3.5 hybrid decoder geometry.

References
----------
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5
"""

from dataclasses import dataclass

from ....nn.attention.linear.delta_rule import validate_chunk_batch
from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Qwen3_5TextConfig(RotaryDecoderConfig):
    """Published 0.8B text defaults. Set explicit small dimensions for unit tests.

    The name distinguishes the text tower from the multimodal container.
    Position IDs here describe a single text axis. The three image/video
    coordinate streams and multi-token prediction head are outside this task.
    """

    model_type = "qwen3_5_text"
    normalize_qk = True
    # Preserve a nonuniform layer schedule in exported SafeTensors metadata.
    per_layer_window = True

    vocab_size: int = 248320
    hidden_size: int = 1024
    intermediate_size: int = 3584
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    num_key_value_heads: int | None = 2
    head_dim: int | None = 256
    max_position_embeddings: int = 262144
    rope_theta: float = 10000000.
    partial_rotary_factor: float = 0.25
    tie_word_embeddings: bool = True
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    delta_chunk_size: int = 32
    delta_backend: str = "torch"
    delta_chunks_per_batch: int | None = None

    @property
    def rotary_width(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def _validate_windows(self):
        """An explicit layer list takes priority over the periodic schedule."""
        if self.use_sliding_window or self.sliding_window is not None:
            raise ValueError("Qwen3.5 full-attention blocks require the complete history")
        if type(self.full_attention_interval) is not int or self.full_attention_interval < 1:
            raise ValueError("The full attention interval must be positive")
        types = self.layer_types
        if types is None:
            types = tuple("linear_attention" if (i + 1) % self.full_attention_interval else "full_attention"
                          for i in range(self.layers))
        if len(types) != self.layers or set(types) - {"linear_attention", "full_attention"}:
            raise ValueError("Specify one linear_attention or full_attention entry per layer")
        object.__setattr__(self, "layer_types", tuple(types))

    def __post_init__(self):
        super().__post_init__()
        sizes = (self.linear_key_head_dim, self.linear_value_head_dim, self.linear_num_key_heads,
                 self.linear_num_value_heads, self.linear_conv_kernel_dim)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Gated DeltaNet head and kernel dimensions must be positive integers")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("Each linear key head needs an equal number of value heads")
        if type(self.delta_chunk_size) is not int or self.delta_chunk_size < 0:
            raise ValueError("Use zero for the serial recurrence or a positive chunk length")
        validate_chunk_batch(self.delta_chunks_per_batch)
        if self.delta_backend not in ("torch", "cuda"):
            raise ValueError("Unknown delta backend")
        factor = self.partial_rotary_factor
        if type(factor) not in (int, float) or not 0 < factor <= 1:
            raise ValueError("Invalid rotary fraction")
        if self.rotary_width != factor * self.head_dim or self.rotary_width < 2 or self.rotary_width % 2:
            raise ValueError("Rotary prefix must contain complete coordinate pairs")
        if self.hidden_act != "silu" or self.rope_scaling is not None:
            raise ValueError("Expected SiLU and default partial RoPE")

    @classmethod
    def from_dict(cls, values):
        """Read plain text metadata, including the nested RoPE schema."""
        data = dict(values)
        if data.get("attn_output_gate", True) is not True or data.get("mlp_only_layers"):
            raise ValueError("Unsupported gate or attention-free Qwen3.5 layer")
        rope = data.pop("rope_parameters", None)
        if rope is not None:
            if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
                raise ValueError("Unsupported Qwen3.5 RoPE variant")
            for name in ("rope_theta", "partial_rotary_factor"):
                if name in rope:
                    # Transformers 5.5.4 may also serialize a legacy top-level
                    # default. Its rotary module reads the nested values.
                    data[name] = rope[name]
        return super().from_dict(data)

    @classmethod
    def from_text_config(cls, container):
        """Explicitly select text geometry without implying a vision weight import."""
        if not isinstance(container.get("text_config"), dict):
            raise ValueError("Missing text_config in the multimodal configuration")
        text = dict(container["text_config"])
        if "tie_word_embeddings" in text and type(text["tie_word_embeddings"]) is not bool:
            raise ValueError("Expected a boolean text tie_word_embeddings flag")
        # Qwen3.5-9B stores this flag only on the enclosing configuration.
        # Inheriting the 0.8B default would incorrectly tie two trained matrices.
        # https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json
        if "tie_word_embeddings" in container:
            tied = container["tie_word_embeddings"]
            if type(tied) is not bool or text.get("tie_word_embeddings", tied) is not tied:
                raise ValueError("Inconsistent tie_word_embeddings in the text container")
            text["tie_word_embeddings"] = tied
        return cls.from_dict(text)

    def to_dict(self):
        values = super().to_dict()
        values["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": values.pop("rope_theta"),
            "partial_rotary_factor": values.pop("partial_rotary_factor"),
        }
        return values
