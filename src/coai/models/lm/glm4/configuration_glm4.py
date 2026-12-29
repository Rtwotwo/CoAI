"""Dense GLM-4-0414 configuration from the published Z.ai schema.

https://huggingface.co/zai-org/GLM-4-9B-0414/blob/main/config.json
"""

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class Glm4Config(RotaryDecoderConfig):
    """Geometry for the dense 0414 decoder. Override dimensions for small runs."""

    model_type = "glm4"
    vocab_size: int = 151552
    hidden_size: int = 4096
    intermediate_size: int = 13696
    num_hidden_layers: int = 40
    num_key_value_heads: int | None = 2
    head_dim: int | None = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    attention_bias: bool = True
    partial_rotary_factor: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        factor = self.partial_rotary_factor
        if type(factor) not in (int, float) or not 0 < factor <= 1:
            raise ValueError("Expected partial_rotary_factor in (0, 1]")
        width = factor * self.head_dim
        if int(width) != width or width < 2 or width % 2:
            raise ValueError("The rotated prefix must contain whole coordinate pairs")
        if self.rope_scaling or self.hidden_act != "silu":
            raise ValueError("GLM-4-0414 requires unscaled RoPE and SiLU")
