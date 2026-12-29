"""Dense Cohere decoder geometry used by Command R and Aya Vision 32B.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere/configuration_cohere.py
"""

from dataclasses import dataclass

from ..cohere2 import Cohere2Config


@dataclass(frozen=True)
class CohereConfig(Cohere2Config):
    """All heads use rotary positions at every layer, with optional QK normalization."""

    model_type = "cohere"
    sliding_window_pattern: int = 1
    use_qk_norm: bool = False

    def __post_init__(self):
        super().__post_init__()
        if type(self.use_qk_norm) is not bool or any(t != "full_attention" for t in self.layer_types):
            raise ValueError("Cohere requires full attention and a Boolean use_qk_norm")

    def to_transformers_dict(self):
        values = super().to_transformers_dict()
        for name in ("sliding_window", "sliding_window_pattern", "layer_types"):
            values.pop(name)
        return values
