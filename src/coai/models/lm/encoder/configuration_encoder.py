"""Shared input geometry for bidirectional encoder families."""
# Transformer encoder reference: https://arxiv.org/abs/1706.03762

from dataclasses import dataclass, field

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
    from ....nn.activations import Activation
else:
    from ._standalone import (
        Activation,
        PretrainedConfig,
    )


@dataclass(frozen=True)
class EncoderConfig(PretrainedConfig):
    """Shared geometry for text, patch and point encoders."""

    model_type = "coai_encoder"

    dim: int = 256
    heads: int = 8
    hidden_dim: int = 768
    layers: int = 4
    activation: Activation = "gelu"
    soft_experts: int = field(default=0, kw_only=True)
    slots_per_expert: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        if self.soft_experts < 0 or self.slots_per_expert < 1:
            raise ValueError("Soft expert count must be nonnegative and slot count positive")
        if min(self.dim, self.heads, self.hidden_dim, self.layers) < 1 or self.dim % self.heads:
            raise ValueError("Encoder dimensions must be positive with equal head widths")
