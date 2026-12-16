"""Small JiT configurations. See https://arxiv.org/abs/2511.13720."""

from dataclasses import dataclass

from ....configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class JiTConfig(PretrainedConfig):
    """Pixel transformer width, bottleneck and time-conditioning controls."""

    model_type = "coai_jit"
    channels: int = 3
    patch_size: int = 8
    bottleneck: int = 32
    dim: int = 128
    heads: int = 4
    layers: int = 4
    hidden_dim: int = 256
    classes: int = 10
    context_tokens: int = 4
    context_start: int = 1
    class_dropout: float = 0.1
    time_eps: float = 0.05
    noise_scale: float = 1.0

    def __post_init__(self):
        dims = (self.channels, self.patch_size, self.bottleneck, self.dim, self.heads,
                self.layers, self.hidden_dim, self.classes)
        if any(type(n) is not int or n < 1 for n in dims) or self.dim % (4 * self.heads):
            raise ValueError("Use positive sizes and head widths divisible by four")
        if type(self.context_tokens) is not int or self.context_tokens < 0 or type(self.context_start) is not int:
            raise ValueError("Invalid label token settings")
        if self.context_tokens and not 0 <= self.context_start < self.layers:
            raise ValueError("Insert label tokens at a valid layer")
        if not 0 <= self.class_dropout <= 1 or not 0 < self.time_eps <= 1 or not 0 < self.noise_scale < float("inf"):
            raise ValueError("Invalid dropout, endpoint floor or noise scale")
