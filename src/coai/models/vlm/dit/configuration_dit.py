"""Patch diffusion transformer and training schedule configuration."""
# DiT reference: https://arxiv.org/abs/2212.09748

from dataclasses import dataclass

if __package__.startswith("coai.models."):
    from ....configuration_utils import PretrainedConfig
else:
    from ._standalone import PretrainedConfig


@dataclass(frozen=True)
class DiTConfig(PretrainedConfig):
    """Configure a fixed-variance conditional or unconditional denoising model."""

    model_type = "coai_dit"
    channels: int = 4
    patch_size: int = 2
    dim: int = 256
    hidden_dim: int = 1024
    heads: int = 8
    layers: int = 6
    classes: int | None = None
    label_dropout: float = 0.1
    steps: int = 1000
    schedule: str = "cosine"
    prediction: str = "epsilon"
    min_snr: float | None = None

    def __post_init__(self):
        sizes = [self.channels, self.patch_size, self.dim, self.hidden_dim, self.heads, self.layers, self.steps]
        if self.classes is not None:
            sizes.append(self.classes)
        if any(type(v) is not int or v < 1 for v in sizes) or self.steps < 2:
            raise ValueError("Invalid diffusion transformer geometry")
        if self.dim % self.heads or self.dim % 4 or not 0 <= self.label_dropout <= 1:
            raise ValueError("Invalid attention heads, position dimensions or label dropout")
        if self.schedule not in ("linear", "scaled_linear", "cosine"):
            raise ValueError("Unsupported noise schedule")
        if self.prediction not in ("epsilon", "velocity", "sample", "flow"):
            raise ValueError("Unsupported diffusion target")
        if self.min_snr is not None and (not 0 < self.min_snr < float("inf") or self.prediction == "flow"):
            raise ValueError("Minimum SNR weighting requires discrete diffusion and a positive cap")
