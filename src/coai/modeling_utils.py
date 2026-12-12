"""Local checkpoint lifecycle for unmodified CoAI model families."""

from pathlib import Path

import torch
from torch import nn

from .configuration_utils import PretrainedConfig


class PreTrainedModel(nn.Module):
    """Pair an explicit configuration class with a strict tensor state dict."""

    config_class: type[PretrainedConfig]

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        if not isinstance(config, self.config_class):
            raise TypeError(f"Expected {self.config_class.__name__}")
        self.config = config

    def save_pretrained(self, directory: str | Path) -> None:
        """Save a native, unsharded model. Reconstruct custom surgery separately."""
        from .tuning import LowRankLinear, QuantizedLinear

        if any(isinstance(layer, (LowRankLinear, QuantizedLinear)) for layer in self.modules()):
            raise ValueError("Save transformed models with their explicit reconstruction recipe")
        root = Path(directory)
        self.config.save_pretrained(root)
        torch.save(self.state_dict(), root / "model.pt")

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device: str | torch.device = "cpu"):
        """Restore a trusted local tensor checkpoint without executing repository Python."""
        root = Path(directory)
        config = cls.config_class.from_pretrained(root)
        state = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        model = cls(config)
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()
