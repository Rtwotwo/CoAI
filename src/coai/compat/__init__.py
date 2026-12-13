"""Backward-compatible module paths for CoAI 0.7 and earlier."""

from importlib import import_module
import sys


def install_model_aliases() -> None:
    """Map historical imports to the canonical modules during package initialization."""
    root = "coai.models"
    aliases = {"decoder": "coai.compat.decoder", "sampling": "coai.compat.sampling"}
    for name in ("diffusion", "multi_token", "multimodal", "sequence", "vision"):
        aliases[name] = f"coai.components.{name}"
        aliases[f"{name}.modeling_{name}"] = f"coai.components.{name}.modeling_{name}"
    for old, new in aliases.items():
        module = import_module(new)
        sys.modules.setdefault(f"{root}.{old}", module)
        if "." not in old:
            setattr(sys.modules[root], old, module)
