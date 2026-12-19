"""Preserve flat model imports, checkpoint paths and former component packages."""

from importlib import import_module
import sys


def install_model_aliases() -> None:
    """Map historical imports to the canonical modules during package initialization."""
    from ..models.auto.configuration_auto import BUILTIN_PACKAGES

    root = "coai.models"
    aliases = {"decoder": "coai.compat.decoder", "sampling": "coai.compat.sampling"}
    for name in ("diffusion", "multi_token", "multimodal", "sequence", "vision"):
        aliases[name] = f"coai.components.{name}"
        aliases[f"{name}.modeling_{name}"] = f"coai.components.{name}.modeling_{name}"
    # A package alias alone lets Python execute its submodules twice under
    # different names. Alias the public children as well, so isinstance,
    # checkpoint deserialization and the task registries all see one class.
    helpers = {
        "coai": ("attention_factory",),
        "gpt1": ("conversion",),
        "gpt_oss": ("checkpoint", "conversion"),
        "hjepa": ("evaluation", "planning", "training"),
        "qwen3_5": ("checkpoint_qwen3_5",),
    }
    for package in BUILTIN_PACKAGES.values():
        family = package.rsplit(".", 1)[1]
        if family in aliases:
            raise RuntimeError(f"Duplicate legacy family alias {family}")
        aliases[family] = package
        children = (f"configuration_{family}", f"modeling_{family}", *helpers.get(family, ()))
        for child in children:
            aliases[f"{family}.{child}"] = f"{package}.{child}"

    for old, new in aliases.items():
        module = import_module(new)
        sys.modules.setdefault(f"{root}.{old}", module)
        if "." not in old:
            setattr(sys.modules[root], old, module)
