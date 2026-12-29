"""Preserve flat model imports, checkpoint paths and former component packages."""

from importlib import import_module
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType

from .layout import LEGACY_DOMAINS


JEPA_DOMAINS = {key: LEGACY_DOMAINS[key] for key in ("world_models", "self_supervised", "multimodal_learning")}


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
        "dreamer": ("trainer",),
        "hjepa": ("evaluation", "planning", "training"),
        "vjepa2_ac": ("planning",),
        "idefics3": ("processing_idefics3", "vision", "position_idefics3", "prefix_idefics3"),
        "smolvlm": ("processing_smolvlm", "vision", "configuration_smolvlm2", "video_smolvlm"),
        "internvl": ("processing_internvl", "vision", "prefix_internvl"),
        "mistral3": ("processing_mistral3", "vision", "prefix_mistral3"),
        "llava": ("processing_llava", "vision", "prefix_llava"),
        "llava_next": ("processing_llava_next", "prefix_llava_next", "anyres", "tile_projection"),
        "llava_next_video": ("processing_llava_next_video", "prefix_llava_next_video", "video"),
        "llama4_vl": ("processing_llama4_vl", "prefix_llama4_vl", "vision"),
        "qwen3_5": ("checkpoint_qwen3_5",),
        "mllama": ("processing_mllama", "memory", "vision"),
        "gemma3_vl": ("processing_gemma3_vl",),
        "moshi": ("codec",),
        "wan": ("transformer", "vae"),
        "glm_loop": ("attention_glm_loop",),
        "loopvl": ("processing_loopvl", "vision", "prefix"),
        "aya_vision": ("processing_aya_vision", "prefix"),
        "paligemma": ("processing_paligemma",),
        "qwen2_5_vl": ("position", "processing_qwen2_5_vl", "vision", "prefix_qwen2_5_vl"),
        "qwen3_vl": ("position", "processing_qwen3_vl", "vision", "prefix_qwen3_vl"),
        "qwen3_5_vl": ("processing_qwen3_5_vl", "mtp"),
        "qwen3_5_moe_vl": ("processing_qwen3_5_moe_vl", "mtp"),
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

    # A serialized global may point directly to a child module. Resolve
    # that path without importing a second copy of the class definition.
    for domain, families in LEGACY_DOMAINS.items():
        # A package with no search locations cannot execute a second copy
        # of a moved module or accidentally discover obsolete local files.
        name = f"{root}.{domain}"
        parent = ModuleType(name, "Legacy domain view over canonical model families.")
        parent.__path__ = []
        parent.__package__ = name
        parent.__spec__ = ModuleSpec(name, None, is_package=True)
        sys.modules[name] = parent
        setattr(sys.modules[root], domain, parent)
        for family in families:
            setattr(parent, family, sys.modules[f"{root}.{family}"])
            for alias in aliases:
                if alias.partition(".")[0] == family:
                    sys.modules[f"{parent.__name__}.{alias}"] = sys.modules[f"{root}.{alias}"]
