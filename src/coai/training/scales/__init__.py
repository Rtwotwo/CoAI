"""Offline model sizes, including full-size configurations and CPU fixtures.

The names below are recipe identifiers. Each resolves to a fresh configuration
for the corresponding family. The Auto factories remain the only model builders.
"""

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable

from ...configuration_utils import PretrainedConfig
from ...models.auto.configuration_auto import AutoConfig
from ...models.vision_language.smolvlm import SmolVLMConfig


@dataclass(frozen=True)
class ModelScale:
    """Bind a recipe name to a configuration without constructing any weights."""

    name: str
    model_type: str
    task: str
    source: str | None
    factory: Callable[[], PretrainedConfig]

    def config(self) -> PretrainedConfig:
        result = self.factory()
        if result.model_type != self.model_type:
            raise RuntimeError(f"Inconsistent family for {self.name}")
        return result


def _fixtures():
    # Smaller widths are deliberate. Never present a test fixture as the
    # released geometry and never allocate a large family's default weights.
    small = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                 max_position_embeddings=512, bos_token_id=1, eos_token_id=2)
    mla = dict(small, head_dim=4, num_key_value_heads=4, q_lora_rank=12, kv_lora_rank=8, qk_rope_head_dim=4,
               qk_nope_head_dim=8, v_head_dim=8, first_k_dense_replace=1, n_routed_experts=4,
               n_shared_experts=1, num_experts_per_tok=2, n_group=2, topk_group=1,
               moe_intermediate_size=16)
    definitions = {
        "llama-debug": ("llama", small),
        "qwen3-debug": ("qwen3", small),
        "deepseek-v3-debug": ("deepseek_v3", mla),
        "qwen3-moe-debug": ("qwen3_moe", {}),
        "gpt-oss-debug": ("coai_gpt_oss", dict(vocab_size=128, hidden_size=32, intermediate_size=32,
                                               num_hidden_layers=2, num_attention_heads=4,
                                               num_key_value_heads=2, head_dim=8,
                                               num_local_experts=4, num_experts_per_tok=2)),
        "minimax-m2-debug": ("minimax_m2", {}),
        "glm-loop-debug": ("coai_glm_loop", {}),
        "smolvlm-debug": ("smolvlm", {}),
        "internvl-debug": ("internvl", {}),
        "mistral3-debug": ("mistral3", {}),
    }
    return {name: (partial(AutoConfig.for_model, family, **options), None)
            for name, (family, options) in definitions.items()}


@lru_cache(maxsize=1)
def _catalog():
    from .experts import PROFILES as expert_models
    from .llama import PROFILES as llama_models
    from .qwen import PROFILES as qwen_models

    vision = {
        f"smolvlm-{size}": (
            partial(SmolVLMConfig.released, size),
            f"https://huggingface.co/HuggingFaceTB/SmolVLM-{size.upper()}-Instruct/blob/main/config.json",
        )
        for size in ("256m", "500m")
    }
    result = {}
    for profiles in (_fixtures(), vision, llama_models, qwen_models, expert_models):
        for name, (factory, source) in profiles.items():
            if name in result:
                raise RuntimeError(f"Duplicate recipe identifier {name}")
            family = factory().model_type
            task = "image_text_to_text" if family in {"smolvlm", "internvl", "mistral3"} else "causal_lm"
            result[name] = ModelScale(name, family, task, source, factory)
    return result


def list_scales(model_type: str | None = None) -> tuple[ModelScale, ...]:
    """Inspect available sizes without downloading weights or importing a trainer."""
    return tuple(row for row in _catalog().values() if model_type is None or row.model_type == model_type)


def get_scale(name: str) -> ModelScale:
    """Resolve a concrete size. A bare family name never silently selects a size."""
    try:
        return _catalog()[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model size {name!r}. Use list_scales() for available names.") from exc
