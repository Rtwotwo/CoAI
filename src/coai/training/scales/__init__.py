"""Offline model sizes, including full-size configurations and CPU fixtures.

The names below are recipe identifiers. Each resolves to a fresh configuration
for the corresponding family. The Auto factories remain the only model builders.
"""

from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable

from ...configuration_utils import PretrainedConfig
from ...models.auto.configuration_auto import AutoConfig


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

    def validate_config(self, directory: str | Path) -> PretrainedConfig:
        """Compare native, normalized model fields without opening any weight shard.

        An upstream JSON file may omit defaults and include tokenizer or
        runtime metadata. Use the same local loader as the model builder.
        This checks configuration compatibility only. It cannot verify the
        presence or contents of weight tensors.
        """
        expected = self.config()
        # The original SmolVLM Instruct releases identify as Idefics3 in
        # config.json. Resolve the requested native family before parsing
        # its nested tower tags. The loader checks both legacy geometries.
        if self.name in ("smolvlm-256m", "smolvlm-500m"):
            actual = type(expected).from_pretrained(directory)
        else:
            actual = AutoConfig.from_pretrained(directory)

        def differences(left, right, prefix=""):
            if isinstance(left, dict) and isinstance(right, dict):
                for key in sorted(left.keys() | right.keys()):
                    path = f"{prefix}.{key}" if prefix else key
                    if key not in left or key not in right:
                        yield path
                    else:
                        yield from differences(left[key], right[key], path)
            elif left != right:
                yield prefix

        if actual.model_type != self.model_type:
            raise ValueError(f"Expected {self.model_type} for {self.name}, got {actual.model_type}")
        changed = list(differences(expected.to_dict(), actual.to_dict()))
        if changed:
            fields = ", ".join(changed[:8])
            raise ValueError(f"Initial checkpoint differs from the recipe geometry for {self.name} in {fields}")
        return actual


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
        "ministral-3-debug": ("ministral3_vl", {}),
        "llava-debug": ("llava", {}),
        "llava-next-debug": ("llava_next", {}),
        "llava-next-video-debug": ("llava_next_video", {}),
        "llama4-debug": ("llama4", {}),
        "llama4-text-debug": ("llama4_text", {}),
        "qwen3.5-moe-debug": ("qwen3_5_moe", {"mtp_num_hidden_layers": 1}),
    }
    return {name: (partial(AutoConfig.for_model, family, **options), None)
            for name, (family, options) in definitions.items()}


@lru_cache(maxsize=1)
def _catalog():
    from .experts import PROFILES as expert_models
    from .llama import PROFILES as llama_models
    from .qwen import PROFILES as qwen_models

    from .vision import PROFILES as vision
    result = {}
    for profiles in (_fixtures(), vision, llama_models, qwen_models, expert_models):
        for name, (factory, source) in profiles.items():
            if name in result:
                raise RuntimeError(f"Duplicate recipe identifier {name}")
            family = factory().model_type
            multimodal = family in {
                "smolvlm", "internvl", "mistral3", "ministral3_vl", "llava", "llava_next", "llava_next_video", "qwen3_5_moe",
                "llama4",
            }
            task = "image_text_to_text" if multimodal else "causal_lm"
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
