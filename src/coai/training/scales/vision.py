"""Official image and video geometries used by the shared training planner.

Keep sources next to the public identifiers. The configuration factories
own all architectural constants and remain usable independently of training.
"""

from functools import partial

from ...models.vision_language.llava import LlavaConfig
from ...models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig
from ...models.vision_language.smolvlm import SmolVLMConfig, smolvlm2_config


def _profile(factory, size, repo):
    return partial(factory, size), f"https://huggingface.co/{repo}/blob/main/config.json"


PROFILES = {
    **{
        f"llava-1.5-{size}": _profile(LlavaConfig.released, size, f"llava-hf/llava-1.5-{size}-hf")
        for size in ("7b", "13b")
    },
    **{
        f"smolvlm-{size}": _profile(
            SmolVLMConfig.released, size, f"HuggingFaceTB/SmolVLM-{size.upper()}-Instruct",
        )
        for size in ("256m", "500m")
    },
    **{
        f"smolvlm2-{size}": _profile(
            smolvlm2_config, size, f"HuggingFaceTB/SmolVLM2-{size.upper()}-Video-Instruct",
        )
        for size in ("256m", "500m")
    },
    "smolvlm2-2.2b": _profile(smolvlm2_config, "2.2b", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
    **{
        f"qwen3.5-{size}": _profile(
            Qwen3_5MoeConfig.released, size, f"Qwen/Qwen3.5-{size.upper()}",
        )
        for size in ("35b-a3b", "122b-a10b", "397b-a17b")
    },
}
