"""Official image and video geometries used by the shared training planner.

Keep sources next to the public identifiers. The configuration factories
own all architectural constants and remain usable independently of training.
"""

from functools import partial

from ...models.vision_language.llava import LlavaConfig
from ...models.vision_language.llava_next import LlavaNextConfig
from ...models.vision_language.llava_next_video import LlavaNextVideoConfig
from ...models.vision_language.llama4_vl import Llama4Config
from ...models.vision_language.ministral3 import Ministral3Config
from ...models.vision_language.mistral3 import Mistral3Config
from ...models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig
from ...models.vision_language.smolvlm import SmolVLMConfig, smolvlm2_config


# Pin configuration metadata independently of generation and weight files.
# A subsequent repository update must not change the meaning of a recipe.
_REVISIONS = {
    "unsloth/Llama-4-Scout-17B-16E": "62d69dc0a79bb9251fe44d1397ddf34fc23e1068",
    "unsloth/Llama-4-Scout-17B-16E-Instruct": "afd8e498c87bda51c7ea8ec68ea2f7c066e6340b",
    "unsloth/Llama-4-Maverick-17B-128E": "764d2884ed58223ffc67f6904a32d3dc9a6267d7",
    "unsloth/Llama-4-Maverick-17B-128E-Instruct": "86c5ecb6f2fbddf604c60120125fb202e09f2556",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503": "6422280d08bb8453a133c022ef110d6fdef41559",
    "mistralai/Ministral-3-3B-Base-2512": "6f9c4b12a95b139af68670a6713616b757923735",
    "mistralai/Ministral-3-8B-Base-2512": "d4883f9b36aa2e5d775730d3fdba3d30de51a8ef",
    "mistralai/Ministral-3-14B-Base-2512": "5b0ceedbb42dff466ae60b258ba296f32da51384",
    "llava-hf/llava-v1.6-vicuna-7b-hf": "c916e6cdcd760b4cecd1dd4907f84ac649f93b23",
    "llava-hf/LLaVA-NeXT-Video-7B-hf": "f417d9edeb69a9eaa88283780332d00ce3c66593",
    "llava-hf/llava-v1.6-vicuna-13b-hf": "745cfbdb14dfeff9bcc6eb731937102e88ea3024",
    "llava-hf/llava-1.5-7b-hf": "b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
    "llava-hf/llava-1.5-13b-hf": "5dda2880bda009266dda7c4baff660b95ca64540",
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct": "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct": "be92141c8d0ceb98596a923c308ac2bbb4a7c466",
    "Qwen/Qwen3.5-35B-A3B": "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    "Qwen/Qwen3.5-122B-A10B": "dc4d348443bc740c68e2d77492492c11606384d5",
    "Qwen/Qwen3.5-397B-A17B": "8472618112abcbd45acbcdc58436aff4233c23f7",
    "HuggingFaceTB/SmolVLM-256M-Instruct": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
    "HuggingFaceTB/SmolVLM-500M-Instruct": "753c1752602b5e739af7a7fa6947a635051897a3",
}


def _profile(factory, size, repo):
    return partial(factory, size), f"https://huggingface.co/{repo}/blob/{_REVISIONS[repo]}/config.json"


PROFILES = {
    # These public mirrors expose the original floating-point shapes.
    # The base and instruction-tuned releases use different context limits.
    "llama4-scout-17b-16e": _profile(
        Llama4Config.released, "scout-base", "unsloth/Llama-4-Scout-17B-16E",
    ),
    "llama4-scout-17b-16e-instruct": _profile(
        Llama4Config.released, "scout", "unsloth/Llama-4-Scout-17B-16E-Instruct",
    ),
    "llama4-maverick-17b-128e": _profile(
        Llama4Config.released, "maverick-base", "unsloth/Llama-4-Maverick-17B-128E",
    ),
    "llama4-maverick-17b-128e-instruct": _profile(
        Llama4Config.released, "maverick", "unsloth/Llama-4-Maverick-17B-128E-Instruct",
    ),
    "llava-next-video-7b": _profile(
        LlavaNextVideoConfig.released, "7b", "llava-hf/LLaVA-NeXT-Video-7B-hf",
    ),
    # The 3.2-2506 update uses the same native dimensions. Keep a single
    # geometry for both revisions and validate the local config at load time.
    # https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/95a6d26c4bfb886c58daf9d3f7332c857cb27b43/config.json
    "mistral-small-24b": (
        Mistral3Config.released,
        "https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/"
        + _REVISIONS["mistralai/Mistral-Small-3.1-24B-Instruct-2503"] + "/config.json",
    ),
    **{
        f"ministral-3-{size}": _profile(
            Ministral3Config.released, size, f"mistralai/Ministral-3-{size.upper()}-Base-2512",
        )
        for size in ("3b", "8b", "14b")
    },
    **{
        f"llava-next-vicuna-{size}": _profile(
            LlavaNextConfig.released, size, f"llava-hf/llava-v1.6-vicuna-{size}-hf",
        )
        for size in ("7b", "13b")
    },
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
