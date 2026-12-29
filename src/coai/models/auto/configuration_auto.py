"""Configuration selection by explicit local model type."""

import json
from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ..vlm.mllama.configuration_mllama import MllamaConfig
from ..lm.gemma3.configuration_gemma3 import Gemma3TextConfig
from ..vlm.gemma3_vl.configuration_gemma3_vl import Gemma3Config
from ..vlm.idefics3.configuration_idefics3 import Idefics3Config
from ..vlm.smolvlm.configuration_smolvlm import SmolVLMConfig
from ..vlm.internvl.configuration_internvl import InternVLConfig
from ..vlm.mistral3.configuration_mistral3 import Mistral3Config
from ..vlm.ministral3.configuration_ministral3 import Ministral3Config
from ..vlm.llava.configuration_llava import LlavaConfig
from ..vlm.llava_next.configuration_llava_next import LlavaNextConfig
from ..vlm.llava_next_video.configuration_llava_next_video import LlavaNextVideoConfig
from ..vlm.loopvl.configuration_loopvl import LoopVLConfig
from ..lm.hrm_text.configuration_hrm_text import HrmTextConfig
from ..lm.ouro.configuration_ouro import OuroConfig
from ..lm.glm_loop.configuration_glm_loop import GlmLoopConfig
from ..lm.minimax_m2.configuration_minimax_m2 import MiniMaxM2Config
from ..alm.moshi.configuration_moshi import MoshiConfig
from ..lm.huginn.configuration_huginn import HuginnConfig
from ..jepa.music_jepa.configuration_music_jepa import MusicJEPAConfig
from ..lm.cohere.configuration_cohere import CohereConfig
from ..lm.cohere2.configuration_cohere2 import Cohere2Config
from ..vlm.aya_vision.configuration_aya_vision import AyaVisionConfig
from ..vlm.paligemma.configuration_paligemma import PaliGemmaConfig
from ..vlm.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from ..vlm.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from ..vlm.qwen3_5_vl import Qwen3_5Config
from ..vlm.qwen3_5_moe_vl import Qwen3_5MoeConfig
from ..jepa.lewm.configuration_lewm import LeWMConfig
from ..jepa.lewam.configuration_lewam import LeWAMConfig
from ..lm.glm4.configuration_glm4 import Glm4Config
from ..lm.kimi_k2.configuration_kimi_k2 import KimiK2Config
from ..lm.bd3lm.configuration_bd3lm import BD3LMConfig
from ..lm.modernbert.configuration_modernbert import ModernBertConfig
from ..jepa.mjepa.configuration_mjepa import MJEPAConfig
from ..jepa.pjepa.configuration_pjepa import PJEPAConfig
from ..vlm.jit.configuration_jit import JiTConfig
from ..lm.gpt1.configuration_gpt1 import GPT1Config
from ..lm.gpt3.configuration_gpt3 import GPT3Config
from ..lm.gpt_oss.configuration_gpt_oss import GptOssConfig
from ..jepa.vjepa2_ac.configuration_vjepa2_ac import VJEPA2ACConfig
from ..jepa.hjepa.configuration_hjepa import HJEPAConfig
from ..jepa.lejepa.configuration_lejepa import LeJEPAConfig
from ..jepa.vjepa21.configuration_vjepa21 import VJEPA21Config
from ..jepa.vljepa.configuration_vljepa import VLJEPAConfig
from ..lm.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from ..lm.gemma.configuration_gemma import GemmaConfig
from ..lm.gemma2.configuration_gemma2 import Gemma2Config
from ..lm.llama.configuration_llama import LlamaConfig
from ..lm.llama4.configuration_llama4 import Llama4TextConfig
from ..vlm.llama4_vl.configuration_llama4_vl import Llama4Config
from ..lm.mistral.configuration_mistral import MistralConfig
from ..lm.mixtral.configuration_mixtral import MixtralConfig
from ..lm.qwen2.configuration_qwen2 import Qwen2Config
from ..lm.qwen3.configuration_qwen3 import Qwen3Config
from ..lm.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from ..lm.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from ..lm.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from ..jepa.dreamer.configuration_dreamer import DreamerConfig
from ..lm.jamba.configuration_jamba import JambaConfig
from ..lm.llada.configuration_llada import LLaDAConfig
from ..lm.mamba2.configuration_mamba2 import Mamba2Config
from ..jepa.vjepa.configuration_vjepa import VJEPAConfig
from ..vlm.dit.configuration_dit import DiTConfig
from ..vg.wan.configuration_wan import WanConfig
from ..jepa.ijepa.configuration_ijepa import IJepaConfig
from ..lm.bert.configuration_bert import BertConfig
from ..lm.gpt2.configuration_gpt2 import GPT2Config
from ..vlm.moonvit.configuration_moonvit import MoonViTConfig
from ..lm.t5.configuration_t5 import T5Config
from ..lm.coai.configuration_coai import CoAIConfig
from ..lm.encoder.configuration_encoder import EncoderConfig
from ..vlm.resnet.configuration_resnet import ResNetConfig
from ..vlm.vit.configuration_vit import ViTConfig


class AutoConfig:
    """Resolve only built-in or explicitly registered configuration classes."""

    _registry = {config.model_type: config for config in (
        MllamaConfig,
        Gemma3Config, Gemma3TextConfig, Idefics3Config,
        SmolVLMConfig, InternVLConfig, Mistral3Config, Ministral3Config, LlavaConfig, LlavaNextConfig,
        LlavaNextVideoConfig,
        Llama4TextConfig, Llama4Config,
        LoopVLConfig, HrmTextConfig, MusicJEPAConfig,
        OuroConfig, MoshiConfig,
        GlmLoopConfig, MiniMaxM2Config,
        HuginnConfig,
        CohereConfig, Cohere2Config, AyaVisionConfig,
        PaliGemmaConfig,
        LeWMConfig, LeWAMConfig, Glm4Config, KimiK2Config, Qwen2_5_VLConfig, Qwen3VLConfig, Qwen3_5Config,
        Qwen3_5MoeConfig,
        GemmaConfig, Gemma2Config,
        DiTConfig, IJepaConfig,
        WanConfig,
        BD3LMConfig, ModernBertConfig, MJEPAConfig, PJEPAConfig, JiTConfig,
        GPT1Config, GPT3Config, GptOssConfig,
        VJEPA2ACConfig, HJEPAConfig, LeJEPAConfig, VJEPA21Config, VLJEPAConfig,
        DeepseekV3Config,
        Qwen3_5TextConfig, Qwen3_5MoeTextConfig,
        LlamaConfig, MistralConfig, MixtralConfig, Qwen2Config, Qwen3Config,
        Qwen3MoeConfig,
        DreamerConfig, JambaConfig, LLaDAConfig, Mamba2Config, VJEPAConfig,
        BertConfig, CoAIConfig, EncoderConfig, GPT2Config, MoonViTConfig, ResNetConfig, T5Config, ViTConfig,
    )}

    @classmethod
    def register(cls, config_class: type[PretrainedConfig]) -> None:
        if not issubclass(config_class, PretrainedConfig) or not config_class.model_type:
            raise TypeError("Expected a named PretrainedConfig subclass")
        if config_class.model_type in cls._registry:
            raise ValueError(f"Configuration already registered: {config_class.model_type}")
        cls._registry[config_class.model_type] = config_class

    @classmethod
    def for_model(cls, model_type: str, **options):
        # Mistral Small 3.1 and Ministral 3 share an upstream wrapper.
        # The nested decoder selects the rotary and query scaling rules.
        # https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json
        text = options.get("text_config")
        if model_type == "mistral3" and isinstance(text, dict) and text.get("model_type") == "ministral3":
            return Ministral3Config.from_dict({"model_type": model_type, **options})
        if model_type == "gpt2":
            return GPT2Config.from_dict({"model_type": model_type, **options})
        if model_type not in cls._registry:
            raise ValueError(f"Unknown local model type: {model_type}")
        return cls._registry[model_type].from_dict(options)

    @classmethod
    def from_pretrained(cls, directory: str | Path):
        values = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or "model_type" not in values:
            raise ValueError("AutoConfig requires model_type in config.json")
        return cls.for_model(**values)


# Capture the shipped layout before user registration. A package is the
# parent of its configuration module. This keeps the catalog and legacy
# import aliases aligned without a second handwritten list of families.
BUILTIN_PACKAGES = {
    key: config.__module__.rpartition(".")[0]
    for key, config in AutoConfig._registry.items()
}
