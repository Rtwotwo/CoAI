"""Configuration selection by explicit local model type."""

import json
from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ..bd3lm.configuration_bd3lm import BD3LMConfig
from ..modernbert.configuration_modernbert import ModernBertConfig
from ..mjepa.configuration_mjepa import MJEPAConfig
from ..pjepa.configuration_pjepa import PJEPAConfig
from ..jit.configuration_jit import JiTConfig
from ..gpt1.configuration_gpt1 import GPT1Config
from ..gpt3.configuration_gpt3 import GPT3Config
from ..gpt_oss.configuration_gpt_oss import GptOssConfig
from ..hjepa.configuration_hjepa import HJEPAConfig
from ..lejepa.configuration_lejepa import LeJEPAConfig
from ..vjepa21.configuration_vjepa21 import VJEPA21Config
from ..vljepa.configuration_vljepa import VLJEPAConfig
from ..deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from ..gemma.configuration_gemma import GemmaConfig
from ..gemma2.configuration_gemma2 import Gemma2Config
from ..llama.configuration_llama import LlamaConfig
from ..mistral.configuration_mistral import MistralConfig
from ..mixtral.configuration_mixtral import MixtralConfig
from ..qwen2.configuration_qwen2 import Qwen2Config
from ..qwen3.configuration_qwen3 import Qwen3Config
from ..dreamer.configuration_dreamer import DreamerConfig
from ..jamba.configuration_jamba import JambaConfig
from ..llada.configuration_llada import LLaDAConfig
from ..mamba2.configuration_mamba2 import Mamba2Config
from ..vjepa.configuration_vjepa import VJEPAConfig
from ..dit.configuration_dit import DiTConfig
from ..ijepa.configuration_ijepa import IJepaConfig
from ..bert.configuration_bert import BertConfig
from ..gpt2.configuration_gpt2 import GPT2Config
from ..moonvit.configuration_moonvit import MoonViTConfig
from ..t5.configuration_t5 import T5Config
from ..coai.configuration_coai import CoAIConfig
from ..encoder.configuration_encoder import EncoderConfig
from ..resnet.configuration_resnet import ResNetConfig
from ..vit.configuration_vit import ViTConfig


class AutoConfig:
    """Resolve only built-in or explicitly registered configuration classes."""

    _registry = {config.model_type: config for config in (
        GemmaConfig, Gemma2Config,
        DiTConfig, IJepaConfig,
        BD3LMConfig, ModernBertConfig, MJEPAConfig, PJEPAConfig, JiTConfig,
        GPT1Config, GPT3Config, GptOssConfig,
        HJEPAConfig, LeJEPAConfig, VJEPA21Config, VLJEPAConfig,
        DeepseekV3Config,
        LlamaConfig, MistralConfig, MixtralConfig, Qwen2Config, Qwen3Config,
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
