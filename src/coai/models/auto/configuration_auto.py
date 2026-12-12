"""Configuration selection by explicit local model type."""

import json
from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ..coai.configuration_coai import CoAIConfig
from ..encoder.configuration_encoder import EncoderConfig
from ..resnet.configuration_resnet import ResNetConfig
from ..vit.configuration_vit import ViTConfig


class AutoConfig:
    """Resolve only built-in or explicitly registered configuration classes."""

    _registry = {config.model_type: config for config in (CoAIConfig, EncoderConfig, ResNetConfig, ViTConfig)}

    @classmethod
    def register(cls, config_class: type[PretrainedConfig]) -> None:
        if not issubclass(config_class, PretrainedConfig) or not config_class.model_type:
            raise TypeError("Expected a named PretrainedConfig subclass")
        if config_class.model_type in cls._registry:
            raise ValueError(f"Configuration already registered: {config_class.model_type}")
        cls._registry[config_class.model_type] = config_class

    @classmethod
    def for_model(cls, model_type: str, **options):
        if model_type not in cls._registry:
            raise ValueError(f"Unknown local model type: {model_type}")
        return cls._registry[model_type].from_dict(options)

    @classmethod
    def from_pretrained(cls, directory: str | Path):
        values = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or "model_type" not in values:
            raise ValueError("AutoConfig requires model_type in config.json")
        return cls.for_model(**values)
