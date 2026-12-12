"""Task-specific local model factories."""

from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ...modeling_utils import PreTrainedModel
from ..coai import CoAIConfig, CoAIForCausalLM, CoAIModel
from ..encoder import Encoder, EncoderConfig
from ..resnet import ResNetConfig, ResNetForImageClassification, ResNetModel
from ..vit import ViTConfig, ViTForImageClassification, ViTModel
from .configuration_auto import AutoConfig


class _AutoFactory:
    _registry: dict[type[PretrainedConfig], type[PreTrainedModel]]

    @classmethod
    def register(cls, model: type[PreTrainedModel]) -> None:
        """Register a trusted model class only for the selected task."""
        if not issubclass(model, PreTrainedModel):
            raise TypeError("Expected a PreTrainedModel subclass")
        if model.config_class in cls._registry:
            raise ValueError(f"Model already registered for {model.config_class.model_type}")
        cls._registry[model.config_class] = model

    @classmethod
    def _resolve(cls, config: PretrainedConfig) -> type[PreTrainedModel]:
        if type(config) not in cls._registry:
            raise ValueError(f"{cls.__name__} does not support {type(config).__name__}")
        return cls._registry[type(config)]

    @classmethod
    def from_config(cls, config: PretrainedConfig, **kwargs):
        """Initialize weights from scratch; no network access or implicit downloads."""
        return cls._resolve(config)(config, **kwargs)

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        """Select the task class from configuration, then strictly restore its checkpoint."""
        config = AutoConfig.from_pretrained(directory)
        return cls._resolve(config).from_pretrained(directory, device=device)


class AutoModel(_AutoFactory):
    """Backbones returning hidden states rather than vocabulary logits."""

    _registry = {
        CoAIConfig: CoAIModel, EncoderConfig: Encoder, ViTConfig: ViTModel, ResNetConfig: ResNetModel,
    }


class AutoModelForCausalLM(_AutoFactory):
    """Autoregressive vocabulary models."""

    _registry = {CoAIConfig: CoAIForCausalLM}


class AutoModelForImageClassification(_AutoFactory):
    """Vision backbones with a registered image classification head."""

    _registry = {ViTConfig: ViTForImageClassification, ResNetConfig: ResNetForImageClassification}
