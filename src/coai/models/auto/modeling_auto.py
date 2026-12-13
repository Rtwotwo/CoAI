"""Task-specific local model factories."""

from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ...modeling_utils import PreTrainedModel
from ..deepseek_v3 import DeepseekV3Config, DeepseekV3Model, DeepseekV3ForCausalLM
from ..llama import LlamaConfig, LlamaModel, LlamaForCausalLM
from ..mistral import MistralConfig, MistralModel, MistralForCausalLM
from ..mixtral import MixtralConfig, MixtralModel, MixtralForCausalLM
from ..qwen2 import Qwen2Config, Qwen2Model, Qwen2ForCausalLM
from ..qwen3 import Qwen3Config, Qwen3Model, Qwen3ForCausalLM
from ..dreamer import DreamerConfig, DreamerModel
from ..jamba import JambaConfig, JambaForCausalLM, JambaModel
from ..llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from ..mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from ..vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from ..diamond import DiamondConfig, DiamondModel
from ..bert import (
    BertConfig, BertForMaskedLM, BertForSequenceClassification, BertForTokenClassification, BertModel,
)
from ..gpt2 import GPT2Config, GPT2ForCausalLM, GPT2Model
from ..moonvit import MoonViTConfig, MoonViTModel
from ..t5 import T5Config, T5ForConditionalGeneration, T5Model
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
    """Select the native backbone or integrated world model for each family."""

    _registry = {
        DiamondConfig: DiamondModel,
        DeepseekV3Config: DeepseekV3Model,
        LlamaConfig: LlamaModel, MistralConfig: MistralModel, MixtralConfig: MixtralModel,
        Qwen2Config: Qwen2Model, Qwen3Config: Qwen3Model,
        DreamerConfig: DreamerModel, JambaConfig: JambaModel, Mamba2Config: Mamba2Model,
        LLaDAConfig: LLaDAModel, VJEPAConfig: VJEPAModel,
        CoAIConfig: CoAIModel, EncoderConfig: Encoder, ViTConfig: ViTModel, ResNetConfig: ResNetModel,
        BertConfig: BertModel, GPT2Config: GPT2Model, T5Config: T5Model,
        MoonViTConfig: MoonViTModel,
    }


class AutoModelForWorldModeling(_AutoFactory):
    """Select an action-conditioned simulator with a trainable policy."""

    _registry = {DiamondConfig: DiamondModel, DreamerConfig: DreamerModel}


class AutoModelForPreTraining(_AutoFactory):
    """Select a native self-supervised predictive model and its training head."""

    _registry = {VJEPAConfig: VJEPAForPreTraining}


class AutoModelForCausalLM(_AutoFactory):
    """Autoregressive vocabulary models."""

    _registry = {
        CoAIConfig: CoAIForCausalLM, GPT2Config: GPT2ForCausalLM,
        DeepseekV3Config: DeepseekV3ForCausalLM,
        LlamaConfig: LlamaForCausalLM,
        MistralConfig: MistralForCausalLM,
        MixtralConfig: MixtralForCausalLM,
        Qwen2Config: Qwen2ForCausalLM,
        Qwen3Config: Qwen3ForCausalLM,
        Mamba2Config: Mamba2ForCausalLM, JambaConfig: JambaForCausalLM,
    }


class AutoModelForMaskedLM(_AutoFactory):
    """Reconstruct labeled token positions from bidirectional context."""

    _registry = {BertConfig: BertForMaskedLM, LLaDAConfig: LLaDAForMaskedLM}


class AutoModelForSequenceClassification(_AutoFactory):
    """Select a classification head producing one logit vector per sequence."""

    _registry = {BertConfig: BertForSequenceClassification}


class AutoModelForTokenClassification(_AutoFactory):
    """Select a classification head producing one logit vector per token."""

    _registry = {BertConfig: BertForTokenClassification}


class AutoModelForSeq2SeqLM(_AutoFactory):
    """Select an encoder-decoder vocabulary head for conditional generation."""

    _registry = {T5Config: T5ForConditionalGeneration}


class AutoModelForImageClassification(_AutoFactory):
    """Vision backbones with a registered image classification head."""

    _registry = {ViTConfig: ViTForImageClassification, ResNetConfig: ResNetForImageClassification}
