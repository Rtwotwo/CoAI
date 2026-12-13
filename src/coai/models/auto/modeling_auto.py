"""Task-specific local model factories."""

from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ...modeling_utils import PreTrainedModel
from ..deepseek_v3 import (
    DeepseekV3Config, DeepseekV3Model, DeepseekV3ForCausalLM,
    DeepseekV3ForSequenceClassification, DeepseekV3ForTokenClassification,
)
from ..gemma import (
    GemmaConfig,
    GemmaModel,
    GemmaForCausalLM,
    GemmaForSequenceClassification,
    GemmaForTokenClassification,
)
from ..gemma2 import (
    Gemma2Config,
    Gemma2Model,
    Gemma2ForCausalLM,
    Gemma2ForSequenceClassification,
    Gemma2ForTokenClassification,
)
from ..llama import (
    LlamaConfig, LlamaModel, LlamaForCausalLM,
    LlamaForSequenceClassification, LlamaForTokenClassification,
)
from ..mistral import (
    MistralConfig, MistralModel, MistralForCausalLM,
    MistralForSequenceClassification, MistralForTokenClassification,
)
from ..mixtral import (
    MixtralConfig, MixtralModel, MixtralForCausalLM,
    MixtralForSequenceClassification, MixtralForTokenClassification,
)
from ..qwen2 import (
    Qwen2Config, Qwen2Model, Qwen2ForCausalLM,
    Qwen2ForSequenceClassification, Qwen2ForTokenClassification,
)
from ..qwen3 import (
    Qwen3Config, Qwen3Model, Qwen3ForCausalLM,
    Qwen3ForSequenceClassification, Qwen3ForTokenClassification,
)
from ..dreamer import DreamerConfig, DreamerModel
from ..jamba import JambaConfig, JambaForCausalLM, JambaModel
from ..llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from ..mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from ..vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from ..gpt1 import GPT1Config, GPT1Model, GPT1ForCausalLM, GPT1DoubleHeadsModel
from ..gpt3 import GPT3Config, GPT3Model, GPT3ForCausalLM
from ..gpt_oss import GptOssConfig, GptOssModel, GptOssForCausalLM
from ..hjepa import HJEPAConfig, HJEPAModel
from ..lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from ..vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from ..vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining
from ..dit import DiTConfig, DiTForImageGeneration, DiTModel
from ..ijepa import IJepaConfig, IJepaForPreTraining, IJepaModel
from ..bd3lm import BD3LMConfig, BD3LMModel, BD3LMForMaskedLM
from ..modernbert import ModernBertConfig, ModernBertModel, ModernBertForMaskedLM
from ..mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from ..pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from ..jit import JiTConfig, JiTModel, JiTForImageGeneration
from ..bert import (
    BertForPreTraining, BertForQuestionAnswering, BertForMultipleChoice,
    BertConfig, BertForMaskedLM, BertForSequenceClassification, BertForTokenClassification, BertModel,
)
from ..gpt2 import GPT2Config, GPT2ForCausalLM, GPT2Model
from ..gpt2 import (
    GPT2DoubleHeadsModel, GPT2ForQuestionAnswering,
    GPT2ForSequenceClassification, GPT2ForTokenClassification,
)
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
        DiTConfig: DiTModel, IJepaConfig: IJepaModel,
        BD3LMConfig: BD3LMModel, ModernBertConfig: ModernBertModel,
        MJEPAConfig: MJEPAModel, PJEPAConfig: PJEPAModel, JiTConfig: JiTModel,
        GPT1Config: GPT1Model,
        GPT3Config: GPT3Model,
        GptOssConfig: GptOssModel,
        HJEPAConfig: HJEPAModel,
        LeJEPAConfig: LeJEPAModel,
        VJEPA21Config: VJEPA21Model,
        VLJEPAConfig: VLJEPAModel,
        DeepseekV3Config: DeepseekV3Model,
        GemmaConfig: GemmaModel, Gemma2Config: Gemma2Model,
        LlamaConfig: LlamaModel, MistralConfig: MistralModel, MixtralConfig: MixtralModel,
        Qwen2Config: Qwen2Model, Qwen3Config: Qwen3Model,
        DreamerConfig: DreamerModel, JambaConfig: JambaModel, Mamba2Config: Mamba2Model,
        LLaDAConfig: LLaDAModel, VJEPAConfig: VJEPAModel,
        CoAIConfig: CoAIModel, EncoderConfig: Encoder, ViTConfig: ViTModel, ResNetConfig: ResNetModel,
        BertConfig: BertModel, GPT2Config: GPT2Model, T5Config: T5Model,
        MoonViTConfig: MoonViTModel,
    }


class AutoModelForWorldModeling(_AutoFactory):
    """Select an action-conditioned latent world model."""

    _registry = {DreamerConfig: DreamerModel, HJEPAConfig: HJEPAModel}


class AutoModelForPreTraining(_AutoFactory):
    """Select a native self-supervised predictive model and its training head."""

    _registry = {
        IJepaConfig: IJepaForPreTraining, VJEPAConfig: VJEPAForPreTraining, BertConfig: BertForPreTraining,
        MJEPAConfig: MJEPAForPreTraining,
        PJEPAConfig: PJEPAForPreTraining,
        LeJEPAConfig: LeJEPAForPreTraining, VJEPA21Config: VJEPA21ForPreTraining,
        VLJEPAConfig: VLJEPAForPreTraining,
    }


class AutoModelForCausalLM(_AutoFactory):
    """Autoregressive vocabulary models."""

    _registry = {
        CoAIConfig: CoAIForCausalLM, GPT2Config: GPT2ForCausalLM,
        GPT1Config: GPT1ForCausalLM, GPT3Config: GPT3ForCausalLM, GptOssConfig: GptOssForCausalLM,
        DeepseekV3Config: DeepseekV3ForCausalLM,
        GemmaConfig: GemmaForCausalLM, Gemma2Config: Gemma2ForCausalLM,
        LlamaConfig: LlamaForCausalLM,
        MistralConfig: MistralForCausalLM,
        MixtralConfig: MixtralForCausalLM,
        Qwen2Config: Qwen2ForCausalLM,
        Qwen3Config: Qwen3ForCausalLM,
        Mamba2Config: Mamba2ForCausalLM, JambaConfig: JambaForCausalLM,
    }


class AutoModelForMaskedLM(_AutoFactory):
    """Reconstruct labeled token positions from bidirectional context."""

    _registry = {
        BertConfig: BertForMaskedLM, LLaDAConfig: LLaDAForMaskedLM,
        BD3LMConfig: BD3LMForMaskedLM, ModernBertConfig: ModernBertForMaskedLM,
    }


class AutoModelForSequenceClassification(_AutoFactory):
    """Select a classification head producing one logit vector per sequence."""

    _registry = {
        BertConfig: BertForSequenceClassification,
        GPT2Config: GPT2ForSequenceClassification,
        GemmaConfig: GemmaForSequenceClassification, Gemma2Config: Gemma2ForSequenceClassification,
        LlamaConfig: LlamaForSequenceClassification,
        MistralConfig: MistralForSequenceClassification,
        MixtralConfig: MixtralForSequenceClassification,
        Qwen2Config: Qwen2ForSequenceClassification,
        Qwen3Config: Qwen3ForSequenceClassification,
        DeepseekV3Config: DeepseekV3ForSequenceClassification,
    }


class AutoModelForTokenClassification(_AutoFactory):
    """Select a classification head producing one logit vector per token."""

    _registry = {
        BertConfig: BertForTokenClassification,
        GPT2Config: GPT2ForTokenClassification,
        GemmaConfig: GemmaForTokenClassification, Gemma2Config: Gemma2ForTokenClassification,
        LlamaConfig: LlamaForTokenClassification,
        MistralConfig: MistralForTokenClassification,
        MixtralConfig: MixtralForTokenClassification,
        Qwen2Config: Qwen2ForTokenClassification,
        Qwen3Config: Qwen3ForTokenClassification,
        DeepseekV3Config: DeepseekV3ForTokenClassification,
    }


class AutoModelForQuestionAnswering(_AutoFactory):
    """Select a model predicting the endpoints of an extractive span."""

    _registry = {GPT2Config: GPT2ForQuestionAnswering, BertConfig: BertForQuestionAnswering}


class AutoModelForMultipleChoice(_AutoFactory):
    """Select a model ranking independently encoded alternatives."""

    _registry = {
        GPT1Config: GPT1DoubleHeadsModel,
        GPT2Config: GPT2DoubleHeadsModel,
        BertConfig: BertForMultipleChoice,
    }


class AutoModelForSeq2SeqLM(_AutoFactory):
    """Select an encoder-decoder vocabulary head for conditional generation."""

    _registry = {T5Config: T5ForConditionalGeneration}


class AutoModelForImageGeneration(_AutoFactory):
    """Select a model with a training objective and reverse image sampler."""

    _registry = {DiTConfig: DiTForImageGeneration, JiTConfig: JiTForImageGeneration}


class AutoModelForImageClassification(_AutoFactory):
    """Vision backbones with a registered image classification head."""

    _registry = {ViTConfig: ViTForImageClassification, ResNetConfig: ResNetForImageClassification}
