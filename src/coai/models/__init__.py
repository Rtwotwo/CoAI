"""Model configurations and reusable decoder architectures."""

from ..components.diffusion import DiffusionTransformer
from ..components.multi_token import DraftResult, MultiTokenPredictor
from ..components.multimodal import ActionPredictor, ContrastiveModel, QueryBridge, VisionLanguageModel
from ..components.sequence import RecurrentEncoder
from ..components.vision import (
    DINOLoss,
    PatchEmbedding,
    PointEncoder,
    ResNet,
    VisionTransformer,
    update_teacher,
)
from ..generation import sample_next
from .auto import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageGeneration,
    AutoModelForImageClassification,
    AutoModelForMaskedLM,
    AutoModelForMultipleChoice,
    AutoModelForPreTraining,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelForWorldModeling,
)
from .auto.catalog import Architecture, list_architectures
from .bert import (
    BertConfig,
    BertForMaskedLM,
    BertForMultipleChoice,
    BertForPreTraining,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
)
from .coai import (
    CausalLM,
    CoAIConfig,
    CoAIForCausalLM,
    CoAIModel,
    DecoderBlock,
    DecoderConfig,
    build_attention,
)
from .deepseek_v3 import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    DeepseekV3ForSequenceClassification,
    DeepseekV3ForTokenClassification,
    DeepseekV3Model,
)
from .dit import DiTConfig, DiTForImageGeneration, DiTModel
from .ijepa import IJepaConfig, IJepaForPreTraining, IJepaModel
from .dreamer import DreamerConfig, DreamerModel
from .encoder import Encoder, EncoderBlock, EncoderConfig, Seq2SeqTransformer
from .gpt2 import (
    GPT2Config,
    GPT2DoubleHeadsModel,
    GPT2ForCausalLM,
    GPT2ForQuestionAnswering,
    GPT2ForSequenceClassification,
    GPT2ForTokenClassification,
    GPT2LMHeadModel,
    GPT2Model,
)
from .jamba import JambaConfig, JambaForCausalLM, JambaModel
from .llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from .gemma import (
    GemmaConfig,
    GemmaModel,
    GemmaForCausalLM,
    GemmaForSequenceClassification,
    GemmaForTokenClassification,
)
from .gemma2 import (
    Gemma2Config,
    Gemma2Model,
    Gemma2ForCausalLM,
    Gemma2ForSequenceClassification,
    Gemma2ForTokenClassification,
)
from .llama import (
    LlamaConfig,
    LlamaForCausalLM,
    LlamaForSequenceClassification,
    LlamaForTokenClassification,
    LlamaModel,
)
from .mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from .mistral import (
    MistralConfig,
    MistralForCausalLM,
    MistralForSequenceClassification,
    MistralForTokenClassification,
    MistralModel,
)
from .mixtral import (
    MixtralConfig,
    MixtralForCausalLM,
    MixtralForSequenceClassification,
    MixtralForTokenClassification,
    MixtralModel,
)
from .moonvit import MoonViTBatch, MoonViTConfig, MoonViTModel
from .qwen2 import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2ForSequenceClassification,
    Qwen2ForTokenClassification,
    Qwen2Model,
)
from .qwen3 import (
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3ForSequenceClassification,
    Qwen3ForTokenClassification,
    Qwen3Model,
)
from .resnet import ResNetConfig, ResNetForImageClassification, ResNetModel
from .t5 import T5Config, T5ForConditionalGeneration, T5Model
from .vit import ViTConfig, ViTForImageClassification, ViTModel
from .vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from .gpt1 import GPT1Config, GPT1Model, GPT1ForCausalLM, GPT1DoubleHeadsModel
from .bd3lm import BD3LMConfig, BD3LMModel, BD3LMForMaskedLM
from .modernbert import ModernBertConfig, ModernBertModel, ModernBertForMaskedLM
from .mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from .pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from .jit import JiTConfig, JiTModel, JiTForImageGeneration
from .gpt3 import GPT3Config, GPT3Model, GPT3ForCausalLM
from .gpt_oss import GptOssConfig, GptOssModel, GptOssForCausalLM
from .hjepa import HJEPAConfig, HJEPAModel
from .lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from .vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from .vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining

# Preserve imports from pre-0.8 checkpoints without duplicating definitions.
from ..compat import install_model_aliases as _install_model_aliases

_install_model_aliases()

__all__ = [
    "BD3LMConfig",
    "BD3LMModel",
    "BD3LMForMaskedLM",
    "ModernBertConfig",
    "ModernBertModel",
    "ModernBertForMaskedLM",
    "MJEPAConfig",
    "PJEPAConfig",
    "MJEPAModel",
    "PJEPAModel",
    "MJEPAForPreTraining",
    "PJEPAForPreTraining",
    "JiTConfig",
    "JiTModel",
    "JiTForImageGeneration",
    "ActionPredictor",
    "Architecture",
    "AutoConfig",
    "AutoModel",
    "AutoModelForCausalLM",
    "AutoModelForImageGeneration",
    "AutoModelForImageClassification",
    "AutoModelForMaskedLM",
    "AutoModelForMultipleChoice",
    "AutoModelForPreTraining",
    "AutoModelForQuestionAnswering",
    "AutoModelForSeq2SeqLM",
    "AutoModelForSequenceClassification",
    "AutoModelForTokenClassification",
    "AutoModelForWorldModeling",
    "BertConfig",
    "BertForMaskedLM",
    "BertForMultipleChoice",
    "BertForPreTraining",
    "BertForQuestionAnswering",
    "BertForSequenceClassification",
    "BertForTokenClassification",
    "BertModel",
    "CausalLM",
    "CoAIConfig",
    "CoAIForCausalLM",
    "CoAIModel",
    "ContrastiveModel",
    "DINOLoss",
    "DecoderBlock",
    "DecoderConfig",
    "DeepseekV3Config",
    "DeepseekV3ForCausalLM",
    "DeepseekV3ForSequenceClassification",
    "DeepseekV3ForTokenClassification",
    "DeepseekV3Model",
    "DiTConfig",
    "DiTForImageGeneration",
    "DiTModel",
    "IJepaConfig",
    "IJepaForPreTraining",
    "IJepaModel",
    "DiffusionTransformer",
    "DraftResult",
    "DreamerConfig",
    "DreamerModel",
    "Encoder",
    "EncoderBlock",
    "EncoderConfig",
    "GemmaConfig",
    "GemmaModel",
    "GemmaForCausalLM",
    "GemmaForSequenceClassification",
    "GemmaForTokenClassification",
    "Gemma2Config",
    "Gemma2Model",
    "Gemma2ForCausalLM",
    "Gemma2ForSequenceClassification",
    "Gemma2ForTokenClassification",
    "GPT2Config",
    "GPT2DoubleHeadsModel",
    "GPT2ForCausalLM",
    "GPT2ForQuestionAnswering",
    "GPT2ForSequenceClassification",
    "GPT2ForTokenClassification",
    "GPT2LMHeadModel",
    "GPT2Model",
    "JambaConfig",
    "JambaForCausalLM",
    "JambaModel",
    "LLaDAConfig",
    "LLaDAForMaskedLM",
    "LLaDAModel",
    "LlamaConfig",
    "LlamaForCausalLM",
    "LlamaForSequenceClassification",
    "LlamaForTokenClassification",
    "LlamaModel",
    "Mamba2Config",
    "Mamba2ForCausalLM",
    "Mamba2Model",
    "MistralConfig",
    "MistralForCausalLM",
    "MistralForSequenceClassification",
    "MistralForTokenClassification",
    "MistralModel",
    "MixtralConfig",
    "MixtralForCausalLM",
    "MixtralForSequenceClassification",
    "MixtralForTokenClassification",
    "MixtralModel",
    "MoonViTBatch",
    "MoonViTConfig",
    "MoonViTModel",
    "MultiTokenPredictor",
    "PatchEmbedding",
    "PointEncoder",
    "QueryBridge",
    "Qwen2Config",
    "Qwen2ForCausalLM",
    "Qwen2ForSequenceClassification",
    "Qwen2ForTokenClassification",
    "Qwen2Model",
    "Qwen3Config",
    "Qwen3ForCausalLM",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
    "Qwen3Model",
    "RecurrentEncoder",
    "ResNet",
    "ResNetConfig",
    "ResNetForImageClassification",
    "ResNetModel",
    "Seq2SeqTransformer",
    "T5Config",
    "T5ForConditionalGeneration",
    "T5Model",
    "VJEPAConfig",
    "GPT1Config",
    "GPT1Model",
    "GPT1ForCausalLM",
    "GPT1DoubleHeadsModel",
    "GPT3Config",
    "GPT3Model",
    "GPT3ForCausalLM",
    "GptOssConfig",
    "GptOssModel",
    "GptOssForCausalLM",
    "HJEPAConfig",
    "HJEPAModel",
    "LeJEPAConfig",
    "LeJEPAModel",
    "LeJEPAForPreTraining",
    "VJEPA21Config",
    "VJEPA21Model",
    "VJEPA21ForPreTraining",
    "VLJEPAConfig",
    "VLJEPAModel",
    "VLJEPAForPreTraining",
    "VJEPAForPreTraining",
    "VJEPAModel",
    "ViTConfig",
    "ViTForImageClassification",
    "ViTModel",
    "VisionLanguageModel",
    "VisionTransformer",
    "build_attention",
    "list_architectures",
    "sample_next",
    "update_teacher",
]
