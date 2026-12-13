"""Model configurations and reusable decoder architectures."""

from ..generation import sample_next
from .deepseek_v3 import DeepseekV3Config, DeepseekV3Model, DeepseekV3ForCausalLM
from .llama import LlamaConfig, LlamaModel, LlamaForCausalLM
from .mistral import MistralConfig, MistralModel, MistralForCausalLM
from .mixtral import MixtralConfig, MixtralModel, MixtralForCausalLM
from .qwen2 import Qwen2Config, Qwen2Model, Qwen2ForCausalLM
from .qwen3 import Qwen3Config, Qwen3Model, Qwen3ForCausalLM
from .auto import (
    AutoModelForPreTraining,
    AutoModelForWorldModeling,
    AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageClassification,
    AutoModelForMaskedLM, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
)
from .bert import (
    BertConfig, BertForMaskedLM, BertForSequenceClassification, BertForTokenClassification, BertModel,
)
from .gpt2 import GPT2Config, GPT2ForCausalLM, GPT2Model
from .moonvit import MoonViTConfig, MoonViTModel
from .t5 import T5Config, T5ForConditionalGeneration, T5Model
from .coai import CausalLM, CoAIConfig, CoAIForCausalLM, CoAIModel, DecoderBlock, DecoderConfig, build_attention
from .diamond import DiamondBatch, DiamondConfig, DiamondModel, DiamondPlanner
from .dreamer import DreamerConfig, DreamerModel
from .jamba import JambaConfig, JambaForCausalLM, JambaModel
from .llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from .mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from .vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from .auto.catalog import Architecture, list_architectures
from ..components.diffusion import DiffusionTransformer
from .encoder import Encoder, EncoderBlock, EncoderConfig, Seq2SeqTransformer
from ..components.multimodal import ActionPredictor, ContrastiveModel, QueryBridge, VisionLanguageModel
from ..components.multi_token import DraftResult, MultiTokenPredictor
from ..components.sequence import RecurrentEncoder
from .resnet import ResNetConfig, ResNetForImageClassification, ResNetModel
from .vit import ViTConfig, ViTForImageClassification, ViTModel
from ..components.vision import DINOLoss, PatchEmbedding, PointEncoder, ResNet, VisionTransformer, update_teacher

# Preserve imports from pre-0.8 checkpoints without duplicating definitions.
from ..compat import install_model_aliases as _install_model_aliases

_install_model_aliases()

__all__ = [
    "DeepseekV3Config", "DeepseekV3Model", "DeepseekV3ForCausalLM",
    "LlamaConfig", "LlamaModel", "LlamaForCausalLM",
    "MistralConfig", "MistralModel", "MistralForCausalLM",
    "MixtralConfig", "MixtralModel", "MixtralForCausalLM",
    "Qwen2Config", "Qwen2Model", "Qwen2ForCausalLM",
    "Qwen3Config", "Qwen3Model", "Qwen3ForCausalLM",
    "Architecture", "list_architectures", "AutoModelForPreTraining",
    "DreamerConfig", "DreamerModel",
    "JambaConfig", "JambaForCausalLM", "JambaModel",
    "LLaDAConfig", "LLaDAForMaskedLM", "LLaDAModel",
    "Mamba2Config", "Mamba2ForCausalLM", "Mamba2Model",
    "VJEPAConfig", "VJEPAForPreTraining", "VJEPAModel",
    "AutoModelForWorldModeling", "DiamondBatch", "DiamondConfig", "DiamondModel", "DiamondPlanner",
    "MoonViTConfig", "MoonViTModel",
    "AutoModelForMaskedLM", "AutoModelForSeq2SeqLM", "AutoModelForSequenceClassification",
    "AutoModelForTokenClassification", "BertConfig", "BertForMaskedLM", "BertModel",
    "BertForSequenceClassification", "BertForTokenClassification",
    "GPT2Config", "GPT2Model", "GPT2ForCausalLM", "T5Config", "T5Model", "T5ForConditionalGeneration",
    "AutoModelForImageClassification", "ResNetConfig", "ResNetForImageClassification", "ResNetModel",
    "ViTConfig", "ViTForImageClassification", "ViTModel",
    "AutoConfig", "AutoModel", "AutoModelForCausalLM", "CoAIConfig", "CoAIForCausalLM", "CoAIModel",
    "DraftResult", "MultiTokenPredictor",
    "ActionPredictor", "CausalLM", "ContrastiveModel", "DINOLoss", "DecoderBlock",
    "DecoderConfig", "DiffusionTransformer", "Encoder", "EncoderBlock", "EncoderConfig",
    "PatchEmbedding", "PointEncoder", "QueryBridge", "RecurrentEncoder", "ResNet",
    "Seq2SeqTransformer", "VisionLanguageModel", "VisionTransformer", "build_attention",
    "sample_next", "update_teacher",
]
