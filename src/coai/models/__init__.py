"""Domain-organized model families and task factories with stable public exports."""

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
    AutoModelForVideoGeneration,
    AutoModelForImageTextToText,
    AutoModelForAudioTextToAudio,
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
from .auto.catalog import Architecture, list_architectures, list_domains
from .vision_language.mllama import (
    MllamaConfig,
    MllamaTextConfig,
    MllamaVisionConfig,
    MllamaModel,
    MllamaForConditionalGeneration,
    MllamaProcessor,
    MllamaVisionMemory,
)
from .vision_language.paligemma import (
    PaliGemmaConfig,
    PaliGemmaTextConfig,
    PaliGemmaVisionConfig,
    PaliGemmaProcessor,
    PaliGemmaModel,
    PaliGemmaForConditionalGeneration,
)
from .vision_language.qwen2_5_vl import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLTextConfig,
    Qwen2_5_VLVisionConfig,
    Qwen2_5_VLModel,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
)
from .vision_language.qwen3_5_moe_vl import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeModel,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessor,
    Qwen3_5MoeMTP,
)
from .vision_language.qwen3_5_vl import (
    Qwen3_5Config,
    Qwen3_5VisionConfig,
    Qwen3_5Model,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Processor,
    Qwen3_5MTP,
)
from .vision_language.qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    Qwen3VLModel,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)
from .jepa.lewm import LeWMConfig, LeWMModel
from .jepa.lewam import LeWAMConfig, LeWAMModel
from .language.glm4 import (
    Glm4Config,
    Glm4Model,
    Glm4ForCausalLM,
    Glm4ForSequenceClassification,
    Glm4ForTokenClassification,
)
from .language.kimi_k2 import (
    KimiK2Config,
    KimiK2Model,
    KimiK2ForCausalLM,
    KimiK2ForSequenceClassification,
    KimiK2ForTokenClassification,
)
from .language.bert import (
    BertConfig,
    BertForMaskedLM,
    BertForMultipleChoice,
    BertForPreTraining,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
)
from .language.coai import (
    CausalLM,
    CoAIConfig,
    CoAIForCausalLM,
    CoAIModel,
    DecoderBlock,
    DecoderConfig,
    build_attention,
)
from .language.deepseek_v3 import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    DeepseekV3ForSequenceClassification,
    DeepseekV3ForTokenClassification,
    DeepseekV3Model,
)
from .diffusion_models.dit import DiTConfig, DiTForImageGeneration, DiTModel
from .video_generation.wan import WanConfig, WanModel, WanForVideoGeneration, WanTransformerConfig, WanVAEConfig
from .jepa.ijepa import IJepaConfig, IJepaForPreTraining, IJepaModel
from .jepa.dreamer import DreamerConfig, DreamerModel
from .sequence_modeling.encoder import Encoder, EncoderBlock, EncoderConfig, Seq2SeqTransformer
from .language.gpt2 import (
    GPT2Config,
    GPT2DoubleHeadsModel,
    GPT2ForCausalLM,
    GPT2ForQuestionAnswering,
    GPT2ForSequenceClassification,
    GPT2ForTokenClassification,
    GPT2LMHeadModel,
    GPT2Model,
)
from .sequence_modeling.jamba import JambaConfig, JambaForCausalLM, JambaModel
from .diffusion_models.llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from .language.gemma import (
    GemmaConfig,
    GemmaModel,
    GemmaForCausalLM,
    GemmaForSequenceClassification,
    GemmaForTokenClassification,
)
from .language.gemma2 import (
    Gemma2Config,
    Gemma2Model,
    Gemma2ForCausalLM,
    Gemma2ForSequenceClassification,
    Gemma2ForTokenClassification,
)
from .language.llama import (
    LlamaConfig,
    LlamaForCausalLM,
    LlamaForSequenceClassification,
    LlamaForTokenClassification,
    LlamaModel,
)
from .sequence_modeling.mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from .language.mistral import (
    MistralConfig,
    MistralForCausalLM,
    MistralForSequenceClassification,
    MistralForTokenClassification,
    MistralModel,
)
from .language.mixtral import (
    MixtralConfig,
    MixtralForCausalLM,
    MixtralForSequenceClassification,
    MixtralForTokenClassification,
    MixtralModel,
)
from .computer_vision.moonvit import MoonViTBatch, MoonViTConfig, MoonViTModel
from .language.qwen2 import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2ForSequenceClassification,
    Qwen2ForTokenClassification,
    Qwen2Model,
)
from .language.qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel, Qwen3_5ForCausalLM
from .language.qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel, Qwen3_5MoeForCausalLM
from .language.qwen3_moe import Qwen3MoeConfig, Qwen3MoeModel, Qwen3MoeForCausalLM
from .language.llama4 import Llama4TextConfig, Llama4TextModel, Llama4ForCausalLM
from .vision_language.llama4_vl import (
    Llama4Config, Llama4Model, Llama4ForConditionalGeneration, Llama4Processor,
    Llama4VisionConfig, Llama4VisionModel,
)
from .language.qwen3 import (
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3ForSequenceClassification,
    Qwen3ForTokenClassification,
    Qwen3Model,
)
from .computer_vision.resnet import ResNetConfig, ResNetForImageClassification, ResNetModel
from .language.t5 import T5Config, T5ForConditionalGeneration, T5Model
from .computer_vision.vit import ViTConfig, ViTForImageClassification, ViTModel
from .jepa.vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from .language.gpt1 import GPT1Config, GPT1Model, GPT1ForCausalLM, GPT1DoubleHeadsModel
from .diffusion_models.bd3lm import BD3LMConfig, BD3LMModel, BD3LMForMaskedLM
from .language.modernbert import ModernBertConfig, ModernBertModel, ModernBertForMaskedLM
from .jepa.mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from .jepa.music_jepa import MusicJEPAConfig, MusicJEPAModel, MusicJEPAForPreTraining
from .language.gemma3 import Gemma3TextConfig, Gemma3TextModel, Gemma3ForCausalLM
from .vision_language.gemma3_vl import (
    Gemma3Config, Gemma3VisionConfig, Gemma3Model, Gemma3ForConditionalGeneration,
    Gemma3Processor, Gemma3ImageFeatures, PanAndScan,
)
from .language.hrm_text import HrmTextConfig, HrmTextModel, HrmTextForCausalLM
from .language.ouro import OuroConfig, OuroModel, OuroForCausalLM
from .language.glm_loop import GlmLoopConfig, GlmLoopModel, GlmLoopForCausalLM
from .language.minimax_m2 import MiniMaxM2Config, MiniMaxM2Model, MiniMaxM2ForCausalLM
from .audio_language.moshi import MoshiConfig, MoshiModel, MoshiForConditionalGeneration
from .language.huginn import HuginnConfig, HuginnModel, HuginnForCausalLM
from .vision_language.smolvlm import SmolVLMConfig, SmolVLMModel, SmolVLMForConditionalGeneration, SmolVLMProcessor
from .vision_language.smolvlm import SmolVLMVideoClip, SmolVLMVideoProcessor, smolvlm2_config
from .vision_language.internvl import InternVLConfig, InternVLModel, InternVLForConditionalGeneration, InternVLProcessor
from .vision_language.mistral3 import Mistral3Config, Mistral3Model, Mistral3ForImageTextToText, Mistral3Processor
from .vision_language.ministral3 import Ministral3Config, Ministral3Model, Ministral3ForImageTextToText, Ministral3Processor
from .vision_language.llava import LlavaConfig, LlavaModel, LlavaForConditionalGeneration, LlavaProcessor
from .vision_language.llava_next import LlavaNextConfig, LlavaNextModel, LlavaNextForConditionalGeneration, LlavaNextProcessor
from .vision_language.llava_next_video import LlavaNextVideoConfig, LlavaNextVideoModel, LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor
from .vision_language.idefics3 import (
    Idefics3Processor,
    Idefics3Config, Idefics3TextConfig, Idefics3VisionConfig, Idefics3Model, Idefics3ForConditionalGeneration,
)
from .vision_language.loopvl import (
    LoopVLConfig, LoopVLVisionConfig, LoopVLProcessor, LoopVLImageFeatures, LoopVLModel,
    LoopVLForConditionalGeneration,
)
from .jepa.pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from .diffusion_models.jit import JiTConfig, JiTModel, JiTForImageGeneration
from .language.gpt3 import GPT3Config, GPT3Model, GPT3ForCausalLM
from .language.gpt_oss import GptOssConfig, GptOssModel, GptOssForCausalLM
from .jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from .jepa.hjepa import HJEPAConfig, HJEPAModel
from .jepa.lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from .jepa.vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from .jepa.vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining

# Keep flat family imports and historical component names available.
from ..compat import install_model_aliases as _install_model_aliases

_install_model_aliases()

__all__ = [
    "LeWMConfig",
    "LeWMModel",
    "LeWAMConfig",
    "LeWAMModel",
    "Glm4Config",
    "Glm4Model",
    "Glm4ForCausalLM",
    "Glm4ForSequenceClassification",
    "Glm4ForTokenClassification",
    "KimiK2Config",
    "KimiK2Model",
    "KimiK2ForCausalLM",
    "KimiK2ForSequenceClassification",
    "KimiK2ForTokenClassification",
    "BD3LMConfig",
    "BD3LMModel",
    "BD3LMForMaskedLM",
    "ModernBertConfig",
    "ModernBertModel",
    "ModernBertForMaskedLM",
    "MJEPAConfig",
    "Gemma3TextConfig",
    "Gemma3TextModel",
    "Gemma3ForCausalLM",
    "Gemma3Config",
    "Gemma3VisionConfig",
    "Gemma3Model",
    "Gemma3ForConditionalGeneration",
    "Gemma3Processor",
    "Gemma3ImageFeatures",
    "PanAndScan",
    "HrmTextConfig",
    "HrmTextModel",
    "HrmTextForCausalLM",
    "OuroConfig",
    "GlmLoopConfig", "GlmLoopModel", "GlmLoopForCausalLM",
    "MiniMaxM2Config", "MiniMaxM2Model", "MiniMaxM2ForCausalLM",
    "OuroModel",
    "OuroForCausalLM",
    "MoshiConfig",
    "MoshiModel",
    "MoshiForConditionalGeneration",
    "HuginnConfig",
    "HuginnModel",
    "HuginnForCausalLM",
    "Idefics3Processor",
    "SmolVLMConfig", "SmolVLMModel", "SmolVLMForConditionalGeneration", "SmolVLMProcessor",
    "SmolVLMVideoClip", "SmolVLMVideoProcessor", "smolvlm2_config",
    "InternVLConfig", "InternVLModel", "InternVLForConditionalGeneration", "InternVLProcessor",
    "Mistral3Config", "Mistral3Model", "Mistral3ForImageTextToText", "Mistral3Processor",
    "Ministral3Config", "Ministral3Model", "Ministral3ForImageTextToText", "Ministral3Processor",
    "LlavaConfig", "LlavaModel", "LlavaForConditionalGeneration", "LlavaProcessor",
    "LlavaNextConfig", "LlavaNextModel", "LlavaNextForConditionalGeneration", "LlavaNextProcessor",
    "LlavaNextVideoConfig", "LlavaNextVideoModel", "LlavaNextVideoForConditionalGeneration", "LlavaNextVideoProcessor",
    "Idefics3Config",
    "Idefics3TextConfig",
    "Idefics3VisionConfig",
    "Idefics3Model",
    "Idefics3ForConditionalGeneration",
    "LoopVLConfig",
    "LoopVLVisionConfig",
    "LoopVLProcessor",
    "LoopVLImageFeatures",
    "LoopVLModel",
    "LoopVLForConditionalGeneration",
    "MusicJEPAConfig",
    "MusicJEPAModel",
    "MusicJEPAForPreTraining",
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
    "AutoModelForVideoGeneration", "WanConfig", "WanModel", "WanForVideoGeneration",
    "WanTransformerConfig", "WanVAEConfig",
    "AutoModelForImageTextToText",
    "AutoModelForAudioTextToAudio",
    "MllamaConfig",
    "MllamaTextConfig",
    "MllamaVisionConfig",
    "MllamaModel",
    "MllamaForConditionalGeneration",
    "MllamaProcessor",
    "MllamaVisionMemory",
    "PaliGemmaConfig",
    "PaliGemmaTextConfig",
    "PaliGemmaVisionConfig",
    "PaliGemmaProcessor",
    "PaliGemmaModel",
    "PaliGemmaForConditionalGeneration",
    "Qwen2_5_VLConfig",
    "Qwen3VLConfig",
    "Qwen2_5_VLTextConfig",
    "Qwen3VLTextConfig",
    "Qwen2_5_VLVisionConfig",
    "Qwen3VLVisionConfig",
    "Qwen2_5_VLModel",
    "Qwen3VLModel",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen2_5_VLProcessor",
    "Qwen3VLProcessor",
    "Qwen3_5Config",
    "Qwen3_5VisionConfig",
    "Qwen3_5Model",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5Processor",
    "Qwen3_5MTP",
    "Qwen3_5MoeConfig",
    "Qwen3_5MoeVisionConfig",
    "Qwen3_5MoeModel",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoeProcessor",
    "Qwen3_5MoeMTP",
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
    "Qwen3MoeConfig",
    "Qwen3MoeModel",
    "Qwen3MoeForCausalLM",
    "Llama4TextConfig", "Llama4TextModel", "Llama4ForCausalLM",
    "Llama4Config", "Llama4Model", "Llama4ForConditionalGeneration", "Llama4Processor",
    "Llama4VisionConfig", "Llama4VisionModel",
    "Qwen3_5TextConfig",
    "Qwen3_5TextModel",
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeTextConfig",
    "Qwen3_5MoeTextModel",
    "Qwen3_5MoeForCausalLM",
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
    "VJEPA2ACConfig",
    "VJEPA2ACModel",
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
    "list_domains",
    "sample_next",
    "update_teacher",
]
