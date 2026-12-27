"""Task-specific local model factories."""

from pathlib import Path

from ...configuration_utils import PretrainedConfig
from ...modeling_utils import PreTrainedModel
from ..vision_language.mllama import MllamaConfig, MllamaModel, MllamaForConditionalGeneration
from ..language.gemma3 import Gemma3TextConfig, Gemma3TextModel, Gemma3ForCausalLM
from ..vision_language.gemma3_vl import Gemma3Config, Gemma3Model, Gemma3ForConditionalGeneration
from ..vision_language.idefics3 import Idefics3Config, Idefics3Model, Idefics3ForConditionalGeneration
from ..vision_language.smolvlm import SmolVLMConfig, SmolVLMModel, SmolVLMForConditionalGeneration
from ..vision_language.internvl import InternVLConfig, InternVLModel, InternVLForConditionalGeneration
from ..vision_language.mistral3 import Mistral3Config, Mistral3Model, Mistral3ForImageTextToText
from ..vision_language.ministral3 import Ministral3Config, Ministral3Model, Ministral3ForImageTextToText
from ..vision_language.llava import LlavaConfig, LlavaModel, LlavaForConditionalGeneration
from ..vision_language.llava_next import LlavaNextConfig, LlavaNextModel, LlavaNextForConditionalGeneration
from ..vision_language.llava_next_video import LlavaNextVideoConfig, LlavaNextVideoModel, LlavaNextVideoForConditionalGeneration
from ..language.llama4 import Llama4TextConfig, Llama4TextModel, Llama4ForCausalLM
from ..vision_language.llama4_vl import Llama4Config, Llama4Model, Llama4ForConditionalGeneration
from ..vision_language.loopvl import LoopVLConfig, LoopVLModel, LoopVLForConditionalGeneration
from ..language.hrm_text import HrmTextConfig, HrmTextModel, HrmTextForCausalLM
from ..language.ouro import OuroConfig, OuroModel, OuroForCausalLM
from ..language.glm_loop import GlmLoopConfig, GlmLoopModel, GlmLoopForCausalLM
from ..language.minimax_m2 import MiniMaxM2Config, MiniMaxM2Model, MiniMaxM2ForCausalLM
from ..audio_language.moshi import MoshiConfig, MoshiModel, MoshiForConditionalGeneration
from ..language.huginn import HuginnConfig, HuginnModel, HuginnForCausalLM
from ..jepa.music_jepa import MusicJEPAConfig, MusicJEPAModel, MusicJEPAForPreTraining
from ..vision_language.paligemma import PaliGemmaConfig, PaliGemmaModel, PaliGemmaForConditionalGeneration
from ..vision_language.qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLModel, Qwen2_5_VLForConditionalGeneration
from ..vision_language.qwen3_vl import Qwen3VLConfig, Qwen3VLModel, Qwen3VLForConditionalGeneration
from ..vision_language.qwen3_5_vl import Qwen3_5Config, Qwen3_5Model, Qwen3_5ForConditionalGeneration
from ..vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig, Qwen3_5MoeModel, Qwen3_5MoeForConditionalGeneration
from ..language.qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel, Qwen3_5ForCausalLM
from ..language.qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel, Qwen3_5MoeForCausalLM
from ..language.qwen3_moe import Qwen3MoeConfig, Qwen3MoeModel, Qwen3MoeForCausalLM
from ..jepa.lewm import LeWMConfig, LeWMModel
from ..jepa.lewam import LeWAMConfig, LeWAMModel
from ..language.glm4 import (
    Glm4Config,
    Glm4Model,
    Glm4ForCausalLM,
    Glm4ForSequenceClassification,
    Glm4ForTokenClassification,
)
from ..language.kimi_k2 import (
    KimiK2Config,
    KimiK2Model,
    KimiK2ForCausalLM,
    KimiK2ForSequenceClassification,
    KimiK2ForTokenClassification,
)
from ..language.deepseek_v3 import (
    DeepseekV3Config, DeepseekV3Model, DeepseekV3ForCausalLM,
    DeepseekV3ForSequenceClassification, DeepseekV3ForTokenClassification,
)
from ..language.gemma import (
    GemmaConfig,
    GemmaModel,
    GemmaForCausalLM,
    GemmaForSequenceClassification,
    GemmaForTokenClassification,
)
from ..language.gemma2 import (
    Gemma2Config,
    Gemma2Model,
    Gemma2ForCausalLM,
    Gemma2ForSequenceClassification,
    Gemma2ForTokenClassification,
)
from ..language.llama import (
    LlamaConfig, LlamaModel, LlamaForCausalLM,
    LlamaForSequenceClassification, LlamaForTokenClassification,
)
from ..language.mistral import (
    MistralConfig, MistralModel, MistralForCausalLM,
    MistralForSequenceClassification, MistralForTokenClassification,
)
from ..language.mixtral import (
    MixtralConfig, MixtralModel, MixtralForCausalLM,
    MixtralForSequenceClassification, MixtralForTokenClassification,
)
from ..language.qwen2 import (
    Qwen2Config, Qwen2Model, Qwen2ForCausalLM,
    Qwen2ForSequenceClassification, Qwen2ForTokenClassification,
)
from ..language.qwen3 import (
    Qwen3Config, Qwen3Model, Qwen3ForCausalLM,
    Qwen3ForSequenceClassification, Qwen3ForTokenClassification,
)
from ..jepa.dreamer import DreamerConfig, DreamerModel
from ..sequence_modeling.jamba import JambaConfig, JambaForCausalLM, JambaModel
from ..diffusion_models.llada import LLaDAConfig, LLaDAForMaskedLM, LLaDAModel
from ..sequence_modeling.mamba2 import Mamba2Config, Mamba2ForCausalLM, Mamba2Model
from ..jepa.vjepa import VJEPAConfig, VJEPAForPreTraining, VJEPAModel
from ..language.gpt1 import GPT1Config, GPT1Model, GPT1ForCausalLM, GPT1DoubleHeadsModel
from ..language.gpt3 import GPT3Config, GPT3Model, GPT3ForCausalLM
from ..language.gpt_oss import GptOssConfig, GptOssModel, GptOssForCausalLM
from ..jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from ..jepa.hjepa import HJEPAConfig, HJEPAModel
from ..jepa.lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from ..jepa.vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from ..jepa.vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining
from ..diffusion_models.dit import DiTConfig, DiTForImageGeneration, DiTModel
from ..video_generation.wan import WanConfig, WanModel, WanForVideoGeneration
from ..jepa.ijepa import IJepaConfig, IJepaForPreTraining, IJepaModel
from ..diffusion_models.bd3lm import BD3LMConfig, BD3LMModel, BD3LMForMaskedLM
from ..language.modernbert import ModernBertConfig, ModernBertModel, ModernBertForMaskedLM
from ..jepa.mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from ..jepa.pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from ..diffusion_models.jit import JiTConfig, JiTModel, JiTForImageGeneration
from ..language.bert import (
    BertForPreTraining, BertForQuestionAnswering, BertForMultipleChoice,
    BertConfig, BertForMaskedLM, BertForSequenceClassification, BertForTokenClassification, BertModel,
)
from ..language.gpt2 import GPT2Config, GPT2ForCausalLM, GPT2Model
from ..language.gpt2 import (
    GPT2DoubleHeadsModel, GPT2ForQuestionAnswering,
    GPT2ForSequenceClassification, GPT2ForTokenClassification,
)
from ..computer_vision.moonvit import MoonViTConfig, MoonViTModel
from ..language.t5 import T5Config, T5ForConditionalGeneration, T5Model
from ..language.coai import CoAIConfig, CoAIForCausalLM, CoAIModel
from ..sequence_modeling.encoder import Encoder, EncoderConfig
from ..computer_vision.resnet import ResNetConfig, ResNetForImageClassification, ResNetModel
from ..computer_vision.vit import ViTConfig, ViTForImageClassification, ViTModel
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
        Glm4Config: Glm4Model, KimiK2Config: KimiK2Model,
        MllamaConfig: MllamaModel,
        Gemma3Config: Gemma3Model, Gemma3TextConfig: Gemma3TextModel,
        Idefics3Config: Idefics3Model,
        SmolVLMConfig: SmolVLMModel,
        InternVLConfig: InternVLModel,
        Mistral3Config: Mistral3Model,
        Ministral3Config: Ministral3Model,
        LlavaConfig: LlavaModel,
        LlavaNextConfig: LlavaNextModel,
        LlavaNextVideoConfig: LlavaNextVideoModel,
        Llama4Config: Llama4Model,
        Llama4TextConfig: Llama4TextModel,
        LoopVLConfig: LoopVLModel, HrmTextConfig: HrmTextModel, MusicJEPAConfig: MusicJEPAModel,
        OuroConfig: OuroModel,
        GlmLoopConfig: GlmLoopModel, MiniMaxM2Config: MiniMaxM2Model,
        MoshiConfig: MoshiModel,
        HuginnConfig: HuginnModel,
        PaliGemmaConfig: PaliGemmaModel,
        Qwen2_5_VLConfig: Qwen2_5_VLModel,
        Qwen3VLConfig: Qwen3VLModel,
        Qwen3_5Config: Qwen3_5Model,
        Qwen3_5MoeConfig: Qwen3_5MoeModel,
        LeWMConfig: LeWMModel, LeWAMConfig: LeWAMModel,
        DiTConfig: DiTModel, IJepaConfig: IJepaModel,
        WanConfig: WanModel,
        BD3LMConfig: BD3LMModel, ModernBertConfig: ModernBertModel,
        MJEPAConfig: MJEPAModel, PJEPAConfig: PJEPAModel, JiTConfig: JiTModel,
        GPT1Config: GPT1Model,
        GPT3Config: GPT3Model,
        GptOssConfig: GptOssModel,
        HJEPAConfig: HJEPAModel, VJEPA2ACConfig: VJEPA2ACModel,
        LeJEPAConfig: LeJEPAModel,
        VJEPA21Config: VJEPA21Model,
        VLJEPAConfig: VLJEPAModel,
        DeepseekV3Config: DeepseekV3Model,
        GemmaConfig: GemmaModel, Gemma2Config: Gemma2Model,
        LlamaConfig: LlamaModel, MistralConfig: MistralModel, MixtralConfig: MixtralModel,
        Qwen3_5TextConfig: Qwen3_5TextModel, Qwen3_5MoeTextConfig: Qwen3_5MoeTextModel,
        Qwen2Config: Qwen2Model, Qwen3Config: Qwen3Model,
        Qwen3MoeConfig: Qwen3MoeModel,
        DreamerConfig: DreamerModel, JambaConfig: JambaModel, Mamba2Config: Mamba2Model,
        LLaDAConfig: LLaDAModel, VJEPAConfig: VJEPAModel,
        CoAIConfig: CoAIModel, EncoderConfig: Encoder, ViTConfig: ViTModel, ResNetConfig: ResNetModel,
        BertConfig: BertModel, GPT2Config: GPT2Model, T5Config: T5Model,
        MoonViTConfig: MoonViTModel,
    }


class AutoModelForAudioTextToAudio(_AutoFactory):
    """Select a streaming codec language model with simultaneous input and output."""

    _registry = {MoshiConfig: MoshiForConditionalGeneration}


class AutoModelForImageTextToText(_AutoFactory):
    """Generate text from interleaved media and language sequences."""

    _registry = {
        Qwen2_5_VLConfig: Qwen2_5_VLForConditionalGeneration,
        Qwen3VLConfig: Qwen3VLForConditionalGeneration,
        Qwen3_5Config: Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeConfig: Qwen3_5MoeForConditionalGeneration,
        MllamaConfig: MllamaForConditionalGeneration,
        Gemma3Config: Gemma3ForConditionalGeneration,
        Idefics3Config: Idefics3ForConditionalGeneration,
        SmolVLMConfig: SmolVLMForConditionalGeneration,
        InternVLConfig: InternVLForConditionalGeneration,
        Mistral3Config: Mistral3ForImageTextToText,
        Ministral3Config: Ministral3ForImageTextToText,
        LlavaConfig: LlavaForConditionalGeneration,
        LlavaNextConfig: LlavaNextForConditionalGeneration,
        LlavaNextVideoConfig: LlavaNextVideoForConditionalGeneration,
        Llama4Config: Llama4ForConditionalGeneration,
        LoopVLConfig: LoopVLForConditionalGeneration,
        PaliGemmaConfig: PaliGemmaForConditionalGeneration,
    }


class AutoModelForWorldModeling(_AutoFactory):
    """Select an action-conditioned latent world model."""

    _registry = {
        DreamerConfig: DreamerModel, HJEPAConfig: HJEPAModel, VJEPA2ACConfig: VJEPA2ACModel,
        LeWMConfig: LeWMModel, LeWAMConfig: LeWAMModel,
    }


class AutoModelForPreTraining(_AutoFactory):
    """Select a native self-supervised predictive model and its training head."""

    _registry = {
        IJepaConfig: IJepaForPreTraining, VJEPAConfig: VJEPAForPreTraining, BertConfig: BertForPreTraining,
        LeWMConfig: LeWMModel, LeWAMConfig: LeWAMModel,
        MJEPAConfig: MJEPAForPreTraining,
        MusicJEPAConfig: MusicJEPAForPreTraining,
        PJEPAConfig: PJEPAForPreTraining,
        LeJEPAConfig: LeJEPAForPreTraining, VJEPA21Config: VJEPA21ForPreTraining,
        VLJEPAConfig: VLJEPAForPreTraining,
    }


class AutoModelForCausalLM(_AutoFactory):
    """Autoregressive vocabulary models."""

    @classmethod
    def inspect_text_checkpoint(cls, directory: str | Path, *, index_only: bool = False):
        """Check a multimodal checkpoint against its local text decoder.

        With index_only=True, only config.json and model.safetensors.index.json
        are required. The default also checks shard membership, shapes and
        supported dtypes before reporting unique parameter storage.
        """
        from ..language.qwen3_5.checkpoint_qwen3_5 import inspect_text_checkpoint
        return inspect_text_checkpoint(cls, directory, index_only=index_only)

    @classmethod
    def from_multimodal_pretrained(
        cls, directory: str | Path, *, device="cpu", max_slice_bytes: int = 64 << 20,
        max_parameter_bytes: int | None = None,
    ):
        """Explicitly load a Qwen hybrid text decoder from local SafeTensors.

        Skip vision and multi-token prediction payloads. max_slice_bytes
        bounds each transfer. max_parameter_bytes optionally rejects an
        oversized model before any payload is read. The model retains the
        source precision and requires space for all its text parameters.
        """
        from ..language.qwen3_5.checkpoint_qwen3_5 import load_text_checkpoint
        return load_text_checkpoint(
            cls, directory, device=device, max_slice_bytes=max_slice_bytes,
            max_parameter_bytes=max_parameter_bytes,
        )

    _registry = {
        CoAIConfig: CoAIForCausalLM, GPT2Config: GPT2ForCausalLM,
        GPT1Config: GPT1ForCausalLM, GPT3Config: GPT3ForCausalLM, GptOssConfig: GptOssForCausalLM,
        DeepseekV3Config: DeepseekV3ForCausalLM,
        GemmaConfig: GemmaForCausalLM, Gemma2Config: Gemma2ForCausalLM,
        LlamaConfig: LlamaForCausalLM,
        Llama4TextConfig: Llama4ForCausalLM,
        MistralConfig: MistralForCausalLM,
        MixtralConfig: MixtralForCausalLM,
        Qwen2Config: Qwen2ForCausalLM,
        Glm4Config: Glm4ForCausalLM, KimiK2Config: KimiK2ForCausalLM,
        Qwen3Config: Qwen3ForCausalLM,
        Qwen3MoeConfig: Qwen3MoeForCausalLM,
        Gemma3TextConfig: Gemma3ForCausalLM,
        HrmTextConfig: HrmTextForCausalLM,
        OuroConfig: OuroForCausalLM,
        GlmLoopConfig: GlmLoopForCausalLM, MiniMaxM2Config: MiniMaxM2ForCausalLM,
        HuginnConfig: HuginnForCausalLM,
        Qwen3_5TextConfig: Qwen3_5ForCausalLM, Qwen3_5MoeTextConfig: Qwen3_5MoeForCausalLM,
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
        Glm4Config: Glm4ForSequenceClassification, KimiK2Config: KimiK2ForSequenceClassification,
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
        Glm4Config: Glm4ForTokenClassification, KimiK2Config: KimiK2ForTokenClassification,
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


class AutoModelForVideoGeneration(_AutoFactory):
    """Select a video denoiser with a causal codec, loss and RGB sampler."""

    _registry = {WanConfig: WanForVideoGeneration}


class AutoModelForImageClassification(_AutoFactory):
    """Vision backbones with a registered image classification head."""

    _registry = {ViTConfig: ViTForImageClassification, ResNetConfig: ResNetForImageClassification}
