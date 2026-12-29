"""Query installed model families without constructing a model or downloading weights."""

from dataclasses import dataclass, fields, MISSING

from ...compat import LEGACY_DOMAINS
from ...native_modeling import NativeModel

from .configuration_auto import BUILTIN_PACKAGES
from . import (
    AutoModelForQuestionAnswering,
    AutoModelForMultipleChoice,
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageGeneration,
    AutoModelForVideoGeneration,
    AutoModelForImageTextToText,
    AutoModelForAudioTextToAudio,
    AutoModelForImageClassification,
    AutoModelForMaskedLM,
    AutoModelForPreTraining,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelForWorldModeling,
)


# One physical package per family. Modalities and mechanisms remain
# independent filters, so related work can span multiple directories.
_DOMAINS = {name: package.split(".")[-2] for name, package in BUILTIN_PACKAGES.items()}


TASKS = {
    "question_answering": AutoModelForQuestionAnswering,
    "multiple_choice": AutoModelForMultipleChoice,
    "backbone": AutoModel,
    "causal_lm": AutoModelForCausalLM,
    "masked_lm": AutoModelForMaskedLM,
    "seq2seq_lm": AutoModelForSeq2SeqLM,
    "sequence_classification": AutoModelForSequenceClassification,
    "token_classification": AutoModelForTokenClassification,
    "image_generation": AutoModelForImageGeneration,
    "video_generation": AutoModelForVideoGeneration,
    "image_text_to_text": AutoModelForImageTextToText,
    "audio_text_to_audio": AutoModelForAudioTextToAudio,
    "image_classification": AutoModelForImageClassification,
    "pretraining": AutoModelForPreTraining,
    "world_modeling": AutoModelForWorldModeling,
}

# Mechanisms describe supported configurations, including optional layers.
# Actual task availability is always taken from the live factory mappings.
_TAGS = {
    "mllama": ("image text", "attention gqa rotary cross_attention tiled_vision vision_language"),
    "gemma3": ("image text", "attention gqa rotary siglip sliding_window bidirectional vision_language pan_and_scan"),
    "gemma3_text": ("text", "attention gqa qk_norm sliding_window rotary"),
    "idefics3": ("image text", "attention rotary pixel_shuffle siglip vision_language"),
    "smolvlm": ("image video text", "attention gqa rotary pixel_shuffle siglip vision_language"),
    "internvl": ("image text", "attention rotary pixel_shuffle dynamic_tiling internvision vision_language"),
    "mistral3": ("image text", "attention rotary pixtral patch_merger variable_resolution vision_language"),
    "ministral3_vl": ("image text", "attention rotary yarn pixtral patch_merger variable_resolution vision_language"),
    "llava": ("image text", "attention rotary clip mlp_projector vision_language"),
    "llava_next": ("image text", "attention rotary clip anyres mlp_projector vision_language"),
    "llava_next_video": ("image video text", "attention rotary clip anyres spatial_pooling mlp_projector vision_language"),
    "loopvl": ("image text", "attention loop recurrent_depth rotary prefix_lm penguin vision_language"),
    "hrm_text": ("text", "attention loop recurrent_depth rotary gated_attention prefix_lm"),
    "ouro": ("text", "attention loop recurrent_depth rotary early_exit"),
    "moshi": ("audio text", "attention rotary full_duplex temporal_transformer depth_decoder"),
    "huginn_raven": ("text", "attention loop recurrent_depth rotary input_injection sandwich_norm"),
    "coai_music_jepa": ("audio action", "jepa encoder ema action_prediction cross_attention"),
    "cohere": ("text", "attention gqa rotary qk_norm parallel_residual"),
    "cohere2": ("text", "attention gqa rotary nope sliding_window parallel_residual"),
    "aya_vision": ("image text", "attention gqa rotary sliding_window siglip pixel_shuffle vision_language"),
    "paligemma": ("image text", "attention gqa rotary siglip prefix_lm bidirectional vision_language"),
    "qwen2_5_vl": ("image video text", "attention gqa mrope window_attention vision_language"),
    "qwen3_vl": ("image video text", "attention gqa qk_norm mrope deepstack vision_language"),
    "qwen3_5": ("image video text", "attention gqa qk_norm mrope gated_deltanet hybrid recurrent mtp vision_language"),
    "qwen3_5_moe": ("image video text", "attention gqa qk_norm mrope gated_deltanet hybrid recurrent moe mtp vision_language"),
    "coai_lewm": ("image video action", "jepa sigreg causal adaln world_model"),
    "coai_lewam": ("image video action", "jepa sigreg flow planning world_model mixture_of_transformers"),
    "glm4": ("text", "attention gqa partial_rotary interleaved_rope swiglu"),
    "coai_glm_loop": ("text", "attention mla sparse moe loop recurrent_depth sliding_window rotary"),
    "minimax_m2": ("text", "attention rotary partial_rotary gqa qk_norm moe"),
    "kimi_k2": ("text", "attention mla moe rotary yarn sigmoid_routing"),
    "coai_bd3lm": ("text", "attention bidirectional block_diffusion diffusion"),
    "coai_modernbert": ("text", "attention bidirectional rotary sliding_window geglu encoder"),
    "coai_mjepa": ("audio video", "attention encoder jepa ema multimodal"),
    "coai_pjepa": ("video", "attention encoder jepa ema procedural clip_causal"),
    "coai_jit": ("image", "attention diffusion flow meanflow jit"),
    "coai_gpt1": ("text", "attention absolute_position post_norm gpt"),
    "coai_gpt3": ("text", "attention absolute_position sparse sliding_window gpt"),
    "coai_gpt_oss": ("text", "attention moe sink gqa yarn gpt"),
    "coai_hjepa": ("image video vector action", "jepa hierarchical planning sigreg inverse_dynamics"),
    "coai_lejepa": ("image", "jepa sigreg multiview"),
    "coai_vjepa2_ac": ("latent action state", "jepa attention block_causal rotary world_model rollout"),
    "coai_vjepa21": ("image video", "jepa ema tubelets deep_supervision dense_prediction"),
    "coai_vljepa": ("image video text", "jepa contrastive retrieval"),
    "deepseek_v3": ("text", "attention mla moe rotary yarn"),
    "gemma": ("text", "attention gqa rotary geglu"),
    "gemma2": ("text", "attention gqa rotary geglu softcap sliding_window"),
    "llama": ("text", "attention gqa rotary"),
    "llama4_text": ("text", "attention gqa rotary nope chunked_attention moe shared_expert"),
    "llama4": ("image text", "attention gqa rotary nope chunked_attention moe tiled_vision vision_language"),
    "mistral": ("text", "attention gqa rotary sliding_window"),
    "mixtral": ("text", "attention gqa rotary moe"),
    "qwen2": ("text", "attention gqa rotary sliding_window"),
    "qwen3_5_text": ("text", "attention gqa rotary qk_norm gated_deltanet hybrid recurrent"),
    "qwen3_5_moe_text": ("text", "attention gqa rotary qk_norm gated_deltanet hybrid recurrent moe"),
    "qwen3": ("text", "attention gqa rotary qk_norm sliding_window"),
    "qwen3_moe": ("text", "attention gqa rotary qk_norm sliding_window moe"),
    "coai": ("text", "attention sparse mla moe ssd recurrence"),
    "coai_bert": ("text", "attention bidirectional encoder"),
    "coai_dit": ("image", "diffusion flow dit conditioning"),
    "wan": ("video text latent", "attention rotary diffusion flow dit conditioning causal_vae video_generation"),
    "coai_ijepa": ("image", "encoder patches ema masked_prediction jepa"),
    "coai_dreamer": ("image vector action", "rssm latent imagination recurrence"),
    "coai_encoder": ("features", "attention encoder soft_moe"),
    "coai_gpt2": ("text", "attention absolute_position cross_attention sdpa gpt"),
    "coai_jamba": ("text", "attention gqa ssd moe recurrence"),
    "coai_llada": ("text", "diffusion bidirectional gqa infilling"),
    "coai_mamba2": ("text", "ssd recurrence convolution"),
    "coai_moonvit": ("image video", "attention encoder rotary pooling"),
    "coai_resnet": ("image", "convolution residual"),
    "coai_t5": ("text", "attention encoder cross_attention relative_position"),
    "coai_vit": ("image", "attention encoder patches"),
    "coai_vjepa": ("image video", "attention encoder tubelets ema masked_prediction jepa"),
}


# Families are independent of the source domain. The JEPA reading group
# includes Dreamer for comparison. Only predictive encoders carry the jepa
# mechanism tag. This prevents a family filter from relabeling RSSM as JEPA.
FAMILIES = {
    "loop": frozenset(key for key, (_, tags) in _TAGS.items() if "recurrent_depth" in tags.split()),
    "jepa": frozenset(key for key, (_, tags) in _TAGS.items() if "jepa" in tags.split())
            | {"coai_dreamer"},
    "gpt": frozenset(key for key, (_, tags) in _TAGS.items() if "gpt" in tags.split()),
    "chinese_llm": frozenset({"deepseek_v3", "qwen2", "qwen3", "qwen3_moe", "glm4", "kimi_k2", "internvl",
                              "coai_glm_loop", "minimax_m2",
                              "qwen3_5_text", "qwen3_5_moe_text", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe"}),
}


@dataclass(frozen=True)
class Architecture:
    """A discoverable family with native implementations and required arguments."""

    model_type: str
    config: str
    required: tuple[str, ...]
    modalities: tuple[str, ...]
    mechanisms: tuple[str, ...]
    tasks: tuple[str, ...]
    implementations: tuple[str, ...]
    checkpoint_formats: tuple[str, ...]
    domain: str = "custom"
    package: str | None = None
    families: tuple[str, ...] = ()

    def build(self, task: str = "backbone", **options):
        """Resolve a fresh configuration and task class through the trusted registry."""
        if task not in self.tasks:
            raise ValueError(f"{self.model_type} does not support task {task}")
        config = AutoConfig.for_model(self.model_type, **options)
        return TASKS[task].from_config(config)


def list_architectures(
    *, task: str | None = None, modality: str | None = None, mechanism: str | None = None,
    checkpoint_format: str | None = None, domain: str | None = None,
    family: str | None = None,
) -> tuple[Architecture, ...]:
    """Filter the current registry. Each supplied criterion must match.

    Family selects a cross-domain reading group such as jepa, gpt or chinese_llm.
    The jepa group includes Dreamer for comparison. Pass mechanism='jepa'
    to limit the result to actual joint-embedding predictors.
    Domain selects the primary source directory. Use modality to find,
    for example, image inputs across VLM and JEPA. Legacy domain filters retain their original scope.
    External registrations are grouped under "custom" without a bundled
    source package. Existing task and model_type identifiers stay stable.
    Required fields describe dataclass signatures, excluding optional settings.
    """
    if family is not None and family not in FAMILIES:
        raise ValueError(f"Unknown family {family}. Choose from {', '.join(FAMILIES)}")
    if domain is not None and domain not in {*_DOMAINS.values(), *LEGACY_DOMAINS, "custom"}:
        raise ValueError(f"Unknown model domain {domain}. See list_domains()")
    if task is not None and task not in TASKS:
        raise ValueError(f"Unknown task {task}. Choose from {', '.join(TASKS)}")
    entries = []
    for name, config in sorted(AutoConfig._registry.items()):
        groups = tuple(label for label, members in FAMILIES.items() if name in members)
        if family is not None and family not in groups:
            continue
        primary = _DOMAINS.get(name, "custom")
        if domain in LEGACY_DOMAINS:
            if name not in BUILTIN_PACKAGES or BUILTIN_PACKAGES[name].split(".")[-1] not in LEGACY_DOMAINS[domain]:
                continue
        elif domain is not None and primary != domain:
            continue
        modalities, mechanisms = _TAGS.get(name, ("", ""))
        modalities, mechanisms = tuple(modalities.split()), tuple(mechanisms.split())
        if modality is not None and modality not in modalities:
            continue
        if mechanism is not None and mechanism not in mechanisms:
            continue
        supported = {
            label: factory._registry[config]
            for label, factory in TASKS.items() if config in factory._registry
        }
        if not supported or (task is not None and task not in supported):
            continue
        selected = [supported[task]] if task else list(supported.values())
        formats = ("model.pt",)
        if all(hasattr(cls, "save_safetensors") for cls in selected):
            formats += ("safetensors",)
        elif all(issubclass(cls, NativeModel) for cls in selected):
            formats += ("native_safetensors",)
        if checkpoint_format is not None and checkpoint_format not in formats:
            continue
        required = tuple(
            field.name for field in fields(config)
            if field.init and field.default is MISSING and field.default_factory is MISSING
        ) if hasattr(config, "__dataclass_fields__") else ()
        entries.append(Architecture(
            name, config.__name__, required, modalities, mechanisms, tuple(supported),
            tuple(f"{cls.__module__}.{cls.__name__}" for cls in supported.values()),
            formats, domain=primary, package=BUILTIN_PACKAGES.get(name), families=groups,
        ))
    return tuple(entries)


def list_domains() -> tuple[str, ...]:
    """Return the sorted domains of currently discoverable model families."""
    return tuple(sorted({entry.domain for entry in list_architectures()}))
