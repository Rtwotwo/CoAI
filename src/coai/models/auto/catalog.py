"""Query installed model families without constructing a model or downloading weights."""

from dataclasses import dataclass, fields, MISSING

from ...native_modeling import NativeModel

from . import (
    AutoModelForQuestionAnswering,
    AutoModelForMultipleChoice,
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageGeneration,
    AutoModelForImageClassification,
    AutoModelForMaskedLM,
    AutoModelForPreTraining,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelForWorldModeling,
)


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
    "image_classification": AutoModelForImageClassification,
    "pretraining": AutoModelForPreTraining,
    "world_modeling": AutoModelForWorldModeling,
}

# Mechanisms describe supported configurations, including optional layers.
# Actual task availability is always taken from the live factory mappings.
_TAGS = {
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
    "coai_vjepa21": ("image video", "jepa ema tubelets deep_supervision dense_prediction"),
    "coai_vljepa": ("image video text", "jepa contrastive retrieval"),
    "deepseek_v3": ("text", "attention mla moe rotary yarn"),
    "gemma": ("text", "attention gqa rotary geglu"),
    "gemma2": ("text", "attention gqa rotary geglu softcap sliding_window"),
    "llama": ("text", "attention gqa rotary"),
    "mistral": ("text", "attention gqa rotary sliding_window"),
    "mixtral": ("text", "attention gqa rotary moe"),
    "qwen2": ("text", "attention gqa rotary sliding_window"),
    "qwen3": ("text", "attention gqa rotary qk_norm sliding_window"),
    "coai": ("text", "attention sparse mla moe ssd recurrence"),
    "coai_bert": ("text", "attention bidirectional encoder"),
    "coai_dit": ("image", "diffusion flow dit conditioning"),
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

    def build(self, task: str = "backbone", **options):
        """Resolve a fresh configuration and task class through the trusted registry."""
        if task not in self.tasks:
            raise ValueError(f"{self.model_type} does not support task {task}")
        config = AutoConfig.for_model(self.model_type, **options)
        return TASKS[task].from_config(config)


def list_architectures(
    *, task: str | None = None, modality: str | None = None, mechanism: str | None = None,
    checkpoint_format: str | None = None,
) -> tuple[Architecture, ...]:
    """Filter the current registry. Each supplied criterion must match.

    Custom registered families remain visible even without built-in tags.
    Required fields describe dataclass signatures, excluding optional settings.
    """
    if task is not None and task not in TASKS:
        raise ValueError(f"Unknown task {task}. Choose from {', '.join(TASKS)}")
    entries = []
    for name, config in sorted(AutoConfig._registry.items()):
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
            formats,
        ))
    return tuple(entries)
