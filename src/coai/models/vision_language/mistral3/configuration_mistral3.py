"""Mistral Small 3.1 geometry and the Transformers 4.57.3 composition schema.

https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/config.json
https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/params.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/configuration_mistral3.py
"""

from dataclasses import dataclass, field, fields, replace
import math

from ....configuration_utils import PretrainedConfig
from ...language.mistral import MistralConfig


@dataclass(frozen=True)
class PixtralVisionConfig(PretrainedConfig):
    """Maximum image side and parameters of the packed, bidirectional tower."""

    model_type = "pixtral"
    image_size: int = 32
    patch_size: int = 4
    num_channels: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    head_dim: int | None = None
    hidden_act: str = "silu"
    rope_theta: float = 10000.
    attention_dropout: float = 0.
    initializer_range: float = 0.02

    def __post_init__(self):
        sizes = (self.image_size, self.patch_size, self.num_channels, self.hidden_size,
                 self.intermediate_size, self.num_hidden_layers, self.num_attention_heads)
        if any(type(n) is not int or n < 1 for n in sizes) or self.image_size < self.patch_size:
            raise ValueError("Expected positive Pixtral dimensions with at least one patch")
        if self.head_dim is None:
            object.__setattr__(self, "head_dim", self.hidden_size // self.num_attention_heads)
        if (type(self.head_dim) is not int or self.head_dim * self.num_attention_heads != self.hidden_size
                or self.head_dim % 2):
            raise ValueError("Pixtral heads must partition the width into complete rotary pairs")
        if self.hidden_act not in ("silu", "gelu"):
            raise ValueError("Expected a SiLU or GELU vision gate")
        if not 0 <= self.attention_dropout < 1 or not all(
            0 < n < math.inf for n in (self.initializer_range, self.rope_theta)
        ):
            raise ValueError("Invalid Pixtral dropout, initializer or rotary base")

    @classmethod
    def from_dict(cls, values):
        if values.get("auto_map") or values.get("quantization_config") or values.get("rope_parameters"):
            raise ValueError("Expected the dense Transformers 4.57.3 Pixtral tower")
        names = {f.name for f in fields(cls)} | {"model_type"}
        return super().from_dict({k: v for k, v in values.items() if k in names})


Mistral3VisionConfig = PixtralVisionConfig


@dataclass(frozen=True)
class Mistral3TextConfig(MistralConfig):
    """Small CPU defaults with full causal GQA and the released rotary base."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    sliding_window: int | None = None
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1e9


@dataclass(frozen=True)
class Mistral3Config(PretrainedConfig):
    """A single Pixtral feature layer, learned spatial merger and dense Mistral."""

    model_type: str = "mistral3"
    vision_config: PixtralVisionConfig = field(default_factory=PixtralVisionConfig)
    text_config: Mistral3TextConfig = field(default_factory=Mistral3TextConfig)
    image_token_index: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    spatial_merge_size: int = 2
    vision_feature_layer: int = -1
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = False
    pad_token_id: int | None = 0
    tie_word_embeddings: bool | None = None
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.model_type != "mistral3" or self.attention_backend not in ("sdpa", "eager"):
            raise ValueError("Expected mistral3 with sdpa or eager attention")
        vision, text = self.vision_config, self.text_config
        if isinstance(vision, dict):
            vision = PixtralVisionConfig.from_dict(vision)
        if isinstance(text, MistralConfig) and not isinstance(text, Mistral3TextConfig):
            text = text.to_dict()
        if isinstance(text, dict):
            text = Mistral3TextConfig.from_dict(text)
        if not isinstance(vision, PixtralVisionConfig) or not isinstance(text, Mistral3TextConfig):
            raise TypeError("Expected Pixtral and Mistral configurations")
        if text.sliding_window is not None or text.rope_scaling is not None:
            raise ValueError("Mistral Small 3.1 requires full causal attention and unscaled RoPE")
        if type(self.spatial_merge_size) is not int or not 1 <= self.spatial_merge_size <= (
            vision.image_size // vision.patch_size
        ):
            raise ValueError("Invalid spatial_merge_size for the vision patch grid")
        depth = vision.num_hidden_layers + 1
        if type(self.vision_feature_layer) is not int or not -depth <= self.vision_feature_layer < depth:
            raise ValueError("Select one Pixtral hidden state including the normalized patch input")
        if self.projector_hidden_act not in ("gelu", "silu"):
            raise ValueError("Unsupported projector activation")
        eos = text.eos_token_id if isinstance(text.eos_token_id, list) else [text.eos_token_id]
        reserved = (self.pad_token_id, text.pad_token_id, text.bos_token_id, *eos)
        if any(t is not None and (type(t) is not int or not 0 <= t < text.vocab_size)
               for t in (*self.media_ids, *reserved)):
            raise ValueError("Special tokens must be in the vocabulary")
        if len(set(self.media_ids)) != 3 or set(self.media_ids).intersection(reserved):
            raise ValueError("Image, break and end tokens must be distinct from each other and text controls")
        tied = text.tie_word_embeddings if self.tie_word_embeddings is None else self.tie_word_embeddings
        if not all(type(flag) is bool for flag in (tied, self.multimodal_projector_bias, self.gradient_checkpointing)):
            raise ValueError("Expected boolean embedding, projector bias and checkpoint settings")
        object.__setattr__(self, "vision_config", vision)
        object.__setattr__(self, "tie_word_embeddings", tied)
        object.__setattr__(self, "text_config", replace(
            text, attention_backend=self.attention_backend, gradient_checkpointing=self.gradient_checkpointing,
            tie_word_embeddings=tied,
        ))

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_index, self.image_break_token_id, self.image_end_token_id)

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_stride(self):
        return self.vision_config.patch_size * self.spatial_merge_size

    @classmethod
    def released(cls):
        """Published Mistral-Small-3.1-24B-Instruct-2503 sizes. Inspect on meta."""
        return cls(
            vision_config=PixtralVisionConfig(
                image_size=1540, patch_size=14, hidden_size=1024, intermediate_size=4096,
                num_hidden_layers=24, num_attention_heads=16,
            ),
            text_config=Mistral3TextConfig(
                vocab_size=131072, hidden_size=5120, intermediate_size=32768, num_hidden_layers=40,
                num_attention_heads=32, num_key_value_heads=8, head_dim=128,
            ),
        )

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if options.get("auto_map") or options.get("quantization_config"):
            raise ValueError("Expected dense Mistral3 weights without custom code")
        if "image_token_id" in options:
            marker = options.pop("image_token_id")
            if options.setdefault("image_token_index", marker) != marker:
                raise ValueError("Conflicting image token IDs")
        if "transformers_version" in options or "architectures" in options:
            if not all(isinstance(options.get(k), dict) for k in ("vision_config", "text_config")):
                raise ValueError("External Mistral3 checkpoints require both tower configurations")
            # The composite HF default is True even for a separate output matrix.
            # The nested Mistral setting determines the actual parameter sharing.
            options["tie_word_embeddings"] = options["text_config"].get("tie_word_embeddings", False)
            # A full HF to_dict includes null tokenizer metadata that its saved
            # config.json omits. Keep the processor fallback independent of padding_idx.
            if options.get("pad_token_id") is None:
                pad = options["text_config"].get("pad_token_id")
                options["pad_token_id"] = cls.pad_token_id if pad is None else pad
            options = {f.name: options[f.name] for f in fields(cls) if f.name in options}
        return cls(**options)

    def to_transformers_dict(self):
        """Include explicit tower types and omit unrelated decoder family options."""
        data = self.to_dict()
        text = self.text_config.to_dict()
        keys = (
            "model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act", "rms_norm_eps",
            "max_position_embeddings", "initializer_range", "rope_theta", "sliding_window",
            "attention_dropout", "tie_word_embeddings", "pad_token_id", "bos_token_id", "eos_token_id",
        )
        data.update(architectures=["Mistral3ForImageTextToText"], vision_config=self.vision_config.to_dict(),
                    text_config={k: text[k] for k in keys})
        data.pop("gradient_checkpointing")
        data.pop("attention_backend")
        return data
