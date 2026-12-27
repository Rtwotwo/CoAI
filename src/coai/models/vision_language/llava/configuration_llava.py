"""Native LLaVA 1.5 geometry with small, offline defaults.

https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json
https://huggingface.co/llava-hf/llava-1.5-13b-hf/blob/main/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/configuration_llava.py
"""

from dataclasses import dataclass, field, fields, replace
import math

from ....configuration_utils import PretrainedConfig
from ...language.llama import LlamaConfig


@dataclass(frozen=True)
class LlavaVisionConfig(PretrainedConfig):
    """Square CLIP vision encoder with learned absolute positions."""

    model_type = "clip_vision_model"
    image_size: int = 16
    patch_size: int = 4
    num_channels: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    projection_dim: int = 32
    hidden_act: str = "quick_gelu"
    layer_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    initializer_factor: float = 1.0

    def __post_init__(self):
        dims = (self.image_size, self.patch_size, self.num_channels, self.hidden_size, self.intermediate_size,
                self.num_hidden_layers, self.num_attention_heads, self.projection_dim)
        if any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError("Expected positive integer CLIP dimensions")
        if self.image_size % self.patch_size or self.hidden_size % self.num_attention_heads:
            raise ValueError("CLIP requires complete patches and attention heads")
        if self.hidden_act not in ("quick_gelu", "gelu") or not 0 <= self.attention_dropout < 1:
            raise ValueError("Unsupported CLIP activation or dropout")
        if not all(0 < v < math.inf for v in (self.layer_norm_eps, self.initializer_range, self.initializer_factor)):
            raise ValueError("Expected positive finite CLIP scales")

    @classmethod
    def from_dict(cls, values):
        if values.get("model_type", cls.model_type) != cls.model_type or values.get("auto_map") or values.get(
            "quantization_config"
        ):
            raise ValueError("Expected a native CLIP vision model")
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})


def _tiny_text():
    return LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-5,
    )


@dataclass(frozen=True)
class LlavaConfig(PretrainedConfig):
    """Llama text and CLIP features. Hidden state zero precedes CLIP block zero."""

    model_type = "llava"
    vision_config: LlavaVisionConfig | dict = field(default_factory=LlavaVisionConfig)
    text_config: LlamaConfig | dict = field(default_factory=_tiny_text)
    image_token_index: int = 127
    pad_token_id: int | None = 0
    vision_feature_layer: int | tuple[int, ...] = -2
    vision_feature_select_strategy: str = "default"
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = True
    tie_word_embeddings: bool = False
    attention_backend: str = "eager"
    gradient_checkpointing: bool = False
    # Query tiling controls the fused text stream after media placement.
    # Preserve positional construction of the image and video subclasses.
    text_query_chunk_size: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        vision, text = self.vision_config, self.text_config
        if isinstance(vision, dict):
            vision = LlavaVisionConfig.from_dict(vision)
        if isinstance(text, dict):
            text = LlamaConfig.from_dict(text)
        if not isinstance(vision, LlavaVisionConfig) or not isinstance(text, LlamaConfig):
            raise TypeError("LLaVA 1.5 requires CLIP vision and Llama text configs")
        if self.attention_backend not in ("eager", "sdpa", "cuda"):
            raise ValueError("Choose eager, sdpa or cuda decoder attention")
        if self.text_query_chunk_size is not None:
            if type(self.text_query_chunk_size) is not int or self.text_query_chunk_size <= 0:
                raise ValueError("text_query_chunk_size must be a positive integer or None")
            if self.attention_backend != "sdpa":
                raise ValueError("text_query_chunk_size requires attention_backend='sdpa'")
        if self.projector_hidden_act not in ("gelu", "silu", "relu"):
            raise ValueError("Unsupported projector activation")
        if self.vision_feature_select_strategy not in ("default", "full"):
            raise ValueError("Choose default or full CLIP features")
        if any(type(f) is not bool for f in (
            self.multimodal_projector_bias, self.tie_word_embeddings, self.gradient_checkpointing
        )):
            raise ValueError("Projector bias, tying and checkpointing must be boolean")
        selection = self.vision_feature_layer
        if isinstance(selection, (list, tuple)):
            selection = tuple(selection)
            object.__setattr__(self, "vision_feature_layer", selection)
        indices = selection if isinstance(selection, tuple) else (selection,)
        depth = vision.num_hidden_layers + 1
        if not indices or any(type(i) is not int or not -depth <= i < depth for i in indices):
            raise ValueError("Invalid CLIP hidden state selection")
        pad, marker = self.pad_token_id, self.image_token_index
        if pad is not None and (type(pad) is not int or not 0 <= pad < text.vocab_size):
            raise ValueError("Invalid padding ID")
        eos = text.eos_token_id if isinstance(text.eos_token_id, list) else [text.eos_token_id]
        if type(marker) is not int or not 0 <= marker < text.vocab_size or marker in (
            pad, text.pad_token_id, text.bos_token_id, *eos
        ):
            raise ValueError("Image markers require a distinct in-vocabulary ID")
        object.__setattr__(self, "vision_config", vision)
        object.__setattr__(self, "text_config", replace(
            text, tie_word_embeddings=self.tie_word_embeddings, attention_backend=self.attention_backend,
            gradient_checkpointing=self.gradient_checkpointing,
        ))

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_index,)

    @property
    def image_seq_length(self):
        v = self.vision_config
        return (v.image_size // v.patch_size) ** 2 + (self.vision_feature_select_strategy == "full")

    @property
    def feature_indices(self):
        layers = self.vision_feature_layer
        return (layers,) if isinstance(layers, int) else layers

    @classmethod
    def released(cls, size: str = "7b"):
        """Build the published 336-pixel configuration without allocating weights."""
        if size not in ("7b", "13b"):
            raise ValueError("Choose 7b or 13b")
        width, inner, depth = (4096, 11008, 32) if size == "7b" else (5120, 13824, 40)
        return cls(
            vision_config=LlavaVisionConfig(
                image_size=336, patch_size=14, hidden_size=1024, intermediate_size=4096,
                num_hidden_layers=24, num_attention_heads=16, projection_dim=768,
            ),
            text_config=LlamaConfig(
                vocab_size=32064, hidden_size=width, intermediate_size=inner, num_hidden_layers=depth,
                num_attention_heads=depth, num_key_value_heads=depth, max_position_embeddings=4096,
                rms_norm_eps=1e-5, rope_theta=10000.0, bos_token_id=1, eos_token_id=2,
            ),
            image_token_index=32000, pad_token_id=32001,
        )

    @classmethod
    def from_dict(cls, values):
        """Read both native metadata and sparse upstream Llama config dictionaries."""
        if values.get("model_type", "llava") != "llava" or values.get("auto_map") or values.get("quantization_config"):
            raise ValueError("Expected a dense LLaVA text and image checkpoint")
        data = {f.name: values[f.name] for f in fields(cls) if f.name in values}
        if "image_token_id" in values:
            if data.setdefault("image_token_index", values["image_token_id"]) != values["image_token_id"]:
                raise ValueError("Conflicting image token IDs")
        if "architectures" in values or "transformers_version" in values:
            if not all(isinstance(data.get(k), dict) for k in ("text_config", "vision_config")):
                raise ValueError("Expected both tower configurations")
            data.setdefault("image_token_index", 32000)
            data.setdefault("pad_token_id", None)
            # Transformers 4.57.3 decides LM tying from get_text_config(decoder=True).
            # The generic outer PretrainedConfig can default to True for untied Llama.
            data["tie_word_embeddings"] = data["text_config"].get("tie_word_embeddings", False)
        return cls(**data)

    def to_transformers_dict(self):
        """Serialize the upstream model types and original feature-selection layout."""
        text = self.text_config.to_dict()
        names = (
            "model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings",
            "rope_theta", "rope_scaling", "rms_norm_eps", "attention_dropout", "attention_bias",
            "mlp_bias", "hidden_act", "initializer_range", "pad_token_id", "bos_token_id",
            "eos_token_id", "tie_word_embeddings",
        )
        return {
            **self.to_dict(), "architectures": ["LlavaForConditionalGeneration"],
            "image_seq_length": self.image_seq_length, "vision_config": self.vision_config.to_dict(),
            "text_config": {key: text[key] for key in names},
        }
