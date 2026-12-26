"""InternVL image-text geometry and dense decoder selection.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/configuration_internvl.py
https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/config.json
https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/tokenizer_config.json
"""

from dataclasses import dataclass, field, fields, replace
import math

from ....configuration_utils import PretrainedConfig
from ...language.llama import LlamaConfig
from ...language.qwen2 import Qwen2Config


def _square(value, name):
    if isinstance(value, (list, tuple)) and len(value) == 2 and value[0] == value[1]:
        value = value[0]
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive square {name}")
    return (value, value)


def merge_stride(ratio):
    if (type(ratio) not in (float, int) or not 0 < ratio <= 1
            or not math.isfinite(1 / ratio) or not (1 / ratio).is_integer()):
        raise ValueError("downsample_ratio must be the reciprocal of a positive integer")
    return int(1 / ratio)


@dataclass(frozen=True)
class InternVLVisionConfig(PretrainedConfig):
    """InternVision parameters for one square tile."""

    model_type = "internvl_vision"
    image_size: int | tuple[int, int] = 16
    patch_size: int | tuple[int, int] = 4
    num_channels: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    attention_bias: bool = False
    use_qk_norm: bool = False
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.
    attention_dropout: float = 0.
    projection_dropout: float = 0.
    initializer_range: float = 0.02
    norm_type: str = "layer_norm"
    layer_norm_eps: float = 1e-6
    layer_scale_init_value: float = 0.1
    use_mask_token: bool = False
    use_absolute_position_embeddings: bool = True
    use_mean_pooling: bool = True

    def __post_init__(self):
        for name in ("image_size", "patch_size"):
            object.__setattr__(self, name, _square(getattr(self, name), name))
        sizes = (self.num_channels, self.hidden_size, self.intermediate_size,
                 self.num_hidden_layers, self.num_attention_heads)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Vision dimensions must be positive integers")
        if self.hidden_size % self.num_attention_heads or self.image_size[0] % self.patch_size[0]:
            raise ValueError("Attention heads and patches must divide their respective dimensions")
        if self.norm_type not in ("layer_norm", "rms_norm"):
            raise ValueError("Unsupported InternVision normalization")
        if any(not 0 <= p < 1 for p in (self.hidden_dropout_prob, self.attention_dropout, self.projection_dropout)):
            raise ValueError("Invalid vision dropout")
        if not (0 < self.layer_norm_eps < math.inf and 0 < self.initializer_range < math.inf
                and math.isfinite(self.layer_scale_init_value)):
            raise ValueError("Invalid normalization, initialization or layer scale")

    @property
    def grid_size(self):
        return self.image_size[0] // self.patch_size[0]


class _DynamicQwen2Config(Qwen2Config):
    """The 1B release extends Qwen2 with dynamic NTK frequencies."""

    def _validate_rope(self):
        if self.head_dim <= 2 or not 1 <= self.rope_scaling.get("factor", 0) < math.inf:
            raise ValueError("Dynamic RoPE needs head_dim > 2 and a finite factor >= 1")


def _decoder(values):
    if isinstance(values, (Qwen2Config, LlamaConfig)):
        return values
    if not isinstance(values, dict):
        raise TypeError("Expected a text configuration")
    kind = values.get("model_type", "qwen2")
    if kind not in ("llama", "qwen2"):
        raise ValueError("InternVL supports llama and qwen2 text decoders")
    cls = LlamaConfig if kind == "llama" else Qwen2Config
    scaling = values.get("rope_scaling")
    if (kind == "qwen2" and isinstance(scaling, dict)
            and scaling.get("rope_type", scaling.get("type")) == "dynamic"):
        cls = _DynamicQwen2Config
    # Partial overrides should stay small, even when switching decoder family.
    tiny = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=None)
    return cls.from_dict({**tiny, **values})


@dataclass(frozen=True)
class InternVLConfig(PretrainedConfig):
    """One packed image context token per merged patch group."""

    model_type: str = "internvl"
    vision_config: InternVLVisionConfig = field(default_factory=InternVLVisionConfig)
    text_config: LlamaConfig | Qwen2Config = field(default_factory=dict)
    image_token_id: int = 127
    image_seq_length: int | None = None
    downsample_ratio: float = 0.5
    projector_hidden_act: str = "gelu"
    vision_feature_layer: int = -1
    vision_feature_select_strategy: str = "default"
    pad_token_id: int | None = 0
    tie_word_embeddings: bool | None = None
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.model_type != "internvl":
            raise ValueError("Expected model_type internvl")
        vision, text = self.vision_config, _decoder(self.text_config)
        if isinstance(vision, dict):
            vision = InternVLVisionConfig.from_dict(vision)
        if not isinstance(vision, InternVLVisionConfig):
            raise TypeError("Expected an InternVL vision configuration")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Choose eager or sdpa attention")
        if "sliding_attention" in text.layer_types:
            raise ValueError("InternVL requires full causal attention in every decoder layer")
        stride = merge_stride(self.downsample_ratio)
        if vision.grid_size % stride:
            raise ValueError("downsample_ratio must evenly divide the patch grid")
        length = (vision.grid_size // stride) ** 2
        if self.image_seq_length is not None and (
            type(self.image_seq_length) is not int or self.image_seq_length != length
        ):
            raise ValueError(f"Expected image_seq_length={length} for this tile geometry")
        if self.vision_feature_select_strategy != "default" or self.vision_feature_layer != -1:
            raise ValueError("Use the final vision layer with CLS removed (default)")
        eos = text.eos_token_id if isinstance(text.eos_token_id, list) else [text.eos_token_id]
        if (type(self.image_token_id) is not int or self.image_token_id not in range(text.vocab_size)
                or self.image_token_id in (text.pad_token_id, self.pad_token_id, text.bos_token_id, *eos)):
            raise ValueError("image_token_id must be distinct from text controls and in the vocabulary")
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or self.pad_token_id not in range(text.vocab_size)
        ):
            raise ValueError("Invalid pad_token_id")
        tied = text.tie_word_embeddings if self.tie_word_embeddings is None else self.tie_word_embeddings
        object.__setattr__(self, "tie_word_embeddings", tied)
        object.__setattr__(self, "image_seq_length", length)
        object.__setattr__(self, "vision_config", vision)
        object.__setattr__(self, "text_config", replace(
            text, attention_backend=self.attention_backend, gradient_checkpointing=self.gradient_checkpointing,
            tie_word_embeddings=tied,
        ))

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def media_ids(self):
        return (self.image_token_id,)

    @property
    def dynamic_rope(self):
        return isinstance(self.text_config, _DynamicQwen2Config)

    def to_dict(self):
        # dataclasses.asdict drops the nested model_type class variables.
        return {**super().to_dict(), "text_config": self.text_config.to_dict(),
                "vision_config": self.vision_config.to_dict()}

    @classmethod
    def from_dict(cls, values):
        data = dict(values)
        if "architectures" in data or "transformers_version" in data:
            if not all(isinstance(data.get(k), dict) for k in ("vision_config", "text_config")):
                raise ValueError("External InternVL configurations must include both towers")
            vision, text = data["vision_config"], data["text_config"]
            if any(c.get("auto_map") or c.get("quantization_config") for c in (data, vision, text)):
                raise ValueError("Expected dense InternVL weights without custom code")
            keys = {f.name for f in fields(InternVLVisionConfig)} | {"model_type"}
            data["vision_config"] = {k: v for k, v in vision.items() if k in keys}
            # HF uses the decoder's tying policy even if the outer default is True.
            data["tie_word_embeddings"] = text.get("tie_word_embeddings", False)
            data.setdefault("pad_token_id", text.get("pad_token_id"))
            data = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        return cls(**data)

    def to_transformers_dict(self):
        """Export the nested Transformers 4.57.3 schema."""
        data = self.to_dict()
        data["architectures"] = ["InternVLForConditionalGeneration"]
        data.pop("gradient_checkpointing")
        data.pop("attention_backend")
        keys = ("model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act", "max_position_embeddings",
                "rms_norm_eps", "rope_theta", "rope_scaling", "initializer_range", "attention_dropout",
                "tie_word_embeddings", "pad_token_id", "bos_token_id", "eos_token_id")
        if self.text_config.model_type == "llama":
            keys += ("mlp_bias", "attention_bias")
        else:
            keys += ("use_sliding_window", "sliding_window", "max_window_layers", "layer_types")
        data["text_config"] = {k: data["text_config"][k] for k in keys}
        return data

    @classmethod
    def released(cls):
        """OpenGVLab/InternVL3-1B-hf geometry. Use a meta device for inspection."""
        vision = InternVLVisionConfig(image_size=448, patch_size=14, hidden_size=1024,
                                      intermediate_size=4096, num_hidden_layers=24,
                                      num_attention_heads=16, attention_bias=True, initializer_range=1e-10)
        text = dict(model_type="qwen2", vocab_size=151674, hidden_size=896, intermediate_size=4864,
                    num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2, max_window_layers=70,
                    bos_token_id=151643, eos_token_id=151645, max_position_embeddings=32768,
                    rope_theta=1000000., rope_scaling=dict(rope_type="dynamic", type="dynamic", factor=2.))
        return cls(vision_config=vision, text_config=text, image_token_id=151667, pad_token_id=151643)
