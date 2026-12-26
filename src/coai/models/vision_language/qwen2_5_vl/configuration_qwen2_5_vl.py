"""Configuration for dense Qwen2.5-VL models and local checkpoint exchange.

https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/configuration_qwen2_5_vl.py
"""

from dataclasses import asdict, dataclass, field, fields
import math

from ....configuration_utils import PretrainedConfig
from ...language.qwen2 import Qwen2Config


@dataclass(frozen=True)
class Qwen2_5_VLVisionConfig:
    """Window widths are measured in pixels. Grids count unmerged patches."""

    depth: int = 2
    hidden_size: int = 32
    intermediate_size: int = 64
    num_heads: int = 4
    in_channels: int = 3
    patch_size: int = 4
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    tokens_per_second: int = 4
    window_size: int = 16
    fullatt_block_indexes: tuple[int, ...] = (1,)
    out_hidden_size: int = 64
    hidden_act: str = "silu"
    initializer_range: float = 0.02

    @property
    def patch_width(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    def __post_init__(self):
        sizes = (self.depth, self.hidden_size, self.intermediate_size, self.num_heads, self.in_channels,
                 self.patch_size, self.temporal_patch_size, self.spatial_merge_size, self.tokens_per_second,
                 self.window_size, self.out_hidden_size)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Vision dimensions and temporal scale must be positive integers")
        if self.hidden_size % (4 * self.num_heads):
            raise ValueError("Vision heads require two complete rotary axes")
        if self.window_size < self.patch_size * self.spatial_merge_size:
            raise ValueError("A vision window must contain at least one merge cell")
        full = tuple(self.fullatt_block_indexes)
        if any(type(i) is not int or not 0 <= i < self.depth for i in full) or len(set(full)) != len(full):
            raise ValueError("fullatt_block_indexes must select distinct vision blocks")
        object.__setattr__(self, "fullatt_block_indexes", full)
        if self.hidden_act not in ("silu", "gelu") or not 0 < self.initializer_range < math.inf:
            raise ValueError("Unsupported vision activation or initialization")


@dataclass(frozen=True)
class Qwen2_5_VLTextConfig:
    """Qwen2 decoder with contiguous temporal, height and width frequency bands."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int | None = 2
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 4096
    rope_theta: float = 1000000.
    mrope_section: tuple[int, int, int] = (2, 3, 3)
    attention_dropout: float = 0.
    initializer_range: float = 0.02
    use_sliding_window: bool = False
    sliding_window: int | None = None
    max_window_layers: int = 80
    layer_types: tuple[str, ...] | None = None
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    @property
    def per_layer_window(self) -> bool:
        """Keep issued global KV independent from local layers evicted at decode time."""
        return "sliding_attention" in self.layer_types

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def decoder_config(self, backend="sdpa") -> Qwen2Config:
        options = asdict(self)
        options.pop("mrope_section")
        return Qwen2Config(**options, attention_backend=backend)

    def __post_init__(self):
        decoder = self.decoder_config()
        sections = tuple(self.mrope_section)
        if (len(sections) != 3 or any(type(n) is not int or n < 1 for n in sections)
                or 2 * sum(sections) != decoder.head_dim):
            raise ValueError("mrope_section must partition the rotary pairs into three positive counts")
        object.__setattr__(self, "mrope_section", sections)
        object.__setattr__(self, "layer_types", decoder.layer_types)
        object.__setattr__(self, "sliding_window", decoder.sliding_window)
        object.__setattr__(self, "num_key_value_heads", decoder.num_key_value_heads)
        for token in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
            if token is not None and (type(token) is not int or token not in range(self.vocab_size)):
                raise ValueError("Invalid text control token")


def _options(cls, values):
    return {f.name: values[f.name] for f in fields(cls) if f.name in values}


def _component(cls, value):
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict):
        raise TypeError(f"Expected {cls.__name__} or a dictionary")
    data = value.copy()
    if cls is Qwen2_5_VLTextConfig:
        if data.pop("model_type", "qwen2_5_vl_text") != "qwen2_5_vl_text":
            raise ValueError("Expected Qwen2.5-VL text settings")
        scaling = data.pop("rope_scaling", None) or {}
        if (scaling.get("rope_type", scaling.get("type", "default")) not in ("mrope", "default")
                or scaling.get("mrope_interleaved")):
            raise ValueError("Only default contiguous mRoPE is supported")
        if "mrope_section" in scaling:
            data["mrope_section"] = scaling["mrope_section"]
    else:
        if data.pop("model_type", "qwen2_5_vl") not in ("qwen2_5_vl", "qwen2_5_vl_vision"):
            raise ValueError("Expected Qwen2.5-VL vision settings")
        if "in_chans" in data:
            data.setdefault("in_channels", data.pop("in_chans"))
    if "model_type" in value or "transformers_version" in value:
        data = _options(cls, data)
    return cls(**data)


@dataclass(frozen=True)
class Qwen2_5_VLConfig(PretrainedConfig):
    """Small CPU defaults. Accept both nested and original flat text checkpoints."""

    model_type: str = field(default="qwen2_5_vl", kw_only=True)
    text_config: Qwen2_5_VLTextConfig = field(default_factory=Qwen2_5_VLTextConfig)
    vision_config: Qwen2_5_VLVisionConfig = field(default_factory=Qwen2_5_VLVisionConfig)
    image_token_id: int = 124
    video_token_id: int = 125
    vision_start_token_id: int = 126
    vision_end_token_id: int = 127
    vision_token_id: int | None = None
    tie_word_embeddings: bool = False
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def media_ids(self):
        symbols = (self.image_token_id, self.video_token_id, self.vision_start_token_id, self.vision_end_token_id)
        return symbols if self.vision_token_id is None else (*symbols, self.vision_token_id)

    def __post_init__(self):
        if self.model_type != "qwen2_5_vl" or self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Expected Qwen2.5-VL with eager or sdpa attention")
        text = _component(Qwen2_5_VLTextConfig, self.text_config)
        vision = _component(Qwen2_5_VLVisionConfig, self.vision_config)
        object.__setattr__(self, "text_config", text)
        object.__setattr__(self, "vision_config", vision)
        if vision.out_hidden_size != text.hidden_size:
            raise ValueError("Vision merger output must match the text width")
        ids = self.media_ids
        if (len(set(ids)) != len(ids) or len(ids) >= text.vocab_size
                or any(type(i) is not int or i not in range(text.vocab_size) for i in ids)
                or any(i in ids for i in (text.pad_token_id, text.bos_token_id, text.eos_token_id))):
            raise ValueError("Media IDs must be distinct vocabulary entries reserved for vision")

    @classmethod
    def from_dict(cls, values):
        data = dict(values)
        if data.get("quantization_config"):
            raise ValueError("Quantized archives require conversion to dense weights")
        if "text_config" not in data and "hidden_size" in data:
            text = _options(Qwen2_5_VLTextConfig, data)
            text["rope_scaling"] = data.get("rope_scaling")
            data["text_config"] = text
            data = _options(cls, data)
        if "architectures" in data or "transformers_version" in data:
            if not {"text_config", "vision_config"} <= data.keys():
                raise ValueError("The checkpoint must describe both towers")
            data = _options(cls, data)
        if isinstance(data.get("text_config"), dict):
            text = data["text_config"].copy()
            if "tie_word_embeddings" in text:
                data["tie_word_embeddings"] = text.pop("tie_word_embeddings")
            data["text_config"] = text
        if isinstance(data.get("vision_config"), dict):
            vision = data["vision_config"].copy()
            vision.pop("spatial_patch_size", None)
            data["vision_config"] = vision
        return cls(**data)

    def to_transformers_dict(self):
        data = self.to_dict()
        data.pop("attention_backend")
        data.pop("gradient_checkpointing")
        text, vision = data["text_config"], data["vision_config"]
        text.update(model_type="qwen2_5_vl_text", tie_word_embeddings=self.tie_word_embeddings)
        text["rope_scaling"] = dict(rope_type="default", mrope_section=list(text.pop("mrope_section")))
        text["layer_types"] = list(text["layer_types"])
        vision["model_type"] = self.model_type
        vision["fullatt_block_indexes"] = list(vision["fullatt_block_indexes"])
        data["architectures"] = ["Qwen2_5_VLForConditionalGeneration"]
        return data
