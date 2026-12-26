"""Dense Qwen3-VL configuration with explicit visual and language contracts.

Architecture https://arxiv.org/abs/2511.21631
Checkpoint schema https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json
Reference https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_vl
"""

from dataclasses import asdict, dataclass, field, fields
import math

from ....configuration_utils import PretrainedConfig
from ...language.qwen3 import Qwen3Config


@dataclass(frozen=True)
class Qwen3VLVisionConfig:
    """Vision tower geometry. Grid sizes refer to patches before merging."""

    depth: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_heads: int = 4
    in_channels: int = 3
    patch_size: int = 4
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 64
    out_hidden_size: int = 64
    deepstack_visual_indexes: tuple[int, ...] = (0, 1)
    hidden_act: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02

    @property
    def patch_width(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    def __post_init__(self):
        sizes = (
            self.hidden_size, self.intermediate_size, self.num_heads, self.depth, self.in_channels,
            self.patch_size, self.temporal_patch_size, self.spatial_merge_size,
            self.num_position_embeddings, self.out_hidden_size,
        )
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Vision dimensions must be positive integers")
        if self.hidden_size % (4 * self.num_heads):
            raise ValueError("Each vision head needs two complete rotary axes")
        if math.isqrt(self.num_position_embeddings) ** 2 != self.num_position_embeddings:
            raise ValueError("Learned patch positions require a square reference grid")
        indexes = tuple(self.deepstack_visual_indexes)
        if any(type(i) is not int or not 0 <= i < self.depth for i in indexes):
            raise ValueError("DeepStack taps must identify existing vision blocks")
        if tuple(sorted(set(indexes))) != indexes:
            raise ValueError("DeepStack taps must be unique and increasing")
        object.__setattr__(self, "deepstack_visual_indexes", indexes)
        if self.hidden_act not in ("gelu_pytorch_tanh", "gelu", "silu") or not 0 < self.initializer_range < math.inf:
            raise ValueError("Unsupported vision activation or initialization")


@dataclass(frozen=True)
class Qwen3VLTextConfig:
    """Text decoder settings. Rotary sections count frequency pairs per axis."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 4096
    rope_theta: float = 5000000.
    mrope_section: tuple[int, int, int] = (4, 2, 2)
    attention_bias: bool = False
    attention_dropout: float = 0.
    initializer_range: float = 0.02
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    def __post_init__(self):
        sections = tuple(self.mrope_section)
        object.__setattr__(self, "mrope_section", sections)
        if (len(sections) != 3 or any(type(n) is not int or n < 1 for n in sections)
                or 2 * sum(sections) != self.head_dim):
            raise ValueError("mrope_section must partition the rotary pairs into three positive counts")
        if any(3 * (sections[i] - 1) + i >= sum(sections) for i in (1, 2)):
            raise ValueError("Height or width exceeds the interleaved frequency layout")
        for token in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
            if token is not None and (type(token) is not int or not 0 <= token < self.vocab_size):
                raise ValueError("Invalid text special token ID")

    def decoder_config(self, backend: str, checkpointing: bool) -> Qwen3Config:
        """Reuse validated dense Qwen3 projections, layer norms and SwiGLU blocks."""
        options = asdict(self)
        options.pop("mrope_section")
        return Qwen3Config(**options, attention_backend=backend, gradient_checkpointing=checkpointing)


def _nested(cls, data):
    if isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"Expected {cls.__name__} or a dictionary")
    options = dict(data)
    if cls is Qwen3VLTextConfig:
        scaling = options.pop("rope_scaling", None)
        if scaling:
            if (scaling.get("rope_type", scaling.get("type", "default")) != "default"
                    or not scaling.get("mrope_interleaved", True)):
                raise ValueError("Only default interleaved Qwen3-VL rotary frequencies are supported")
            if "mrope_section" in scaling:
                options["mrope_section"] = scaling["mrope_section"]
    # Transformers configuration files include serialization metadata.
    # Never execute custom classes from the checkpoint directory.
    known = {item.name for item in fields(cls)}
    if "model_type" in options:
        allowed = ("qwen3_vl_text",) if cls is Qwen3VLTextConfig else ("qwen3_vl", "qwen3_vl_vision")
        if options["model_type"] not in allowed:
            raise ValueError("Expected the dense Qwen3-VL checkpoint schema")
        options = {name: value for name, value in options.items() if name in known}
    return cls(**options)


@dataclass(frozen=True)
class Qwen3VLConfig(PretrainedConfig):
    """Compact offline defaults. Load a published layout through from_pretrained.

    Vision and text widths meet at each merger. The number of intermediate
    vision taps determines how many initial decoder blocks receive residuals.
    """

    model_type = "qwen3_vl"
    text_config: Qwen3VLTextConfig = field(default_factory=Qwen3VLTextConfig)
    vision_config: Qwen3VLVisionConfig = field(default_factory=Qwen3VLVisionConfig)
    image_token_id: int = 124
    video_token_id: int = 125
    vision_start_token_id: int = 126
    vision_end_token_id: int = 127
    tie_word_embeddings: bool = False
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        text = _nested(Qwen3VLTextConfig, self.text_config)
        vision = _nested(Qwen3VLVisionConfig, self.vision_config)
        object.__setattr__(self, "text_config", text)
        object.__setattr__(self, "vision_config", vision)
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Choose eager or sdpa attention")
        text.decoder_config(self.attention_backend, self.gradient_checkpointing)
        if vision.out_hidden_size != text.hidden_size or len(vision.deepstack_visual_indexes) > text.num_hidden_layers:
            raise ValueError("Vision merger width and DeepStack depth must fit the text stack")
        special = self.media_ids
        if len(set(special)) != 4 or any(type(i) is not int or not 0 <= i < text.vocab_size for i in special):
            raise ValueError("Provide four distinct in-vocabulary media symbols")
        if any(i in special for i in (text.pad_token_id, text.bos_token_id, text.eos_token_id)):
            raise ValueError("Media symbols must be distinct from text control tokens")

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @property
    def media_ids(self) -> tuple[int, int, int, int]:
        return self.image_token_id, self.video_token_id, self.vision_start_token_id, self.vision_end_token_id

    @classmethod
    def from_dict(cls, values):
        raw = dict(values)
        if raw.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a dense Qwen3-VL configuration")
        if raw.get("quantization_config"):
            raise ValueError("Convert quantized weights before loading a dense checkpoint")
        if "architectures" in raw or "transformers_version" in raw:
            if not {"text_config", "vision_config"} <= raw.keys():
                raise ValueError("A Transformers archive must describe both towers")
            known = {item.name for item in fields(cls)}
            raw = {key: value for key, value in raw.items() if key in known}
        return cls(**raw)

    def to_transformers_dict(self) -> dict:
        """Translate the native nested config into the pinned public schema."""
        data = self.to_dict()
        data.pop("attention_backend")
        data.pop("gradient_checkpointing")
        text = data["text_config"]
        text.update(model_type="qwen3_vl_text", tie_word_embeddings=self.tie_word_embeddings)
        text["rope_scaling"] = dict(
            rope_type="default", mrope_interleaved=True, mrope_section=list(text.pop("mrope_section")),
        )
        data["vision_config"]["model_type"] = self.model_type
        data["vision_config"]["deepstack_visual_indexes"] = list(self.vision_config.deepstack_visual_indexes)
        data["architectures"] = ["Qwen3VLForConditionalGeneration"]
        return data
