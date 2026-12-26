"""Configuration of the Llama 3.2 Vision tile encoder and cross-attention decoder.

Reference https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/configuration_mllama.py
Model family https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct
"""

from dataclasses import asdict, dataclass, field, fields
import math
from typing import ClassVar

from ....configuration_utils import PretrainedConfig
from ...language.llama.configuration_llama import LlamaConfig


def _dimensions(*sizes):
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Expected positive integer dimensions")


def _indices(values, length, name):
    values = tuple(values)
    if (not values or any(type(i) is not int or not 0 <= i < length for i in values)
            or tuple(sorted(set(values))) != values):
        raise ValueError(f"Expected increasing unique {name} indices within the model")
    return values


@dataclass(frozen=True)
class MllamaVisionConfig:
    """Geometry for a fixed maximum number of tiles per image.

    The local encoder exposes states at selected layer outputs. Concatenating
    these with the global encoder output determines the projector width.
    Aspect ratio IDs are one-based indices into supported_aspect_ratios.
    """

    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 3
    num_global_layers: int = 1
    num_attention_heads: int = 4
    num_channels: int = 3
    image_size: int = 16
    patch_size: int = 4
    max_num_tiles: int = 4
    intermediate_layers_indices: tuple[int, ...] = (0, 2)
    supported_aspect_ratios: tuple[tuple[int, int], ...] | None = None
    norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    initializer_range: float = 0.02

    def __post_init__(self):
        _dimensions(
            self.hidden_size, self.intermediate_size, self.num_hidden_layers, self.num_global_layers,
            self.num_attention_heads, self.num_channels, self.image_size, self.patch_size, self.max_num_tiles,
        )
        if self.hidden_size % self.num_attention_heads or self.image_size % self.patch_size:
            raise ValueError("Vision width and tile size must split evenly into heads and patches")
        if self.hidden_act != "gelu" or not all(
            0 < x < math.inf for x in (self.norm_eps, self.initializer_range)
        ):
            raise ValueError("Expected GELU and finite positive vision scales")
        indices = _indices(self.intermediate_layers_indices, self.num_hidden_layers, "vision tap")
        object.__setattr__(self, "intermediate_layers_indices", indices)
        ratios = self.supported_aspect_ratios
        if ratios is None:
            ratios = tuple(
                (h, w) for h in range(1, self.max_num_tiles + 1)
                for w in range(1, self.max_num_tiles // h + 1)
            )
        ratios = tuple(tuple(x) for x in ratios)
        if not ratios or len(set(ratios)) != len(ratios):
            raise ValueError("The supported tile layouts must be nonempty and unique")
        for ratio in ratios:
            _dimensions(*ratio)
            if len(ratio) != 2 or math.prod(ratio) > self.max_num_tiles:
                raise ValueError("Invalid tile grid")
        object.__setattr__(self, "supported_aspect_ratios", ratios)

    @property
    def patches_per_tile(self):
        return (self.image_size // self.patch_size) ** 2 + 1

    @property
    def vision_output_dim(self):
        return self.hidden_size * (1 + len(self.intermediate_layers_indices))


@dataclass(frozen=True)
class MllamaTextConfig:
    """Cross layers replace selected language blocks and have no text KV."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 5
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    cross_attention_layers: tuple[int, ...] = (1, 3)
    max_position_embeddings: int = 8192
    rope_theta: float = 500000.
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    dropout: float = 0.
    initializer_range: float = 0.02
    bos_token_id: int = 1
    eos_token_id: int | list[int] | None = 2
    pad_token_id: int | None = 0

    def __post_init__(self):
        _dimensions(self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers,
                    self.num_attention_heads, self.num_key_value_heads, self.max_position_embeddings)
        if self.hidden_size % (2 * self.num_attention_heads) or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Mllama requires even head widths and integral GQA groups")
        cross = _indices(self.cross_attention_layers, self.num_hidden_layers, "cross attention")
        if cross[0] == 0:
            raise ValueError("Start the stack with a causal self-attention layer")
        object.__setattr__(self, "cross_attention_layers", cross)
        if self.hidden_act != "silu" or not 0 <= self.dropout < 1:
            raise ValueError("Expected SiLU and a dropout rate in [0, 1)")
        if not all(0 < x < math.inf for x in (self.rope_theta, self.initializer_range, self.rms_norm_eps)):
            raise ValueError("Text scales must be positive and finite")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def decoder_config(self, backend):
        """Use the native Llama block for the unchanged causal layers."""
        data = asdict(self)
        data.pop("cross_attention_layers")
        data["attention_dropout"] = data.pop("dropout")
        return LlamaConfig(**data, head_dim=self.head_dim,
                           attention_backend=backend, tie_word_embeddings=False)


def _nested(cls, data, external):
    if isinstance(data, cls):
        return data
    options = dict(data)
    if cls is MllamaVisionConfig and "attention_heads" in options:
        options.setdefault("num_attention_heads", options.pop("attention_heads"))
    width = options.pop("vision_output_dim", None)
    if external:
        allowed = {f.name for f in fields(cls)}
        options = {k: v for k, v in options.items() if k in allowed}
    config = cls(**options)
    if width is not None and width != config.vision_output_dim:
        raise ValueError("The visual output width disagrees with the selected taps")
    return config


@dataclass(frozen=True)
class MllamaConfig(PretrainedConfig):
    """Small offline defaults with the same tensor contracts as the large model."""

    model_type = "mllama"
    tie_word_embeddings: ClassVar[bool] = False
    vision_config: MllamaVisionConfig = field(default_factory=MllamaVisionConfig)
    text_config: MllamaTextConfig = field(default_factory=MllamaTextConfig)
    image_token_index: int = 128
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False
    compact_memory: bool = True
    cross_query_chunk_size: int = 256
    text_query_chunk_size: int | None = None

    def __post_init__(self):
        vision = _nested(MllamaVisionConfig, self.vision_config, False)
        text = _nested(MllamaTextConfig, self.text_config, False)
        object.__setattr__(self, "text_config", text)
        object.__setattr__(self, "vision_config", vision)
        if self.attention_backend not in ("sdpa", "eager"):
            raise ValueError("Expected sdpa or eager attention")
        if type(self.image_token_index) is not int or not text.vocab_size <= self.image_token_index < text.vocab_size + 8:
            raise ValueError("The image marker must use one of the eight input-only embeddings")
        _dimensions(self.cross_query_chunk_size)
        if self.text_query_chunk_size is not None:
            _dimensions(self.text_query_chunk_size)
        text.decoder_config(self.attention_backend)

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_index,)

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if options.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected an Mllama family configuration")
        if options.get("quantization_config"):
            raise ValueError("Convert quantized archives to floating weights first")
        if "architectures" in options or "transformers_version" in options:
            if not {"text_config", "vision_config"} <= options.keys():
                raise ValueError("External Mllama archives must describe both towers")
            text = _nested(MllamaTextConfig, options["text_config"], True)
            vision = _nested(MllamaVisionConfig, options["vision_config"], True)
            return cls(vision, text, options.get("image_token_index", text.vocab_size))
        return cls(**options)

    def to_transformers_dict(self):
        vision = asdict(self.vision_config)
        vision.update(model_type="mllama_vision_model", vision_output_dim=self.vision_config.vision_output_dim)
        text = asdict(self.text_config)
        text.update(model_type="mllama_text_model", tie_word_embeddings=False)
        return dict(
            model_type=self.model_type, image_token_index=self.image_token_id, tie_word_embeddings=False,
            architectures=["MllamaForConditionalGeneration"], vision_config=vision, text_config=text,
        )
