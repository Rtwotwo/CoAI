"""Gemma 3 multimodal configuration and family geometries.

https://arxiv.org/abs/2503.19786
https://github.com/google/gemma_pytorch/blob/main/gemma/config.py
https://github.com/google/gemma_pytorch/blob/main/gemma/siglip_vision/config.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/configuration_gemma3.py
"""

from dataclasses import asdict, dataclass, field, fields
import math

from ....configuration_utils import PretrainedConfig
from ...language.gemma3 import Gemma3TextConfig
from ..paligemma.configuration_paligemma import PaliGemmaVisionConfig


@dataclass(frozen=True)
class Gemma3VisionConfig(PaliGemmaVisionConfig):
    """Unpooled SigLIP features, followed by a separate spatial pooling projector."""

    @classmethod
    def from_dict(cls, values):
        if values.get("model_type", "siglip_vision_model") != "siglip_vision_model":
            raise ValueError("Expected a SigLIP vision configuration")
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})


def _small_text():
    """Use two local layers and one global layer for inexpensive CPU examples."""
    return Gemma3TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, query_pre_attn_scalar=16.,
        sliding_window=16, sliding_window_pattern=3, max_position_embeddings=4096,
        attention_backend="sdpa",
    )


@dataclass(frozen=True)
class Gemma3Config(PretrainedConfig):
    """Combine a Gemma 3 text decoder with a fixed-resolution SigLIP encoder.

    The vocabulary may end exactly at the image marker index. That sentinel
    is replaced before lookup. BOI and EOI remain ordinary vocabulary tokens.
    """

    model_type = "gemma3"
    text_config: Gemma3TextConfig = field(default_factory=_small_text)
    vision_config: Gemma3VisionConfig = field(default_factory=Gemma3VisionConfig)
    mm_tokens_per_image: int = 4
    boi_token_index: int = 125
    eoi_token_index: int = 126
    image_token_index: int = 127
    initializer_range: float = 0.02
    freeze_vision: bool = False

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            object.__setattr__(self, "text_config", Gemma3TextConfig.from_dict(self.text_config))
        if isinstance(self.vision_config, dict):
            object.__setattr__(self, "vision_config", Gemma3VisionConfig.from_dict(self.vision_config))
        if not isinstance(self.text_config, Gemma3TextConfig) or not isinstance(self.vision_config, Gemma3VisionConfig):
            raise TypeError("Expected Gemma 3 text and vision configurations")
        if self.text_config.use_bidirectional_attention:
            raise ValueError("The image-to-text decoder requires causal text")
        if type(self.freeze_vision) is not bool or not 0 < self.initializer_range < math.inf:
            raise ValueError("Invalid initializer or freeze_vision switch")
        tokens = self.mm_tokens_per_image
        if type(tokens) is not int or tokens <= 0 or math.isqrt(tokens) ** 2 != tokens:
            raise ValueError("mm_tokens_per_image must be a positive square")
        if (self.vision_config.image_size // self.vision_config.patch_size) % math.isqrt(tokens):
            raise ValueError("The requested image grid must evenly divide the patch grid")
        special = (self.boi_token_index, self.eoi_token_index, self.image_token_index)
        if any(type(i) is not int or i < 0 for i in special) or len(set(special)) != 3:
            raise ValueError("Expected three distinct nonnegative image control IDs")
        if max(special[:2]) >= self.vocab_size or self.image_token_id == self.text_config.pad_token_id:
            raise ValueError("BOI and EOI need embeddings and the image marker cannot be padding")

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_id,)

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def tie_word_embeddings(self):
        return self.text_config.tie_word_embeddings

    @property
    def attention_backend(self):
        return self.text_config.attention_backend

    @property
    def gradient_checkpointing(self):
        return self.text_config.gradient_checkpointing

    @classmethod
    def for_size(cls, size: str):
        """Construct a paper-scale geometry, with the HF padded vocabulary.

        Use the actual checkpoint's config.json when loading weights. The
        preset deliberately allocates no tensors and downloads no files.
        """
        layouts = {
            "4b": (34, 2560, 10240, 8, 4, 256, 256),
            "12b": (48, 3840, 15360, 16, 8, 256, 256),
            "27b": (62, 5376, 21504, 32, 16, 128, 168),
        }
        if size not in layouts:
            raise ValueError("Choose 4b, 12b or 27b for a multimodal Gemma 3 model")
        layers, width, ff, heads, kv, dim, scale = layouts[size]
        text = Gemma3TextConfig(
            vocab_size=262208, hidden_size=width, intermediate_size=ff, num_hidden_layers=layers,
            num_attention_heads=heads, num_key_value_heads=kv, head_dim=dim,
            query_pre_attn_scalar=scale, sliding_window=1024, max_position_embeddings=131072,
            rope_scaling={"rope_type": "linear", "factor": 8.0}, attention_backend="sdpa",
        )
        vision = Gemma3VisionConfig(image_size=896, patch_size=14, hidden_size=1152,
                                    intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16)
        return cls(text_config=text, vision_config=vision, mm_tokens_per_image=256,
                   boi_token_index=255999, eoi_token_index=256000, image_token_index=262144)

    @classmethod
    def from_dict(cls, values):
        """Resolve tokenizer aliases and validate nested upstream metadata."""
        data = dict(values)
        if data.get("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a Gemma 3 image-text checkpoint")
        if data.get("auto_map") or data.get("quantization_config"):
            raise ValueError("Only built-in dense floating-point checkpoints are supported")
        for stem in ("image", "boi", "eoi"):
            alias, key = stem + "_token_id", stem + "_token_index"
            if alias in data:
                if data.setdefault(key, data[alias]) != data[alias]:
                    raise ValueError(f"Conflicting {stem} marker values")
                del data[alias]
        if "architectures" in data or "transformers_version" in data:
            # HF omits values equal to its own defaults in diff configs.
            if "text_config" not in data or "vision_config" not in data:
                raise ValueError("Expected both text_config and vision_config")
            for key, default in (("boi_token_index", 255999), ("eoi_token_index", 256000),
                                 ("image_token_index", 262144), ("mm_tokens_per_image", 256)):
                data.setdefault(key, default)
            return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})
        return super().from_dict(data)

    def to_transformers_dict(self):
        """Write explicit projection geometry for strict local SafeTensors exchange."""
        data = self.to_dict()
        data.update(text_config=self.text_config.to_dict(),
                    vision_config=dict(asdict(self.vision_config), model_type="siglip_vision_model"),
                    tie_word_embeddings=self.tie_word_embeddings)
        return data
