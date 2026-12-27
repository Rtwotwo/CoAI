"""Configuration for the early-fusion Llama 4 Scout and Maverick architectures.

Sources
-------
https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/configuration_llama4.py
https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/blob/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/tokenizer_config.json
https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json
"""

from dataclasses import dataclass, field, fields

from ....configuration_utils import PretrainedConfig
from ...language.llama4 import Llama4TextConfig
from .vision import Llama4VisionConfig


@dataclass(frozen=True)
class Llama4Config(PretrainedConfig):
    """Describe a pair of towers, their connector and six distinct visual symbols.

    The patch slot is named image_token_index in the checkpoint. The
    separate image separator introduces the final global view. Keeping
    both IDs prevents the global marker from consuming a feature vector.
    Defaults describe a small model suitable for offline regression.
    """

    model_type = "llama4"
    text_config: Llama4TextConfig = field(default_factory=lambda: Llama4TextConfig(pad_token_id=0))
    vision_config: Llama4VisionConfig = field(default_factory=Llama4VisionConfig)
    image_token_index: int = 127
    boi_token_index: int = 122
    eoi_token_index: int = 123
    tile_x_separator_id: int = 124
    tile_y_separator_id: int = 125
    image_separator_id: int = 126
    pad_token_id: int | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self):
        for name, kind in (("text_config", Llama4TextConfig), ("vision_config", Llama4VisionConfig)):
            value = getattr(self, name)
            if isinstance(value, dict):
                value = kind.from_dict(dict(value))
                object.__setattr__(self, name, value)
            if not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__}")
        text = self.text_config
        if self.pad_token_id is None:
            object.__setattr__(self, "pad_token_id", text.pad_token_id)
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < self.vocab_size
        ):
            raise ValueError("Invalid padding token ID")
        eos = text.eos_token_id
        stop = tuple(eos) if isinstance(eos, (tuple, list)) else (eos,)
        reserved = (self.pad_token_id, text.pad_token_id, text.bos_token_id, *stop)
        if (any(type(i) is not int or not 0 <= i < self.vocab_size or i in reserved for i in self.media_ids)
                or len(set(self.media_ids)) != 6):
            raise ValueError("Reserve six distinct in-vocabulary media symbols outside BOS, EOS and padding")
        if self.tie_word_embeddings != text.tie_word_embeddings:
            raise ValueError("The wrapper and text decoder must agree on shared embeddings")

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_token_id(self):
        """The slot filled by one projected patch."""
        return self.image_token_index

    @property
    def image_seq_length(self):
        """Number of features for one tile, including the global view when used alone."""
        return self.vision_config.tokens_per_tile

    @property
    def media_ids(self):
        return (self.image_token_index, self.boi_token_index, self.eoi_token_index,
                self.image_separator_id, self.tile_x_separator_id, self.tile_y_separator_id)

    @classmethod
    def released(cls, variant="scout"):
        """Select scout or maverick Instruct, or append -base for the base checkpoint."""
        return cls(
            text_config=Llama4TextConfig.released(variant), vision_config=Llama4VisionConfig.released(),
            boi_token_index=200080, eoi_token_index=200081, image_token_index=200092,
            tile_x_separator_id=200084, tile_y_separator_id=200085, image_separator_id=200090,
        )

    @classmethod
    def from_dict(cls, values):
        """Normalize published metadata while rejecting incompatible checkpoint layouts."""
        data = dict(values)
        if data.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected a multimodal Llama 4 configuration")
        if data.get("quantization_config") or data.get("auto_map"):
            raise ValueError("Expected native floating-point weights without remote model code")
        for alias, key in (("image_token_id", "image_token_index"), ("boi_token_id", "boi_token_index"),
                           ("eoi_token_id", "eoi_token_index")):
            if alias in data and data.setdefault(key, data[alias]) != data.pop(alias):
                raise ValueError(f"Conflicting {key} settings")
        if "architectures" in data or "transformers_version" in data:
            if not all(isinstance(data.get(key), dict) for key in ("text_config", "vision_config")):
                raise ValueError("A published checkpoint must describe both Llama 4 towers")
            data = {key.name: data[key.name] for key in fields(cls) if key.name in data}
        if data.get("image_token_index") == 200092:
            for name, value in (("tile_x_separator_id", 200084), ("tile_y_separator_id", 200085),
                                ("image_separator_id", 200090), ("boi_token_index", 200080),
                                ("eoi_token_index", 200081)):
                data.setdefault(name, value)
        return cls(**data)

    def to_dict(self):
        """Preserve nested family identifiers for strict local round-trips."""
        return {**super().to_dict(), "text_config": self.text_config.to_dict(),
                "vision_config": self.vision_config.to_dict()}

    def to_transformers_dict(self):
        """Keep native marker metadata when exporting a compatible checkpoint."""
        text = self.text_config.to_transformers_dict()
        return {**self.to_dict(), "text_config": text, "architectures": ["Llama4ForConditionalGeneration"]}
