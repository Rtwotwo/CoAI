"""Aya Vision configuration for the Cohere and Cohere2 decoder generations.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/aya_vision/configuration_aya_vision.py
https://huggingface.co/unsloth/aya-vision-8b/blob/main/config.json
https://huggingface.co/unsloth/aya-vision-32b-bnb-4bit/blob/main/config.json

The public mirrors document geometry. Presets construct floating point
networks and do not apply the mirror's optional weight quantization.
"""

from dataclasses import asdict, dataclass, field, fields, replace
import math

from ....configuration_utils import PretrainedConfig
from ...lm.cohere import CohereConfig
from ...lm.cohere2 import Cohere2Config
from ..paligemma.configuration_paligemma import PaliGemmaVisionConfig as AyaVisionEncoderConfig


def _parse_text(raw):
    if isinstance(raw, Cohere2Config):
        return raw
    values = dict(raw)
    kind = values.get("model_type", "cohere2")
    classes = {"cohere": CohereConfig, "cohere2": Cohere2Config}
    if kind not in classes:
        raise ValueError("Aya Vision requires a Cohere or Cohere2 decoder")
    for name in ("use_cache", "cache_implementation", "torch_dtype", "dtype", "_name_or_path"):
        values.pop(name, None)
    return classes[kind].from_dict(values)


def _parse_vision(raw):
    if isinstance(raw, AyaVisionEncoderConfig):
        return raw
    values = dict(raw)
    if values.pop("model_type", "siglip_vision_model") != "siglip_vision_model":
        raise ValueError("Aya Vision requires a SigLIP vision encoder")
    if "transformers_version" in values or "return_dict" in values:
        values = {f.name: values[f.name] for f in fields(AyaVisionEncoderConfig) if f.name in values}
    for name in ("torch_dtype", "dtype", "_name_or_path"):
        values.pop(name, None)
    return AyaVisionEncoderConfig(**values)


@dataclass(frozen=True)
class AyaVisionConfig(PretrainedConfig):
    """Configure a fixed crop grid and the decoder consuming its projected patches.

    The default is a small CPU model. The encoder uses every patch, without
    a class token. A negative feature index addresses the encoder history,
    including the initial patch embeddings and excluding the final norm.
    """

    model_type = "aya_vision"
    text_config: Cohere2Config = field(default_factory=Cohere2Config)
    vision_config: AyaVisionEncoderConfig = field(default_factory=AyaVisionEncoderConfig)
    image_token_index: int = 127
    downsample_factor: int = 2
    vision_feature_layer: int = -1
    vision_feature_select_strategy: str = "full"
    alignment_intermediate_size: int | None = None
    adapter_layer_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        cfg, vision = _parse_text(self.text_config), _parse_vision(self.vision_config)
        cfg = replace(cfg, attention_backend=self.attention_backend,
                      gradient_checkpointing=self.gradient_checkpointing)
        object.__setattr__(self, "text_config", cfg)
        object.__setattr__(self, "vision_config", vision)
        if type(self.tie_word_embeddings) is not bool or vision.vision_use_head:
            raise ValueError("Use a Boolean tying flag and a headless SigLIP tower")
        if (type(self.image_token_index) is not int or not 0 <= self.image_token_index < cfg.vocab_size
                or self.image_token_index in (cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id)):
            raise ValueError("Reserve an in-vocabulary image ID distinct from padding, BOS and EOS")
        factor = self.downsample_factor
        if type(factor) is not int or factor < 1 or (vision.image_size // vision.patch_size) % factor:
            raise ValueError("The downsampling factor must divide each side of the patch grid")
        layers = vision.num_hidden_layers
        if (self.vision_feature_select_strategy != "full" or type(self.vision_feature_layer) is not int
                or not -layers - 1 <= self.vision_feature_layer <= layers):
            raise ValueError("Select a single full SigLIP patch grid at an existing encoder depth")
        if self.alignment_intermediate_size is None:
            object.__setattr__(self, "alignment_intermediate_size", cfg.hidden_size)
        size = self.alignment_intermediate_size
        if type(size) is not int or size <= 0 or size % 2 or not 0 < self.adapter_layer_norm_eps < math.inf:
            raise ValueError("The SwiGLU projector requires an even width and positive finite epsilon")

    @property
    def image_seq_length(self):
        return self.vision_config.num_image_tokens // self.downsample_factor ** 2

    @property
    def image_token_id(self):
        return self.image_token_index

    @property
    def media_ids(self):
        return (self.image_token_index,)

    @property
    def max_position_embeddings(self):
        return self.text_config.max_position_embeddings

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @classmethod
    def from_dict(cls, values):
        raw = dict(values)
        if raw.pop("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Expected an aya_vision configuration")
        if raw.get("quantization_config"):
            raise ValueError("Load dense floating checkpoints or use an explicit geometry preset")
        if "image_token_id" in raw:
            token = raw.pop("image_token_id")
            if raw.setdefault("image_token_index", token) != token:
                raise ValueError("Inconsistent image marker IDs")
        if "architectures" in raw or "transformers_version" in raw:
            # Older repositories put the text special tokens only at the top level.
            text = dict(raw["text_config"])
            for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
                if key in raw:
                    text.setdefault(key, raw[key])
            raw["text_config"] = text
            raw = {f.name: raw[f.name] for f in fields(cls) if f.name in raw}
        return cls(**raw)

    def to_dict(self):
        values = super().to_dict()
        values["text_config"] = self.text_config.to_dict()
        return values

    def to_transformers_dict(self):
        values = self.to_dict()
        values["vision_config"] = dict(asdict(self.vision_config), model_type="siglip_vision_model")
        values["text_config"] = self.text_config.to_transformers_dict()
        for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            values[name] = getattr(self.text_config, name)
        return values

    @classmethod
    def _preset(cls, large):
        vision = AyaVisionEncoderConfig(image_size=364, patch_size=14, hidden_size=1152,
                                        intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16)
        common = dict(vocab_size=256000, num_key_value_heads=8, head_dim=128,
                      bos_token_id=5, eos_token_id=255001, pad_token_id=0)
        if large:
            text = CohereConfig(hidden_size=8192, intermediate_size=24576, num_attention_heads=64,
                                num_hidden_layers=40, rope_theta=4000000., **common)
        else:
            text = Cohere2Config(hidden_size=4096, intermediate_size=14336, num_attention_heads=32,
                                 num_hidden_layers=32, rope_theta=50000., sliding_window=4096,
                                 logit_scale=0.25, **common)
        return cls(text_config=text, vision_config=vision, image_token_index=255022 if large else 255036,
                   alignment_intermediate_size=49152 if large else 28672)

    @classmethod
    def aya_8b(cls):
        """Build the alternating-window geometry without allocating any weights."""
        return cls._preset(False)

    @classmethod
    def aya_32b(cls):
        """Build the dense global rotary geometry without allocating any weights."""
        return cls._preset(True)
