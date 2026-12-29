"""Ministral 3 Base-2512 configurations and Transformers checkpoint translation.

https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json
https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/blob/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef/config.json
https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/blob/5b0ceedbb42dff466ae60b258ba296f32da51384/config.json
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/configuration_ministral3.py
"""

import math
from dataclasses import dataclass, field, fields, replace

from ..mistral3 import Mistral3Config, Mistral3TextConfig, PixtralVisionConfig


def _rotary_options(options, default_theta):
    """Read the v5 nested base and check older duplicate rope_theta fields."""
    rope = options.pop("rope_parameters", None)
    if rope is None:
        return None
    if not isinstance(rope, dict):
        raise ValueError("Expected a rope_parameters dictionary")
    theta = rope.get("rope_theta", options.get("rope_theta", default_theta))
    if options.setdefault("rope_theta", theta) != theta:
        raise ValueError("Conflicting rotary bases")
    return rope


@dataclass(frozen=True)
class Ministral3VisionConfig(PixtralVisionConfig):
    """Pixtral with the default 2D rotary layout used by all three releases."""

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        rope = _rotary_options(options, cls.rope_theta)
        if rope is not None and (rope.get("rope_type") != "default" or rope.keys() - {"rope_type", "rope_theta"}):
            raise ValueError("Expected default Pixtral RoPE")
        return super().from_dict(options)


@dataclass(frozen=True)
class Ministral3TextConfig(Mistral3TextConfig):
    """Full-attention GQA with YaRN and a position-dependent query multiplier."""

    model_type = "ministral3"
    max_position_embeddings: int = 262144
    pad_token_id: int | None = 11
    rope_theta: float | None = None
    rope_parameters: dict | None = None

    def __post_init__(self):
        if self.sliding_window is not None or self.rope_scaling is not None:
            raise ValueError("Use full attention and the Ministral 3 rope_parameters schema")
        if self.rope_parameters is not None and not isinstance(self.rope_parameters, dict):
            raise ValueError("Expected a rope_parameters dictionary")
        rope = dict(
            rope_type="yarn", type="yarn", rope_theta=1e6 if self.rope_theta is None else self.rope_theta,
            original_max_position_embeddings=16384, factor=16., beta_fast=32., beta_slow=1.,
            mscale=1., mscale_all_dim=1., llama_4_scaling_beta=0.1,
        )
        custom = self.rope_parameters or {}
        if custom.keys() - rope.keys() - {"max_position_embeddings", "truncate", "attention_factor"}:
            raise ValueError("Unsupported Ministral 3 rotary parameters")
        rope.update(custom)
        if rope["type"] != "yarn" or rope["rope_type"] != "yarn":
            raise ValueError("Expected YaRN rotary parameters")
        if self.rope_theta is not None and self.rope_theta != rope["rope_theta"]:
            raise ValueError("Conflicting rotary bases")
        original = rope["original_max_position_embeddings"]
        if (type(original) is not int or original < 1
                or rope.get("max_position_embeddings", self.max_position_embeddings) != self.max_position_embeddings
                or type(rope.get("truncate", True)) is not bool):
            raise ValueError("Invalid YaRN context or truncation settings")
        for name in ("rope_theta", "factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim",
                     "llama_4_scaling_beta", "attention_factor"):
            value = rope.get(name, 1.)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid YaRN setting {name}")
        if (rope["factor"] < 1 or rope["rope_theta"] <= 1 or not rope["beta_fast"] > rope["beta_slow"] > 0
                or not rope.get("attention_factor", 1.)):
            raise ValueError("Invalid YaRN frequency range or scale")
        object.__setattr__(self, "rope_theta", rope["rope_theta"])
        object.__setattr__(self, "rope_parameters", rope)
        super().__post_init__()

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        rope = _rotary_options(options, 1e6)
        # The common v4 decoder reader validates heads, biases and checkpoint
        # options. Pass the v5-only fields through our own validator.
        return replace(super().from_dict(options), rope_parameters=rope)


@dataclass(frozen=True)
class Ministral3Config(Mistral3Config):
    """A tiny image-text configuration with explicit Base-2512 release presets."""

    model_type: str = "ministral3_vl"
    vision_config: Ministral3VisionConfig = field(default_factory=Ministral3VisionConfig)
    text_config: Ministral3TextConfig = field(default_factory=Ministral3TextConfig)
    pad_token_id: int | None = 11

    def __post_init__(self):
        if self.model_type != "ministral3_vl":
            raise ValueError("Expected native ministral3_vl configuration")
        vision, text = self.vision_config, self.text_config
        if isinstance(vision, dict):
            vision = Ministral3VisionConfig.from_dict(vision)
        if isinstance(text, dict):
            text = Ministral3TextConfig.from_dict(text)
        if not isinstance(vision, PixtralVisionConfig) or not isinstance(text, Ministral3TextConfig):
            raise TypeError("Expected a Pixtral tower and a Ministral 3 decoder")
        # Validate the same fusion geometry, media IDs and runtime settings as
        # Mistral3 without constructing or allocating a second model.
        shared = {f.name: getattr(self, f.name) for f in fields(Mistral3Config)
                  if f.name not in ("model_type", "vision_config", "text_config")}
        checked = Mistral3Config(vision_config=vision, text_config=text, **shared)
        object.__setattr__(self, "vision_config", checked.vision_config)
        object.__setattr__(self, "text_config", checked.text_config)
        object.__setattr__(self, "tie_word_embeddings", checked.tie_word_embeddings)

    @classmethod
    def released(cls, size: str = "3b"):
        """Build the published dense 3B, 8B or 14B geometry. Use meta for shape checks."""
        # Width, gated MLP width, depth, rotary base and embedding sharing.
        variants = {
            "3b": (3072, 9216, 26, 1e6, True),
            "8b": (4096, 14336, 34, 1e6, False),
            "14b": (5120, 16384, 40, 1e9, False),
        }
        if not isinstance(size, str) or size.lower() not in variants:
            raise ValueError("Choose 3b, 8b or 14b")
        width, hidden, layers, theta, tied = variants[size.lower()]
        vision = Ministral3VisionConfig(
            image_size=1540, patch_size=14, hidden_size=1024, intermediate_size=4096,
            num_attention_heads=16, num_hidden_layers=24,
        )
        text = Ministral3TextConfig(
            vocab_size=131072, hidden_size=width, intermediate_size=hidden, num_hidden_layers=layers,
            num_attention_heads=32, num_key_value_heads=8, head_dim=128, rope_theta=theta,
            tie_word_embeddings=tied,
        )
        return cls(vision_config=vision, text_config=text)

    @classmethod
    def from_dict(cls, values):
        """Disambiguate the upstream mistral3 container by its nested decoder tag."""
        options = dict(values)
        if options.get("model_type") == "mistral3" or "architectures" in options or "transformers_version" in options:
            text, vision = options.get("text_config"), options.get("vision_config")
            if (options.get("model_type", cls.model_type) not in ("mistral3", cls.model_type)
                    or not isinstance(text, dict) or text.get("model_type") != "ministral3"
                    or not isinstance(vision, dict) or vision.get("model_type") != "pixtral"):
                raise ValueError("Expected a mistral3 checkpoint with ministral3 text and pixtral vision")
            options["model_type"] = cls.model_type
            options.setdefault("architectures", ["Mistral3ForConditionalGeneration"])
        return super().from_dict(options)

    def to_dict(self):
        """Keep both nested type tags in a native checkpoint for unambiguous dispatch."""
        return {**super().to_dict(), "vision_config": self.vision_config.to_dict(),
                "text_config": self.text_config.to_dict()}

    def to_transformers_dict(self):
        """Use the upstream composite type and v5 rotary dictionaries for SafeTensors."""
        data = super().to_transformers_dict()
        data.update(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"])
        text, vision = data["text_config"], data["vision_config"]
        text.pop("rope_theta")
        text["rope_parameters"] = dict(self.text_config.rope_parameters)
        vision["rope_parameters"] = dict(rope_type="default", rope_theta=vision.pop("rope_theta"))
        return data
