"""Idefics3 geometry with small defaults for local experiments.

https://arxiv.org/abs/2408.12637
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/configuration_idefics3.py
"""

from dataclasses import dataclass, field, fields, replace
import math

from ....configuration_utils import PretrainedConfig
from ...language.llama import LlamaConfig
from .position_idefics3 import POSITION_BUCKET_POLICIES


@dataclass(frozen=True)
class Idefics3VisionConfig(PretrainedConfig):
    """Patch projection and learned position table for the variable-resolution tower."""

    model_type = "idefics3_vision"
    image_size: int = 16
    patch_size: int = 4
    num_channels: int = 3
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    hidden_act: str = "gelu_pytorch_tanh"
    attention_dropout: float = 0.
    layer_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    position_bucket_policy: str = "legacy"

    def __post_init__(self):
        if self.position_bucket_policy not in POSITION_BUCKET_POLICIES:
            raise ValueError(f"Choose position_bucket_policy from {POSITION_BUCKET_POLICIES}")
        sizes = (self.image_size, self.patch_size, self.num_channels, self.hidden_size,
                 self.intermediate_size, self.num_hidden_layers, self.num_attention_heads)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Vision dimensions must be positive integers")
        # Valid strided convolution drops an incomplete bottom or right patch.
        # https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/config.json
        if self.image_size < self.patch_size or self.hidden_size % self.num_attention_heads:
            raise ValueError("Expected at least one complete patch and evenly divided attention heads")
        if self.hidden_act not in ("gelu_pytorch_tanh", "gelu", "relu", "silu"):
            raise ValueError("Unsupported vision activation")
        if not 0 <= self.attention_dropout < 1 or not all(
            0 < n < math.inf for n in (self.layer_norm_eps, self.initializer_range)
        ):
            raise ValueError("Invalid dropout, layer norm epsilon or initialization scale")

    def patch_grid(self, height: int, width: int) -> tuple[int, int]:
        """Return the valid Conv2d grid, dropping partial windows on either axis."""
        return height // self.patch_size, width // self.patch_size


@dataclass(frozen=True)
class Idefics3TextConfig(LlamaConfig):
    """Llama with small dimensions and grouped attention available via num_key_value_heads."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    pad_token_id: int | None = 0


@dataclass(frozen=True)
class Idefics3Config(PretrainedConfig):
    """One marker per projected patch block, with an in-vocabulary image ID."""

    model_type: str = "idefics3"
    vision_config: Idefics3VisionConfig = field(default_factory=Idefics3VisionConfig)
    text_config: Idefics3TextConfig = field(default_factory=Idefics3TextConfig)
    scale_factor: int = 2
    image_token_id: int = 127
    pad_token_id: int | None = 0
    tie_word_embeddings: bool = False
    attention_backend: str = "sdpa"
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.model_type != "idefics3":
            raise ValueError("Expected an Idefics3 configuration")
        vision, text = self.vision_config, self.text_config
        if isinstance(vision, dict):
            vision = Idefics3VisionConfig.from_dict(vision)
        if isinstance(text, dict):
            text = Idefics3TextConfig.from_dict(text)
        if not isinstance(vision, Idefics3VisionConfig) or not isinstance(text, LlamaConfig):
            raise TypeError("Expected Idefics3 vision and Llama text configurations")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Choose eager or sdpa attention")
        if (type(self.scale_factor) is not int or self.scale_factor < 1
                or (vision.image_size // vision.patch_size) % self.scale_factor):
            raise ValueError("scale_factor must divide the patch grid")
        eos = text.eos_token_id if isinstance(text.eos_token_id, list) else [text.eos_token_id]
        if (type(self.image_token_id) is not int or not 0 <= self.image_token_id < text.vocab_size
                or self.image_token_id in (text.pad_token_id, self.pad_token_id, text.bos_token_id, *eos)):
            raise ValueError("The image ID must be a distinct vocabulary token")
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < text.vocab_size
        ):
            raise ValueError("Invalid padding ID")
        object.__setattr__(self, "vision_config", vision)
        object.__setattr__(self, "text_config", replace(
            text, attention_backend=self.attention_backend, gradient_checkpointing=self.gradient_checkpointing,
            tie_word_embeddings=self.tie_word_embeddings,
        ))

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def media_ids(self):
        return (self.image_token_id,)

    @property
    def image_seq_len(self):
        side = self.vision_config.image_size
        return self.image_tokens_for_size(side, side)

    def image_tokens_for_size(self, height: int, width: int) -> int:
        """Count merged tokens from the square grid of complete convolution windows."""
        rows, columns = self.vision_config.patch_grid(height, width)
        if rows < 1 or rows != columns or rows % self.scale_factor:
            raise ValueError("Expected a square patch grid divisible by the spatial merge stride")
        return (rows // self.scale_factor) ** 2

    @classmethod
    def released(cls):
        """Geometry of HuggingFaceM4/Idefics3-8B-Llama3. Construct on meta to inspect.

        https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/config.json
        """
        text = Idefics3TextConfig(
            vocab_size=128259, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32,
            num_attention_heads=32, num_key_value_heads=8, max_position_embeddings=131072,
            rms_norm_eps=1e-5, rope_theta=500000., bos_token_id=128000, pad_token_id=128002,
            eos_token_id=[128001, 128008, 128009],
            rope_scaling=dict(rope_type="llama3", factor=8., low_freq_factor=1.,
                              high_freq_factor=4., original_max_position_embeddings=8192),
        )
        vision = Idefics3VisionConfig(
            image_size=364, patch_size=14, hidden_size=1152, intermediate_size=4304,
            num_hidden_layers=27, num_attention_heads=16,
        )
        return cls(text_config=text, vision_config=vision, image_token_id=128257, pad_token_id=128002)

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if options.get("quantization_config") or options.get("auto_map"):
            raise ValueError("Use dense Idefics3 weights without custom modeling code")
        if "transformers_version" in options or "architectures" in options:
            if not all(isinstance(options.get(k), dict) for k in ("vision_config", "text_config")):
                raise ValueError("External configurations must describe both towers")
            # The original 8B release uses the outer family tag on its
            # vision tower and stores an obsolete Auto mapping inside the
            # Llama metadata. Resolve only that known schema locally.
            vision = dict(options["vision_config"])
            if vision.get("model_type") == "idefics3":
                vision.pop("model_type")
            if vision.get("auto_map") or vision.get("quantization_config"):
                raise ValueError("Expected a dense native Idefics3 vision tower")
            text = dict(options["text_config"])
            if text.get("model_type") == "llama" and text.get("auto_map") == {
                "AutoConfig": "configuration_idefics3.Idefics3Config",
                "AutoModelForCausalLM": "modeling_idefics3.Idefics3ForVisionText2Text",
            }:
                text.pop("auto_map")
            if text.get("qk_layer_norms") or text.get("use_resampler"):
                raise ValueError("The released Llama tower uses neither QK norms nor a resampler")
            names = {f.name for f in fields(Idefics3VisionConfig)} | {"model_type"}
            options["vision_config"] = {k: v for k, v in vision.items() if k in names}
            options["text_config"] = {"pad_token_id": None, **text}
            options.setdefault("pad_token_id", text.get("pad_token_id"))
            options = {f.name: options[f.name] for f in fields(cls) if f.name in options}
        return cls(**options)

    def with_position_policy(self, policy: str):
        """Return a new immutable pair of configs. Existing caches remain bound to their own model."""
        return replace(self, vision_config=replace(self.vision_config, position_bucket_policy=policy))

    def to_transformers_dict(self):
        """Export the Transformers 4.57.3 nested Llama and vision schema."""
        text = self.text_config.to_dict()
        keys = (
            "model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act", "rms_norm_eps",
            "max_position_embeddings", "initializer_range", "rope_scaling", "rope_theta",
            "attention_bias", "attention_dropout", "mlp_bias", "tie_word_embeddings",
            "pad_token_id", "bos_token_id", "eos_token_id",
        )
        return dict(
            model_type=self.model_type, architectures=["Idefics3ForConditionalGeneration"],
            vision_config=self.vision_config.to_dict(), text_config={k: text[k] for k in keys},
            scale_factor=self.scale_factor, image_token_id=self.image_token_id,
            pad_token_id=self.pad_token_id, tie_word_embeddings=self.tie_word_embeddings,
        )
