"""Geometry of the two recurrent stacks and the independent Penguin encoder.

https://huggingface.co/TierFlow/LoopVL/blob/main/config.json
https://github.com/Tier-Flow/LoopVL/tree/main/runtime
"""

from dataclasses import dataclass, field, fields
import math

from ....configuration_utils import PretrainedConfig
from ...language.hrm_text import HrmTextConfig
from ...language.qwen3 import Qwen3Config


@dataclass(frozen=True)
class LoopVLVisionConfig:
    """A variable-resolution Penguin vision transformer with independent head width."""

    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    patch_size: int = 4
    num_channels: int = 3
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (
            self.hidden_size, self.intermediate_size, self.num_hidden_layers, self.num_attention_heads,
            self.num_key_value_heads, self.head_dim, self.patch_size, self.num_channels,
        )):
            raise ValueError("Expected positive Penguin dimensions")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Invalid visual head ratio or rotary width")
        if not 0 < self.rms_norm_eps < math.inf or not 1 < self.rope_theta < math.inf:
            raise ValueError("Invalid visual RMS or RoPE settings")

    def geometry(self):
        return Qwen3Config(
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers, num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads, head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps, rope_theta=self.rope_theta,
        )


@dataclass(frozen=True)
class LoopVLConfig(PretrainedConfig):
    """Use CoAI IDs for the image slots and keep the output vocabulary text-only."""

    model_type = "loopvl"
    text_config: HrmTextConfig = field(default_factory=HrmTextConfig)
    vision_config: LoopVLVisionConfig = field(default_factory=LoopVLVisionConfig)
    gate_dim: int = 16
    anchor_max_scale: float = 0.5
    anchor_raw_init: float = -2.
    freeze_vision: bool = True
    round_rotary_to_bfloat16: bool = False

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            object.__setattr__(self, "text_config", HrmTextConfig.from_dict(self.text_config))
        if isinstance(self.vision_config, dict):
            object.__setattr__(self, "vision_config", LoopVLVisionConfig(**self.vision_config))
        if not isinstance(self.text_config, HrmTextConfig) or not isinstance(self.vision_config, LoopVLVisionConfig):
            raise TypeError("Expected HRM-Text and Penguin vision geometries")
        if not self.text_config.prefix_lm:
            raise ValueError("LoopVL requires a bidirectional prefix")
        if type(self.gate_dim) is not int or self.gate_dim < 1:
            raise ValueError("Expected a positive visual gate dimension")
        if not math.isfinite(self.anchor_raw_init) or not 0 < self.anchor_max_scale < math.inf:
            raise ValueError("Invalid visual anchor bounds")
        if type(self.freeze_vision) is not bool or type(self.round_rotary_to_bfloat16) is not bool:
            raise TypeError("Expected boolean vision and rotary switches")

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def image_token_id(self):
        return self.vocab_size

    @property
    def media_ids(self):
        return (self.image_token_id,)

    @classmethod
    def released(cls):
        """Return the 1B preset. Use a meta device for offline shape inspection."""
        from dataclasses import replace
        # LoopVL omits the text-only L_bp_cycles setting. Keep the full
        # training graph unless the caller selects a backward-call window.
        language = replace(HrmTextConfig.released(), max_position_embeddings=8192, L_bp_cycles=None,
                           rope_parameters=dict(rope_type="yarn", factor=2, beta_fast=32, beta_slow=1,
                                                rope_theta=10000, original_max_position_embeddings=4096))
        return cls(
            text_config=language, gate_dim=256, round_rotary_to_bfloat16=True,
            vision_config=LoopVLVisionConfig(
                hidden_size=1024, intermediate_size=3072, num_hidden_layers=28, num_attention_heads=16,
                num_key_value_heads=8, head_dim=128, patch_size=14,
            ),
        )

    @classmethod
    def from_dict(cls, values):
        if "loopvl_config" not in values:
            return super().from_dict(values)
        if values.get("model_type", cls.model_type) != cls.model_type or values.get("format_version") not in (1, 2):
            raise ValueError("Unknown external LoopVL checkpoint format")
        if values.get("quantization_config"):
            raise ValueError("Only floating-point LoopVL archives are supported")
        settings = values["loopvl_config"]["recurrent_visual"]
        if (settings["rope_mode"] != "hybrid_2d" or not settings["use_visual_anchor"]
                or not settings["use_visual_gate"]):
            raise ValueError("Expected hybrid RoPE, visual gate and anchor")
        vision = values["vision_config"]
        if vision["model_type"] != "penguinvl_vision_encoder" or vision.get("attention_bias", False):
            raise ValueError("Expected a bias-free Penguin encoder")
        # The runtime applies the language overrides after loading the text
        # checkpoint. These RoPE settings do not affect tensor shapes.
        language = values["loopvl_config"].get("language", {})
        overrides = {name: language[name] for name in ("max_position_embeddings", "rope_theta", "rope_parameters")
                     if language.get(name) is not None}
        text = HrmTextConfig.from_dict({**values["text_config"], **overrides})
        for key in ("num_attention_heads", "hidden_size", "head_dim", "H_cycles", "L_cycles"):
            if key in language and language[key] != getattr(text, key):
                raise ValueError(f"Inconsistent LoopVL language setting {key}")
        return cls(
            text_config=text, vision_config=LoopVLVisionConfig(**{
                key.name: vision[key.name] for key in fields(LoopVLVisionConfig)
            }),
            gate_dim=settings["gate_dim"], anchor_raw_init=settings["anchor_raw_init"],
            anchor_max_scale=settings["anchor_max_scale"], round_rotary_to_bfloat16=True,
        )
