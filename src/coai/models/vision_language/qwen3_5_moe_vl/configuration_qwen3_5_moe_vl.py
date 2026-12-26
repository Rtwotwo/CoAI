"""Qwen3.5 MoE multimodal geometry and nested checkpoint metadata.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/configuration_qwen3_5_moe.py
"""

from dataclasses import dataclass, field

from ...language.qwen3_5_moe import Qwen3_5MoeTextConfig
from ..qwen3_5_vl.configuration_qwen3_5_vl import Qwen3_5Config, Qwen3_5VisionConfig, _tiny_text


@dataclass(frozen=True)
class Qwen3_5MoeVisionConfig(Qwen3_5VisionConfig):
    """Single-merger vision encoder shared with dense Qwen3.5."""

    model_type = "qwen3_5_moe"


def _tiny_moe_text():
    return _tiny_text(
        Qwen3_5MoeTextConfig, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32,
    )


@dataclass(frozen=True)
class Qwen3_5MoeConfig(Qwen3_5Config):
    """Combine a hybrid MoE decoder with the Qwen3.5 visual token layout.

    Construction uses a small untied decoder. The released geometry is
    available separately so parsing metadata never allocates model weights.
    """

    model_type = "qwen3_5_moe"
    text_config_class = Qwen3_5MoeTextConfig
    vision_config_class = Qwen3_5MoeVisionConfig
    architecture = "Qwen3_5MoeForConditionalGeneration"
    text_config: Qwen3_5MoeTextConfig = field(default_factory=_tiny_moe_text)
    vision_config: Qwen3_5MoeVisionConfig = field(default_factory=Qwen3_5MoeVisionConfig)

    @classmethod
    def released(cls):
        """Return the 35B-A3B geometry including the single MTP layer."""
        vision = Qwen3_5MoeVisionConfig(
            depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16,
            patch_size=16, num_position_embeddings=2304, out_hidden_size=2048,
        )
        return cls(
            text_config=Qwen3_5MoeTextConfig(eos_token_id=248044), vision_config=vision,
            image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
            vision_end_token_id=248054, mrope_section=(11, 11, 10), mtp_num_hidden_layers=1,
        )

    def to_transformers_dict(self):
        """Export the Transformers 5.5.4 routing contract without CoAI controls."""
        data = super().to_transformers_dict()
        for key in ("num_local_experts", "router_token_chunk_size", "router_score_mode"):
            data["text_config"].pop(key)
        return data
