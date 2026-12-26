"""Qwen3.5 MoE multimodal geometry and nested checkpoint metadata.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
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
    def released(cls, size: str = "35b-a3b"):
        """Construct official geometry without allocating expert weights.

        The visual encoder is shared across sizes. Its output projection
        tracks the language width. Only value heads scale in the linear
        attention blocks. Full attention retains two key/value heads.
        """
        # Width, depth, full query heads, linear value heads, expert width,
        # routed expert count and top-k in the official nested text configs.
        dimensions = {
            "35b-a3b": (2048, 40, 16, 32, 512, 256, 8),
            "122b-a10b": (3072, 48, 32, 64, 1024, 256, 8),
            "397b-a17b": (4096, 60, 32, 64, 1024, 512, 10),
        }
        if not isinstance(size, str) or size.lower() not in dimensions:
            raise ValueError("Choose a Qwen3.5 MoE size of 35b-a3b, 122b-a10b or 397b-a17b")
        width, depth, heads, values, intermediate, experts, active = dimensions[size.lower()]
        text = Qwen3_5MoeTextConfig(
            hidden_size=width, num_hidden_layers=depth, num_attention_heads=heads,
            linear_num_value_heads=values, moe_intermediate_size=intermediate,
            shared_expert_intermediate_size=intermediate, num_experts=experts,
            num_experts_per_tok=active, eos_token_id=248044,
        )
        vision = Qwen3_5MoeVisionConfig(
            depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16,
            patch_size=16, num_position_embeddings=2304, out_hidden_size=width,
        )
        return cls(
            text_config=text, vision_config=vision,
            image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
            vision_end_token_id=248054, mrope_section=(11, 11, 10), mtp_num_hidden_layers=1,
        )

    def to_transformers_dict(self):
        """Export the Transformers 5.5.4 routing contract without CoAI controls."""
        data = super().to_transformers_dict()
        for key in ("num_local_experts", "router_token_chunk_size", "router_score_mode"):
            data["text_config"].pop(key)
        return data
