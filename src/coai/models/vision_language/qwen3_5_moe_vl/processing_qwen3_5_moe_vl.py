"""Pack normalized image and video tensors using the Qwen3.5 prompt layout.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
"""

from ..qwen3_5_vl.processing_qwen3_5_vl import Qwen3_5Processor, Video
from .configuration_qwen3_5_moe_vl import Qwen3_5MoeConfig


class Qwen3_5MoeProcessor(Qwen3_5Processor):
    """Left-pad mixed prompts and optionally label only supplied answers."""

    def __init__(self, config: Qwen3_5MoeConfig):
        if not isinstance(config, Qwen3_5MoeConfig):
            raise TypeError("Expected a multimodal Qwen3.5 MoE configuration")
        super().__init__(config)


__all__ = ["Qwen3_5MoeProcessor", "Video"]
