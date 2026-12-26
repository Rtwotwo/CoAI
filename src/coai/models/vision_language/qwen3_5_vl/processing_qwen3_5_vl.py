"""Prepare pretokenized text, CHW images and timestamped video tubelets.

The Qwen3.5 vision encoder uses the same spatial packing as Qwen3-VL.
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
"""

import torch

from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor, Video
from .configuration_qwen3_5_vl import Qwen3_5Config


def modality_ids(config, input_ids, valid):
    """Tag merged patches only. Delimiters and timestamps remain text."""
    kinds = (input_ids == config.image_token_id).long() + 2 * (input_ids == config.video_token_id).long()
    return kinds.masked_fill(~valid, 0)


class Qwen3_5Processor(Qwen3VLProcessor):
    """Pack already normalized tensors without resizing or downloading a tokenizer.

    Each row can mix token lists, images and Video objects. Each video has
    one optional timestamp token list per temporal patch. Supply answers
    separately for completion-only training. For Transformers interchange,
    request explicit mm_token_type_ids. CoAI can infer them from token IDs.
    """

    def __init__(self, config: Qwen3_5Config):
        if not isinstance(config, Qwen3_5Config):
            raise TypeError("Expected a multimodal Qwen3.5 configuration")
        super().__init__(config)

    def __call__(self, rows, *, answers=None, device=None, return_mm_token_type_ids=False):
        result = super().__call__(rows, answers=answers, device=device)
        if return_mm_token_type_ids:
            result["mm_token_type_ids"] = modality_ids(
                self.config, result["input_ids"], result["attention_mask"],
            )
        return result


__all__ = ["Qwen3_5Processor", "Video"]
