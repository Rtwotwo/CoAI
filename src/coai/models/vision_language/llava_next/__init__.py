"""LLaVA-NeXT 1.6

Vicuna decodes text from a global CLIP view and unpadded high-resolution tiles with learned row separators.

https://llava-vl.github.io/blog/2024-01-30-llava-next/
https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf
https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf
"""

from .configuration_llava_next import LlavaNextConfig
from .modeling_llava_next import LlavaNextForConditionalGeneration, LlavaNextModel
from .processing_llava_next import LlavaNextProcessor

__all__ = ["LlavaNextConfig", "LlavaNextModel", "LlavaNextForConditionalGeneration", "LlavaNextProcessor"]
