"""Compatibility exports for the shared multimodal processing functions."""

from ...generation.prefill_inputs import PREFILL_FAMILIES, collate_prompts, encode_prompts

__all__ = ["PREFILL_FAMILIES", "collate_prompts", "encode_prompts"]
