"""Compatibility exports for the original decoder module."""

from ..models.language.coai import CausalLM, DecoderBlock, DecoderConfig, Mixer, build_attention

__all__ = ["CausalLM", "DecoderBlock", "DecoderConfig", "Mixer", "build_attention"]
