"""Compatibility exports for causal scans."""

from ..attn.linear.scans import affine_scan, linear_attention

__all__ = ["affine_scan", "linear_attention"]
