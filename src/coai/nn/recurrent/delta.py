"""Legacy import path for delta-rule attention."""

from ..attention.linear.delta_rule import DeltaAttention, chunk_delta_scan, delta_scan

__all__ = ["DeltaAttention", "chunk_delta_scan", "delta_scan"]
