"""Compatibility exports for coai.nn.experts.parallel."""

from .experts.parallel import dispatch, local_experts

__all__ = [
    "dispatch", "local_experts",
]
