"""Prefix language modeling with distinct context and continuation visibility."""
# UniLM reference: https://arxiv.org/abs/1905.03197

from torch import Tensor, nn

from ...functional import Backend
from ..heads import grouped_attention
from ....masking_utils import prefix_lm_mask


class PrefixLMAttention(nn.Module):
    """Let prefix tokens communicate both ways while reserving causal target reads."""

    def __init__(self, backend: Backend = "sdpa"):
        super().__init__()
        self.backend = backend

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, prefix_lengths: Tensor, *,
        valid: Tensor | None = None,
    ) -> Tensor:
        """Apply one prefix boundary per example to full or right-aligned queries."""
        if prefix_lengths.shape != (key.size(0),):
            raise ValueError("Each batch row needs one prefix boundary")
        mask = prefix_lm_mask(prefix_lengths, key.size(2), query.size(2), valid=valid)
        return grouped_attention(query, key, value, mask=mask, backend=self.backend)
