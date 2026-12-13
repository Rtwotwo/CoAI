"""Isolated causal attention over multiple documents in a physical sequence."""
# Transformer reference: https://arxiv.org/abs/1706.03762

from torch import Tensor, nn

from ...functional import Backend
from ..heads import grouped_attention
from ....masking_utils import packed_causal_mask


class PackedCausalAttention(nn.Module):
    """Block all cross-document reads without padding documents to equal lengths."""

    def __init__(self, backend: Backend = "sdpa"):
        super().__init__()
        self.backend = backend

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, segments: Tensor, *,
        valid: Tensor | None = None,
    ) -> Tensor:
        """Return zero updates for padding, including fully padded query rows."""
        if segments.shape != (key.size(0), key.size(2)):
            raise ValueError("Segment labels must cover every key")
        mask = packed_causal_mask(segments, query.size(2), valid=valid)
        return grouped_attention(query, key, value, mask=mask, backend=self.backend)
