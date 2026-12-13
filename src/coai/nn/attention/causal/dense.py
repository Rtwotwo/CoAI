"""Dense causal reads over a complete projected key history."""
# Causal self-attention reference: https://arxiv.org/abs/1706.03762

from torch import Tensor, nn

from ...functional import Backend
from ..heads import grouped_attention


class CausalAttention(nn.Module):
    """Apply bottom-right causal visibility independently of cache management.

    The optional mask intersects visibility with additional constraints.
    It can be a boolean allow-list or a floating additive logit bias. Even
    a positive bias on a future token cannot override the causal boundary.
    """

    def __init__(self, backend: Backend = "sdpa"):
        super().__init__()
        self.backend = backend

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, *, mask: Tensor | None = None,
    ) -> Tensor:
        """Read [B, Hq, Q, D] queries against [B, Hkv, K, D] keys with Q <= K."""
        if query.ndim != 4 or key.ndim != 4 or query.size(2) > key.size(2):
            raise ValueError("Causal queries must describe a suffix of the keys")
        return grouped_attention(query, key, value, mask=mask, causal=True, backend=self.backend)
