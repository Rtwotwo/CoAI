"""Attention implementations and numerical checks.

Modules
-------
attention
    Causal grouped attention over contiguous, CSR-selected or paged keys.
delta
    CUDA recurrent inference for scalar and channel-wise gated delta rules.
mla
    Native online attention over a normalized latent and a shared position key.
paged_extend
    Causal GQA over a pinned, read-only prefix and an uncommitted suffix.
paged_scatter
    Scatter all layers of a right-padded prefill into a paged KV arena.
paged_step
    Read single-token GQA from paged KV histories with optional shared prefixes.
shared_decode
    Launch split-KV attention for single-token shared-prompt decoding.
"""

from .attention import BlockLayout, decode_splits, grouped_causal_attention, paged_causal_attention
from .delta import cuda_delta_scan
from .mla import cuda_mla_read
from .paged_scatter import scatter_prompt_pages
from .paged_extend import PagedExtend
