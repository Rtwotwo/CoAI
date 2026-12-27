"""Bound the causal mask workspace of a padded or cached SDPA prefill.

Reference for PyTorch boolean visibility and rectangular causal alignment
https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/functional.py
https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.bias.causal_lower_right.html

The last query corresponds to the last key. This is the lower-right
alignment used by suffix decoding. A single square triangular mask
cannot represent the absolute position of every chunk in isolation.
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def tiled_causal_attention(
    query: Tensor, key: Tensor, value: Tensor, *, tile_size: int,
    key_mask: Tensor | None = None, scale: float | None = None, dropout_p: float = 0.,
) -> Tensor:
    """Attend to visible prefix keys with bounded query tiles.

    Args:
        query: Rotated query heads [batch, query_heads, suffix, width].
        key: Rotated keys [batch, kv_heads, history + suffix, width].
        value: Value heads with the same geometry and dtype as the keys.
        tile_size: Positive maximum number of queries in an explicit mask.
        key_mask: Optional boolean key validity [batch, history + suffix].
            True denotes an accessible key. Query padding is left to the
            caller, matching the key-only contract of the Llama decoder.
        scale: Explicit attention scale or the SDPA inverse square root.
        dropout_p: Attention dropout probability. Pass zero for evaluation.

    Returns:
        Head outputs in query order, with a zero vector for each row
        lacking visible keys. No KV tensors are updated in place.

    Inference constructs at most B * tile_size * key_length mask entries
    per call. During training autograd may retain masks for backward.
    Chunking has no effect on the number of persistent KV entries.
    """
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError("Expected a positive query tile size")
    if not 0 <= dropout_p < 1 or (scale is not None and not 0 < scale < math.inf):
        raise ValueError("Invalid attention scale or dropout")
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected query and matching key/value head tensors")
    batch, heads, rows, width = query.shape
    kv_heads, columns = key.shape[1:3]
    if (not query.numel() or not key.numel() or rows > columns or batch != key.size(0)
            or width != key.size(-1) or heads % kv_heads != 0):
        raise ValueError("Incompatible suffix length or GQA head geometry")
    if (not query.is_floating_point() or any(
        x.dtype != query.dtype or x.device != query.device for x in (key, value)
    )):
        raise ValueError("All projections must share a floating dtype and device")
    if key_mask is not None and (
        key_mask.shape != (batch, columns) or key_mask.dtype != torch.bool or key_mask.device != query.device
    ):
        raise ValueError("Expected boolean key validity for the full history")

    # Expand the grouped projections once outside the loop. The caller
    # keeps the original, grouped tensors in the decoder snapshot.
    groups = heads // kv_heads
    if groups != 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    offset = columns - rows
    # PyTorch 2.2 lacks the public lower-right bias. Newer CUDA releases
    # can lower it to Flash or efficient attention without a dense mask.
    # Retain explicit comparisons for autograd and older installations.
    # https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py
    lower_right = None
    if key_mask is None and query.is_cuda and not torch.is_grad_enabled() and (offset or tile_size < rows):
        try:
            from torch.nn.attention.bias import causal_lower_right as lower_right
        except ImportError:
            pass
    positions = None
    chunks = []
    for start in range(0, rows, tile_size):
        end = min(rows, start + tile_size)
        stop = offset + end
        # Skip all future columns. The causal comparison uses physical
        # history offsets even when padding leaves holes in the RoPE IDs.
        count = end - start
        # A one-row tile ends at the last retained key. A square tile
        # starts at physical slot zero. No other case can use a bare
        # upper-left triangle when a prefix has already been consumed.
        square = key_mask is None and count == stop
        allowed = None
        if key_mask is None and count > 1 and not square and lower_right is not None:
            allowed = lower_right(count, stop)
        elif key_mask is not None or (count > 1 and not square):
            if positions is None:
                positions = torch.arange(columns, device=query.device)
            allowed = positions[:stop] <= positions[offset + start:stop, None]
            allowed = allowed[None, None]
            if key_mask is not None:
                allowed = allowed & key_mask[:, None, None, :stop]
                # Older SDPA implementations can return NaNs for empty rows.
                # Give each such row one temporary key and clear its output.
                active = allowed.any(-1, keepdim=True)
                allowed[..., :1] |= ~active
        mixed = F.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, :stop], value[:, :, :stop],
            attn_mask=allowed, is_causal=square, dropout_p=dropout_p, scale=scale,
        )
        if key_mask is not None:
            mixed = mixed.masked_fill(~active, 0.)
        chunks.append(mixed)
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
