"""Causal grouped attention for many continuations of the same prefix.

Based on the shared/private decomposition in Hydragen
https://arxiv.org/abs/2402.05099
and the associative attention merge in FlashInfer
https://flashinfer.ai/2024/02/02/cascade-inference.html

This PyTorch implementation exposes the reduction, including empty tiles,
for numerical comparison and gradient tests. No fused kernel is required.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
import math

import torch
from torch import Tensor

from ...branch_pages import PageHistory
from ...page_metadata import profile_attention


_DECODE_BACKEND = ContextVar("coai_shared_decode_backend", default="torch")


@contextmanager
def shared_decode_backend(name: str):
    """Select the one-token shared attention implementation in this context.

    Use "cuda" for the inference-only split-KV path. Longer continuations
    keep the tiled PyTorch path. Context-local state avoids changing model
    configurations, cache identities or unrelated concurrent requests.
    """
    if name not in ("torch", "cuda"):
        raise ValueError("Use torch or cuda for single-token shared attention")
    token = _DECODE_BACKEND.set(name)
    try:
        yield
    finally:
        _DECODE_BACKEND.reset(token)


def _private_tile(private, name, start, stop, batch, branches):
    """Left-align query origins by gathering previous keys at negative offsets.

    Every saved tensor has shape [1, kv_heads, retained, head_dim]. A
    short request may have no entry in a tile. Only the current tile is
    padded, so unrelated long histories do not inflate every allocation.
    """
    pieces = []
    width = stop - start
    for layer in private:
        x = layer[name]
        length = x.size(2)
        piece = x[:, :, max(0, length + start):max(0, length + stop)]
        if piece.size(2) < width:
            piece = torch.nn.functional.pad(piece, (0, 0, width - piece.size(2), 0))
        pieces.append(piece)
    packed = torch.cat(pieces, 0) if len(pieces) > 1 else pieces[0]
    return packed.unflatten(0, (batch, branches)).transpose(1, 2)


@profile_attention
def shared_prefix_attention(
    query: Tensor, key: Tensor, value: Tensor, prefix_key: Tensor, prefix_value: Tensor,
    *, prefix_mask: Tensor, suffix_mask: Tensor, tile_size: int = 128,
    scale: float | None = None, softcap: float | None = None, window: int | None = None,
    window_prefix: bool = False, private: tuple[dict[str, Tensor], ...] | PageHistory | None = None,
) -> Tensor:
    """Attend to read-only shared history and a private causal suffix.

    Args:
        query: Rotated queries [batch, branches, heads, time, width].
        key: Rotated private keys [batch, branches, kv_heads, time, width].
        value: Private values with the same geometry as key.
        prefix_key: Rotated history [batch, kv_heads, history, width].
        prefix_value: Cached values with the same geometry as prefix_key.
        prefix_mask: Valid keys in the shared context [batch, history].
        suffix_mask: Valid private keys [batch, branches, time].
        tile_size: Maximum queries and keys per branch in a score tile.
        scale: Optional query multiplier. Defaults to inverse square root of width.
        softcap: Optional Gemma 2 tanh cap applied before masking either partition.
        window: Optional number of visible private answer keys, including self.
        window_prefix: Extend the window to physical prompt positions as in
            Gemma 3 local attention. PaliGemma 2 keeps the prefix global.
            https://arxiv.org/abs/2503.19786
        private: Optional PageHistory or previous K/V dictionaries in flattened
            batch-major, branch-minor order. Each holds a contiguous valid
            history, with local eviction already applied. Only the current
            query chunk is projected. See the hierarchical KV reduction at
            https://flashinfer.ai/2024/02/02/cascade-inference.html

    Returns:
        A tensor with the shape of query and dtype of value. Both masks are boolean
        key masks. Rows without a single visible key return zeros.

    Each prompt and KV head is one independent matrix product. Folding
    candidate and grouped query axes into the row count lets a prefix tile
    serve every candidate without copying its keys or values. The suffix
    stays private and costs quadratic work in the continuation length.
    """
    if query.ndim != 5 or key.ndim != 5 or prefix_key.ndim != 4 or not query.numel():
        raise ValueError("Expected nonempty five-axis branches and a four-axis prefix")
    batch, branches, heads, time, width = query.shape
    kv, history = key.size(2), prefix_key.size(2)
    if (not kv or heads % kv or key.shape != (batch, branches, kv, time, width)
            or key.shape != value.shape or prefix_key.shape != (batch, kv, history, width)
            or prefix_key.shape != prefix_value.shape):
        raise ValueError("Inconsistent shared attention head geometry")
    # RoPE can promote Q and K without changing V. Keep FP32 accumulation
    # for these mixed projections and reject a changed cache precision.
    mixed = query.dtype == torch.float32 and value.dtype in (torch.float16, torch.bfloat16)
    if (not query.is_floating_point() or key.dtype != query.dtype or prefix_key.dtype != key.dtype
            or prefix_value.dtype != value.dtype or (value.dtype != query.dtype and not mixed)
            or any(x.device != query.device for x in (key, value, prefix_key, prefix_value))):
        raise ValueError("Use matching floating projections and cache dtypes on one device")
    if (prefix_mask.shape != (batch, history) or suffix_mask.shape != (batch, branches, time)
            or any(x.dtype != torch.bool or x.device != query.device for x in (prefix_mask, suffix_mask))):
        raise ValueError("Boolean key masks must match the prefix and suffix layouts")
    if type(tile_size) is not int or tile_size <= 0:
        raise ValueError("tile_size must be a positive integer")

    scale = width ** -0.5 if scale is None else scale
    if not 0 < scale < math.inf or (softcap is not None and not 0 < softcap < math.inf):
        raise ValueError("Shared attention scales and caps must be positive and finite")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("Shared attention window must be a positive integer")

    longest = shortest = 0
    lengths = []
    paged = isinstance(private, PageHistory)
    if paged:
        lengths = private.validate(key, value, batch * branches)
        longest, shortest = max(lengths), min(lengths)
    elif private is not None:
        if len(private) != batch * branches:
            raise ValueError("Expected one private history per branch")
        for layer in private:
            k, v = layer.get("key"), layer.get("value")
            if (not isinstance(k, Tensor) or not isinstance(v, Tensor) or k.ndim != 4
                    or k.shape != (1, kv, k.size(2), width) or k.shape != v.shape
                    or k.device != query.device or v.device != query.device
                    or k.dtype != key.dtype or v.dtype != value.dtype):
                raise ValueError("Private cache projections must match their layer")
            lengths.append(k.size(2))
        longest, shortest = max(lengths), min(lengths)

    if time == 1 and _DECODE_BACKEND.get() == "cuda":
        from ....ops.attn.shared_decode import _decode

        return _decode(query, key, value, prefix_key, prefix_value, prefix_mask, suffix_mask,
                       private, lengths, scale, softcap, window, window_prefix)
    if private is not None:
        if paged:
            table = private.table()
            retained = table[:, 1].long().reshape(batch, branches)
        else:
            retained = torch.tensor(lengths, device=query.device).reshape(batch, branches)

    def cap(scores):
        # Gemma 2 applies the nonlinearity to finite scores before masking.
        # https://arxiv.org/abs/2408.00118
        return scores if softcap is None else torch.tanh(scores / softcap) * softcap

    groups = heads // kv
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    floor = torch.finfo(dtype).min
    with torch.autocast(device_type=query.device.type, enabled=False):
        # Limit both score axes. A long private answer must not allocate
        # a dense time-by-time causal mask before processing shared KV.
        outputs = []
        private_k = key.transpose(1, 2)
        private_v = value.transpose(1, 2)
        for begin in range(0, time, tile_size):
            end = min(begin + tile_size, time)
            rows = end - begin
            positions = torch.arange(begin, end, device=query.device)
            q = query[..., begin:end, :].unflatten(2, (kv, groups))
            q = q.transpose(1, 2).flatten(3, 4).to(dtype) * scale
            # The finite initial max gives zero weights for fully masked
            # tiles without ever taking exp(-inf - -inf).
            maximum = q.new_full((*q.shape[:-1], 1), floor)
            mass = torch.zeros_like(maximum)
            total = torch.zeros_like(q)
            # Previous private keys occupy negative columns, ending at
            # -1 in every row. New causal keys start at zero. Split the two
            # ranges so the current chunk never has to be copied into a
            # padded history buffer before reduction.
            lower = -longest if window is None else max(-longest, begin + 1 - window)
            for start in chain(range(lower, 0, tile_size), range(max(0, lower), end, tile_size)):
                stop = min(start + tile_size, 0 if start < 0 else end)
                columns = torch.arange(start, stop, device=query.device)
                if start < 0:
                    if paged:
                        keys, values = private.tile(table, columns, batch, branches)
                    else:
                        keys = _private_tile(private, "key", start, stop, batch, branches)
                        values = _private_tile(private, "value", start, stop, batch, branches)
                    valid_keys = columns >= -retained[..., None]
                else:
                    keys = private_k[..., start:stop, :]
                    values = private_v[..., start:stop, :]
                    valid_keys = suffix_mask[..., start:stop]
                visible = columns <= positions[:, None]
                if window is not None:
                    visible &= columns >= positions[:, None] + 1 - window
                allowed = visible & valid_keys[:, None, :, None, None, :]
                scores = cap(q @ keys.to(dtype).transpose(-1, -2))
                scores = scores.unflatten(-2, (groups, rows))
                scores = scores.masked_fill(~allowed, -torch.inf).flatten(3, 4)
                updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                correction = (maximum - updated).exp()
                weights = (scores - updated).exp()
                mass = mass * correction + weights.sum(-1, keepdim=True)
                total = total * correction + weights @ values.to(dtype)
                maximum = updated

            # Fold the branch axis into the query dimension only for the
            # read-only prefix. No prompt keys are repeated across siblings.
            q = q.flatten(2, 3)
            maximum = maximum.flatten(2, 3)
            mass = mass.flatten(2, 3)
            total = total.flatten(2, 3)
            first = 0
            if window_prefix and window is not None:
                # A prompt key is older by the number of *real* private
                # tokens in this row, independent of the bucket width.
                first = max(0, history + shortest + begin + 1 - window)
                row = positions.repeat(branches * groups)
                oldest = history + row[:, None] + 1 - window
                if private is not None:
                    elapsed = retained.repeat_interleave(groups * rows, dim=1)
                    oldest = oldest + elapsed[:, None, :, None]
            for start in range(first, history, tile_size):
                span = slice(start, start + tile_size)
                keys = prefix_key[:, :, span].to(dtype)
                scores = cap(q @ keys.transpose(-1, -2))
                scores = scores.masked_fill(~prefix_mask[:, None, None, span], -torch.inf)
                if window_prefix and window is not None:
                    columns = torch.arange(start, start + keys.size(2), device=query.device)
                    scores = scores.masked_fill(columns < oldest, -torch.inf)
                updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                correction = (maximum - updated).exp()
                weights = (scores - updated).exp()
                mass = mass * correction + weights.sum(-1, keepdim=True)
                total = total * correction + weights @ prefix_value[:, :, span].to(dtype)
                maximum = updated

            # Every nonempty softmax has mass >= 1 after max subtraction.
            result = (total / mass.clamp_min(1.)).unflatten(2, (branches, groups, rows))
            outputs.append(result.transpose(1, 2).flatten(2, 3).to(value.dtype))
        return torch.cat(outputs, -2) if len(outputs) > 1 else outputs[0]
