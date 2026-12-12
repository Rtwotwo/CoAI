"""Position-only visibility rules shared by packed and prefix attention."""

import torch
from torch import Tensor


def causal_mask(queries: int, keys: int, device: torch.device | str) -> Tensor:
    """Return the lower-right triangle for Q new queries over K total keys.

    When appending two tokens to a three-token history, the first query
    reads four keys and the second reads five. A top-left triangle would
    incorrectly hide the entire history from both queries.
    """
    if not 0 < queries <= keys:
        raise ValueError("Expected a nonempty query suffix of the key sequence")
    columns = torch.arange(keys, device=device)
    return columns[None, :] <= columns[-queries:, None]


def _validity(valid: Tensor | None, batch: int, keys: int, queries: int) -> Tensor | None:
    """Mask padding on both axes so invalid queries cannot produce a residual."""
    if valid is None:
        return None
    if valid.dtype != torch.bool or valid.shape != (batch, keys):
        raise ValueError("Expected boolean validity with shape [batch, keys]")
    return valid[:, None, -queries:, None] & valid[:, None, None, :]


def packed_causal_mask(
    segments: Tensor, queries: int | None = None, *, valid: Tensor | None = None,
) -> Tensor:
    """Allow reads only within a contiguous document, excluding negative IDs.

    Segment labels can be reused after another document. Counting boundaries
    instead of comparing raw labels prevents leakage between disjoint runs.
    Query rows describe the final Q tokens of the supplied segment history.
    """
    if segments.ndim != 2 or not segments.numel() or segments.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected nonempty integer segment labels [batch, keys]")
    batch, keys = segments.shape
    queries = keys if queries is None else queries
    causal = causal_mask(queries, keys, segments.device)
    active = segments.ge(0)
    paired = _validity(valid, batch, keys, queries)
    if valid is not None:
        active = active & valid
    boundaries = torch.ones_like(active)
    boundaries[:, 1:] = (segments[:, 1:] != segments[:, :-1]) | ~active[:, :-1]
    runs = boundaries.long().cumsum(-1)
    same = runs[:, -queries:, None] == runs[:, None, :]
    visible = same & causal & active[:, None, :] & active[:, -queries:, None]
    return visible[:, None] if paired is None else visible[:, None] & paired


def prefix_lm_mask(
    prefix_lengths: Tensor, keys: int, queries: int | None = None, *, valid: Tensor | None = None,
) -> Tensor:
    """Expose a bidirectional prefix followed by strictly autoregressive targets.

    Lengths count physical positions from index zero. Supply the full prefix
    in a single prefill before decoding any suffix from a cached model.
    """
    if prefix_lengths.ndim != 1 or not prefix_lengths.numel() or prefix_lengths.dtype not in (
        torch.int32, torch.int64,
    ):
        raise ValueError("Expected one integer prefix length per example")
    if ((prefix_lengths < 0) | (prefix_lengths > keys)).any():
        raise ValueError("Prefix lies outside the key history")
    queries = keys if queries is None else queries
    causal = causal_mask(queries, keys, prefix_lengths.device)
    positions = torch.arange(keys, device=prefix_lengths.device)
    prefix = positions[None, :] < prefix_lengths[:, None]
    visible = (causal[None] | prefix[:, None, :])[:, None]
    paired = _validity(valid, prefix_lengths.numel(), keys, queries)
    return visible if paired is None else visible & paired
