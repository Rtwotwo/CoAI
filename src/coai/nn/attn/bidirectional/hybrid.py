"""Asymmetric masks for denoising and procedural representation learning.

PreDiff-LM, https://arxiv.org/abs/2607.25157, hybrid attention.
P-JEPA, https://arxiv.org/abs/2606.23256, section 3.2, equation 3.
A True entry always permits reading the corresponding key.
"""

import torch
from torch import Tensor, nn

from ..heads import grouped_attention


def _validate(valid: Tensor) -> None:
    if valid.ndim != 2 or valid.dtype != torch.bool or not valid.numel():
        raise ValueError("Expected boolean [batch, time] validity")


def prediff_mask(valid: Tensor, prompt_lengths: Tensor) -> Tensor:
    """Keep the prompt causal and allow each target to read all valid tokens.

    Lengths count non-padding tokens, including when left-padded. The two
    extremes recover an encoder (zero) and a decoder (all prompt). A target
    can never change prompt features even after multiple attention layers.
    """
    _validate(valid)
    if prompt_lengths.shape != valid.shape[:1] or prompt_lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("Provide an integer prompt length for each sequence")
    if prompt_lengths.device != valid.device or ((prompt_lengths < 0) | (prompt_lengths > valid.sum(1))).any():
        raise ValueError("Invalid prompt lengths for this batch")
    position = valid.long().cumsum(1)
    prompt = position <= prompt_lengths[:, None]
    causal = position[:, None, :] <= position[:, :, None]
    return ((causal | ~prompt[:, :, None]) & valid[:, None, :] & valid[:, :, None])[:, None]


def clip_causal_mask(valid: Tensor, segments: Tensor) -> Tensor:
    """Allow all and only valid keys in the current clip or an earlier clip."""
    _validate(valid)
    if segments.shape != valid.shape or segments.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer segment indices for each frame")
    if segments.device != valid.device or (segments[valid] < 0).any():
        raise ValueError("Active frames need nonnegative indices on the input device")
    previous = segments.masked_fill(~valid, -1).cummax(1).values
    if ((segments < previous) & valid).any():
        raise ValueError("Clips must be in chronological order")
    keep = (segments[:, :, None] >= segments[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    return keep[:, None]


class PreDiffAttention(nn.Module):
    """Apply PreDiff-LM visibility to projected [B, H, T, D] queries and keys.

    This layer implements the attention mechanism only. The caller supplies
    corruption and time conditioning and must refresh target KV after edits.
    """

    def __init__(self, *, backend="sdpa"):
        super().__init__()
        self.backend = backend

    def forward(self, query: Tensor, key: Tensor, value: Tensor, prompt_lengths: Tensor, *, valid=None):
        if query.ndim != 4 or key.ndim != 4 or query.size(2) != key.size(2):
            raise ValueError("Expected matching full sequence lengths")
        shape = (query.size(0), query.size(2))
        if valid is None:
            valid = torch.ones(shape, dtype=torch.bool, device=query.device)
        if valid.shape != shape or valid.device != query.device:
            raise ValueError("Validity must match the projected sequence")
        keep = prediff_mask(valid, prompt_lengths)
        empty = ~valid[:, None, :, None]
        reads = grouped_attention(query, key, value, mask=keep | empty, backend=self.backend)
        return reads.masked_fill(empty, 0)
