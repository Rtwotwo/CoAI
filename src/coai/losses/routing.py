"""Memory-bounded top-k load balancing for token-choice mixture-of-experts layers.

References
----------
Fedus et al., Switch Transformers, equations 4-6, https://arxiv.org/abs/2101.03961
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mixtral/modeling_mixtral.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
https://github.com/huggingface/transformers/blob/cf82933a315976907510084fbd937499f5341c7a/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py

Combine counts and probability mass across all layers before forming the
objective. The compact path pools layers for fewer kernel launches. An
optional tile size trades recomputation for a smaller saved-activation set.
The caller owns the original scores and their gradients.
"""

from collections.abc import Sequence

import torch
from torch import Tensor


def _probabilities(scores: Tensor, valid: Tensor | None) -> Tensor:
    """Produce zero mass for padding, even if padded scores are nonfinite."""
    if valid is not None:
        scores = scores.masked_fill(~valid[:, None], 0)
    dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    probabilities = scores.softmax(-1, dtype=dtype)
    if valid is not None:
        probabilities = probabilities.masked_fill(~valid[:, None], 0)
    return probabilities


class _LayerStatistics(torch.autograd.Function):
    """Return the probability sum and integer assignment count for one layer.

    A single autograd node owns all the tiles of a layer. Otherwise each
    SliceBackward could allocate a full [rows, experts] buffer per tile.
    Counts are discrete, with the usual piecewise-constant top-k convention.
    """

    @staticmethod
    def forward(ctx, scores, valid, indices, top_k, tile):
        ctx.save_for_backward(scores, valid)
        ctx.tile = tile
        rows, experts = scores.shape
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        mass = scores.new_zeros(experts, dtype=dtype)
        counts = scores.new_zeros(experts, dtype=torch.int64)
        unit = counts.new_ones(1)
        for start in range(0, rows, tile):
            span = slice(start, start + tile)
            keep = None if valid is None else valid[span]
            probs = _probabilities(scores[span], keep)
            mass.add_(probs.sum(0))
            chosen = probs.topk(top_k, dim=-1).indices if indices is None else indices[span]
            ids = chosen.reshape(-1).long()
            if keep is None:
                increments = unit.expand_as(ids)
            else:
                increments = keep.to(torch.int64).repeat_interleave(top_k)
            counts.scatter_add_(0, ids, increments)
            del probs, chosen, ids, increments
        ctx.mark_non_differentiable(counts)
        return mass, counts

    @staticmethod
    def backward(ctx, grad_mass, grad_counts):
        scores, valid = ctx.saved_tensors
        gradient = torch.empty_like(scores)
        for start in range(0, scores.shape[0], ctx.tile):
            span = slice(start, start + ctx.tile)
            keep = None if valid is None else valid[span]
            probs = _probabilities(scores[span], keep)
            # Contract the softmax Jacobian against a common per-expert
            # adjoint. Keeping these operations differentiable also supports
            # Hessian-vector products away from assignment boundaries.
            expected = (probs * grad_mass).sum(-1, keepdim=True)
            gradient[span] = probs * (grad_mass - expected)
            del probs, expected
        return gradient, None, None, None, None


def router_load_balancing_loss(
    router_logits: Sequence[Tensor] | Tensor,
    top_k: int,
    attention_mask: Tensor | None = None,
    *,
    expert_indices: Sequence[Tensor] | Tensor | None = None,
    normalize_top_k: bool = False,
    token_chunk_size: int | None = None,
) -> Tensor:
    """Compute the joint Switch-style auxiliary objective over routed layers.

    Let N be the total number of valid rows across layers, E the number of
    experts, C the integer top-k counts and P the sum of full softmax vectors.
    The loss is E times the dot product of C/N and P/N. In particular, a
    balanced router has loss k. Dividing by k gives the mean-per-slot convention.

    Args:
        router_logits: One floating [rows, E] score matrix or a nonempty
            sequence of matrices. Every score vector receives one softmax.
            FP16 and BF16 inputs accumulate in FP32. FP64 remains FP64.
        top_k: Positive number of assignments per row, at most E.
        attention_mask: Optional shared [batch, length] or [rows] validity
            mask. Nonzero rows participate. Padded gradients are exactly zero.
            At least one token must participate. Checking this for a CUDA mask
            requires one scalar synchronization.
        expert_indices: Optional recorded [rows, top_k] integer IDs per
            layer in [0, E). Useful when a dispatch policy breaks ties or
            chooses different experts. The probability term still uses all E.
            Checking recorded IDs synchronizes a CUDA device once per call.
        normalize_top_k: Divide by the number of slots for GPT-OSS diagnostics.
        token_chunk_size: By default, pool the layers and keep the native
            softmax backward. A positive size limits rows per softmax tile
            and recomputes the probabilities during backward. The limit
            excludes resident scores and returned gradients.

    Returns:
        A scalar in the accumulation dtype. Apply the training coefficient
        once outside this function. The reduction is local to one device.
    """
    layers = (router_logits,) if isinstance(router_logits, Tensor) else tuple(router_logits)
    if not layers:
        raise ValueError("No sparse routing statistics were requested")
    if token_chunk_size is not None and (type(token_chunk_size) is not int or token_chunk_size < 1):
        raise ValueError("token_chunk_size must be a positive integer")
    if type(normalize_top_k) is not bool:
        raise ValueError("normalize_top_k must be a boolean")
    first = layers[0]
    if not isinstance(first, Tensor) or first.ndim != 2:
        raise ValueError("Expected a matrix of router scores for each layer")
    experts = first.shape[1]
    if type(top_k) is not int or not 1 <= top_k <= experts:
        raise ValueError("top_k must be between one and the expert count")
    if expert_indices is None:
        choices = (None,) * len(layers)
    else:
        choices = (expert_indices,) if isinstance(expert_indices, Tensor) else tuple(expert_indices)
        if len(choices) != len(layers):
            raise ValueError("Supply one set of expert indices per routed layer")

    valid = None
    if attention_mask is not None:
        if not isinstance(attention_mask, Tensor) or attention_mask.ndim not in (1, 2):
            raise ValueError("Use a shared [batch, length] or flat token mask")
        valid = attention_mask.reshape(-1).to(device=first.device, dtype=torch.bool)

    for scores, indices in zip(layers, choices, strict=True):
        if (not isinstance(scores, Tensor) or scores.ndim != 2 or scores.shape[1] != experts
                or scores.device != first.device or scores.dtype != first.dtype
                or scores.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
            raise ValueError("All layers must share floating dtype, device and expert width")
        if valid is not None and scores.shape[0] != valid.numel():
            raise ValueError("The mask must cover every row of each routed layer")
        if expert_indices is not None and (
            not isinstance(indices, Tensor) or indices.shape != (scores.shape[0], top_k)
            or indices.dtype not in (torch.int32, torch.int64) or indices.device != scores.device
        ):
            raise ValueError("Expected integer [rows, top_k] expert indices on the router device")

    n = sum(scores.shape[0] for scores in layers) if valid is None else int(valid.sum()) * len(layers)
    if not n:
        raise ValueError("Routing loss needs valid tokens")
    if expert_indices is not None:
        # Check both bounds before any CUDA scatter. Invalid public input
        # must not trigger a device-side assertion in the training process.
        bounds = [torch.aminmax(ids) for ids in choices if ids.numel()]
        if torch.stack([(low < 0) | (high >= experts) for low, high in bounds]).any():
            raise ValueError("Recorded expert indices must lie in [0, experts)")
    counts = first.new_zeros(experts, dtype=torch.int64)
    if token_chunk_size is None:
        # Collapse all slot histograms into a single [experts] vector. A
        # [rows, top_k, experts] assignment tensor is never materialized.
        pooled = layers[0] if len(layers) == 1 else torch.cat(layers)
        keep = None if valid is None else valid.repeat(len(layers))
        probs = _probabilities(pooled, keep)
        del pooled
        if expert_indices is None:
            ids = probs.detach().topk(top_k, dim=-1).indices.flatten()
        else:
            ids = torch.cat(choices).flatten().long()
        weights = counts.new_ones(1).expand_as(ids) if keep is None else keep.long().repeat_interleave(top_k)
        counts.scatter_add_(0, ids, weights)
        mass = probs.sum(0)
    else:
        dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
        mass = first.new_zeros(experts, dtype=dtype)
        for scores, indices in zip(layers, choices, strict=True):
            stats = _LayerStatistics.apply(scores, valid, indices, top_k, token_chunk_size)
            mass = mass + stats[0]
            counts.add_(stats[1])
    frequency = counts.to(mass.dtype) / (n * top_k if normalize_top_k else n)
    return experts * (frequency * (mass / n)).sum()
