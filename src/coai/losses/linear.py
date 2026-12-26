"""Exact tiled linear projection and cross entropy with backward recomputation.

References
----------
https://arxiv.org/abs/2411.09009 (vocabulary tiling and recomputation)
https://arxiv.org/abs/1805.02867 (online softmax normalization)
https://arxiv.org/abs/2202.08906 (squared log-partition penalty)

This PyTorch implementation visits every retained class. It uses no approximate
gradient filtering, external compiler or model-specific CUDA extension.
Only one token-by-vocabulary tile is live at a time. The input activations,
projection parameters and output gradients still have their normal sizes.
"""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable


def _tiles(length: int, limit: int):
    for start in range(0, length, limit):
        yield slice(start, min(start + limit, length))


def _validate_excluded_index(excluded_index, classes):
    if excluded_index is not None and (type(excluded_index) is not int or classes < 2
                                       or not 0 <= excluded_index < classes):
        raise ValueError("Exclude at most one valid class and retain at least one other class")


def _class_tiles(length, limit, excluded_index):
    """Skip one physical row without cloning or renumbering the vocabulary.

    A tile containing only an absorbing mask has no finite maximum. Splitting
    around it avoids the undefined (-inf) - (-inf) online softmax update and
    leaves its projection gradient exactly zero.
    """
    for cols in _tiles(length, limit):
        if excluded_index is None or not cols.start <= excluded_index < cols.stop:
            yield cols
            continue
        if cols.start < excluded_index:
            yield slice(cols.start, excluded_index)
        if excluded_index + 1 < cols.stop:
            yield slice(excluded_index + 1, cols.stop)


def _project(x, weight, bias, columns, cap):
    """Only promote the current part of a low-precision vocabulary matrix."""
    w = weight[columns].to(x.dtype)
    scores = x @ w.T
    if bias is not None:
        scores.add_(bias[columns].to(x.dtype))
    if cap is not None:
        scores.div_(cap).tanh_().mul_(cap)
    return w, scores


def _merge_partition(scores, target, cols, state, distances=None, *, prior_classes=0,
                     temperature=1., entropy_moment=None):
    """Consume one score tile and update a stable row partition and target.

    The caller owns the tile. This reduction overwrites it with exponentials
    relative to the new row maximum. Keep the maximum and log of the shifted
    sum separate to avoid subtracting two rounded, large log partitions.
    Optional entropy state stores sum(exp(u) * u) with u = (s - max) / T.
    A new maximum translates all previous u by the same amount before
    rescaling their mass. Positive logits and maxima stay in raw units.
    """
    maximum, partition, positive = state
    local = (target - cols.start).clamp(0, scores.size(1) - 1)
    active = (target >= cols.start) & (target < cols.stop)
    hit = scores.gather(1, local[:, None]).squeeze(1)
    positive = torch.where(active, hit, positive)
    updated = torch.maximum(maximum, scores.amax(1))
    shift = maximum - updated
    scores.sub_(updated[:, None])
    if temperature != 1.:
        shift.div_(temperature)
        scores.div_(temperature)
    factor = shift.exp()
    if entropy_moment is not None:
        # The initial maximum is -inf. A partition whose rescaling factor
        # underflows to zero also contributes no mass or entropy.
        entropy_moment.addcmul_(partition, shift.masked_fill(factor == 0, 0.)).mul_(factor)
    partition.mul_(factor)
    if distances is not None:
        # Physical column offsets can include a skipped absorbing mask.
        if prior_classes:
            distances.add_(updated - maximum, alpha=prior_classes)
        distances.sub_(scores.sum(1))
    if entropy_moment is None:
        partition.add_(scores.exp_().sum(1))
    else:
        mass = scores.exp()
        partition.add_(mass.sum(1))
        scores.masked_fill_(mass == 0, 0.)
        entropy_moment.add_(scores.mul_(mass).sum(1))
    return updated, partition, positive


def _empty_partition(x):
    return x.new_full((len(x),), -torch.inf), x.new_zeros(len(x)), x.new_zeros(len(x))


def _statistics(x, weight, bias, target, tile_size, smoothing, z_loss, cap, excluded_index):
    """Merge tile-local partitions without subtracting large absolute scores.

    Maintain a running maximum m, sum(exp(score - m)), the target score
    and, for label smoothing, sum(m - score). A change in m rescales the
    exponential sum and translates the running linear sum.
    """
    state = _empty_partition(x)
    distances = x.new_zeros(len(x)) if smoothing else None
    seen = 0
    for cols in _class_tiles(len(weight), tile_size, excluded_index):
        scores = _project(x, weight, bias, cols, cap)[1]
        state = _merge_partition(scores, target, cols, state, distances, prior_classes=seen)
        seen += cols.stop - cols.start
        del scores
    maximum, partition, positive = state
    log_partition = partition.log()
    result = log_partition + (1 - smoothing) * (maximum - positive)
    if smoothing:
        result.add_(distances, alpha=smoothing / seen)
    if z_loss:
        result.add_((maximum + log_partition).square(), alpha=z_loss)
    return result, maximum, log_partition


class _LinearCE(torch.autograd.Function):
    """First-order derivatives for the streamed projection and normalization."""

    @staticmethod
    def forward(ctx, inputs, weight, bias, targets, rows, cols, smoothing, z_loss, cap, excluded_index):
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        size = targets.numel()
        stats = torch.empty((3, size), device=inputs.device, dtype=dtype)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            for block in _tiles(size, rows):
                x = inputs[block].to(dtype)
                values = _statistics(x, weight, bias, targets[block], cols, smoothing, z_loss, cap,
                                     excluded_index)
                for dest, value in zip(stats, values, strict=True):
                    dest[block].copy_(value)
        ctx.options = rows, cols, smoothing, z_loss, cap, excluded_index
        ctx.save_for_backward(inputs, weight, bias, targets, stats[1], stats[2])
        return stats[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        inputs, weight, bias, targets, maxima, log_partitions = ctx.saved_tensors
        rows, cols, smoothing, z_loss, cap, excluded_index = ctx.options
        classes = len(weight) - int(excluded_index is not None)
        dtype = maxima.dtype
        dx = torch.zeros_like(inputs, dtype=dtype) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight, dtype=dtype) if ctx.needs_input_grad[1] else None
        db = torch.zeros_like(bias, dtype=dtype) if ctx.needs_input_grad[2] else None
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            for block in _tiles(len(inputs), rows):
                x = inputs[block].to(dtype)
                labels = targets[block]
                maximum, log_z = maxima[block], log_partitions[block]
                factor = 1 + 2 * z_loss * (maximum + log_z)
                for columns in _class_tiles(len(weight), cols, excluded_index):
                    w, score = _project(x, weight, bias, columns, cap)
                    derivative = None if cap is None else 1 - (score / cap).square()
                    # dL/ds_i = (1 + 2 alpha log Z) p_i - smoothed_target_i
                    grad = score.sub_(maximum[:, None]).sub_(log_z[:, None]).exp_()
                    grad.mul_(factor[:, None]).sub_(smoothing / classes)
                    inside = (labels >= columns.start) & (labels < columns.stop)
                    index = (labels - columns.start).clamp(0, grad.size(1) - 1)
                    correction = inside.to(dtype).mul_(smoothing - 1)
                    grad.scatter_add_(1, index[:, None], correction[:, None])
                    grad.mul_(upstream[block, None])
                    if derivative is not None:
                        grad.mul_(derivative)
                    if dx is not None:
                        dx[block].addmm_(grad, w)
                    if dw is not None:
                        dw[columns].addmm_(grad.T, x)
                    if db is not None:
                        db[columns].add_(grad.sum(0))
                    del grad, score, derivative
        return dx, dw, db, None, None, None, None, None, None, None


def _validate_options(token_chunk_size, vocab_chunk_size, smoothing, z_loss, softcap):
    if any(type(n) is not int or n < 1 for n in (token_chunk_size, vocab_chunk_size)):
        raise ValueError("Both tile dimensions must be positive integers")
    if not 0 <= smoothing <= 1 or not 0 <= z_loss < math.inf:
        raise ValueError("Expected smoothing in [0,1] and a finite nonnegative z_loss")
    if softcap is not None and not 0 < softcap < math.inf:
        raise ValueError("A logit soft cap must be positive and finite")


def linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    bias: Tensor | None = None,
    *,
    token_chunk_size: int = 256,
    vocab_chunk_size: int = 4096,
    label_smoothing: float = 0.,
    z_loss: float = 0.,
    softcap: float | None = None,
    ignore_index: int = -100,
    excluded_index: int | None = None,
    reduction: Literal["none", "sum", "mean"] = "mean",
    backend: Literal["torch", "cuda"] = "torch",
) -> Tensor:
    """Evaluate aligned targets without materializing all vocabulary logits.

    Args:
        hidden: Floating features [..., D]. No token shift is performed.
        weight: Output matrix [V, D], optionally shared with an embedding.
        targets: Int64 class indices [...] on the same device as hidden.
        bias: Optional class offsets [V].
        token_chunk_size: Upper bound on active token rows per matrix product.
        vocab_chunk_size: Upper bound on class columns per matrix product.
        label_smoothing: Mixture with a uniform target over retained classes.
        z_loss: Coefficient of the squared log partition, after soft capping.
        softcap: Apply cap * tanh(logits / cap) before normalization.
        ignore_index: Exclude matching rows from both numerator and denominator.
        excluded_index: Remove one output class from normalization and label
            smoothing, as in the absorbing mask of BD3-LM. Retained target
            IDs keep their original numbering. This differs from ignore_index,
            which removes examples. See https://arxiv.org/abs/2503.09573.
        reduction: Unreduced values, their sum, or the mean over active rows.
        backend: "torch" supports the full loss. "cuda" uses GEMM and
            native reduction kernels for the bias-free, plain objective.
            See https://arxiv.org/abs/2411.09009 for score recomputation.

    Returns:
        A float32 loss (float64 for double inputs). All-ignored batches
        contribute a differentiable zero. The backward supports first-order
        gradients and accumulates low-precision parameter gradients in FP32.
    """
    _validate_options(token_chunk_size, vocab_chunk_size, label_smoothing, z_loss, softcap)
    if backend not in ("torch", "cuda"):
        raise ValueError("Expected torch or cuda loss backend")
    if backend == "cuda":
        if bias is not None or label_smoothing or z_loss or softcap is not None or excluded_index is not None:
            raise ValueError("CUDA linear cross entropy requires a plain bias-free projection")
        from ..kernels import cuda_linear_cross_entropy

        return cuda_linear_cross_entropy(
            hidden, weight, targets, token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size,
            ignore_index=ignore_index, reduction=reduction,
        )
    if reduction not in ("none", "sum", "mean") or type(ignore_index) is not int:
        raise ValueError("Invalid reduction or ignore index")
    if hidden.ndim < 2 or weight.ndim != 2 or not weight.numel() or weight.size(1) != hidden.size(-1):
        raise ValueError("Expected features [..., D] and nonempty projection [V, D]")
    _validate_excluded_index(excluded_index, len(weight))
    if targets.dtype != torch.long or targets.shape != hidden.shape[:-1]:
        raise ValueError("Expected one aligned int64 label per hidden vector")
    if bias is not None and bias.shape != (len(weight),):
        raise ValueError("Expected a bias vector matching the vocabulary")
    if any(t.device != hidden.device for t in (targets, weight, bias) if t is not None):
        raise ValueError("Features, labels and projection must be on one device")
    if any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
           for t in (hidden, weight, bias) if t is not None):
        raise TypeError("Expected floating-point features and projection parameters")
    flat = targets.reshape(-1)
    active = flat.ne(ignore_index).nonzero(as_tuple=True)[0]
    labels = flat.index_select(0, active)
    if ((labels < 0) | (labels >= len(weight))).any():
        raise ValueError("Target outside the vocabulary")
    if excluded_index is not None and (labels == excluded_index).any():
        raise ValueError("An active target cannot be the excluded class")
    features = hidden.reshape(-1, hidden.size(-1))
    if len(active) != len(features):
        features = features.index_select(0, active)
    loss = _LinearCE.apply(features, weight, bias, labels, token_chunk_size,
                           vocab_chunk_size, label_smoothing, z_loss, softcap, excluded_index)
    if reduction == "none":
        return loss.new_zeros(flat.shape).index_copy(0, active, loss).reshape(targets.shape)
    return loss.sum() if reduction == "sum" else loss.sum() / max(1, len(labels))


def _head_softcap(head: nn.Linear):
    """Identify projections that can be evaluated by weight slices alone."""
    if type(head) is not nn.Linear and not getattr(head, "supports_tiled_projection", False):
        raise TypeError("Tiled projection requires a plain linear head or a supported soft cap")
    if head._forward_hooks or head._forward_pre_hooks or head._backward_hooks or head._backward_pre_hooks:
        raise ValueError("Tiled projection bypasses head hooks. Use the regular loss with hooks")
    if getattr(head, "supports_tiled_projection", False):
        return getattr(head, "cap", None)
    return None


class LinearCrossEntropyLoss(nn.Module):
    """Reusable loss policy. The projection remains owned by the calling model."""

    def __init__(self, token_chunk_size=256, vocab_chunk_size=4096, *, label_smoothing=0.,
                 z_loss=0., ignore_index=-100, backend="torch"):
        super().__init__()
        _validate_options(token_chunk_size, vocab_chunk_size, label_smoothing, z_loss, None)
        self.token_chunk_size = token_chunk_size
        self.vocab_chunk_size = vocab_chunk_size
        self.label_smoothing = label_smoothing
        self.z_loss = z_loss
        if backend not in ("torch", "cuda"):
            raise ValueError("Expected torch or cuda loss backend")
        self.backend = backend
        self.ignore_index = ignore_index

    def forward(self, hidden: Tensor, head: nn.Linear, targets: Tensor, *, softcap=None,
                reduction="mean") -> Tensor:
        """Consume aligned hidden states and labels, bypassing the dense head call."""
        cap = _head_softcap(head)
        if softcap is None:
            softcap = cap
        return linear_cross_entropy(
            hidden, head.weight, targets, head.bias, token_chunk_size=self.token_chunk_size,
            vocab_chunk_size=self.vocab_chunk_size, label_smoothing=self.label_smoothing,
            z_loss=self.z_loss, softcap=softcap, ignore_index=self.ignore_index, reduction=reduction,
            backend=self.backend,
        )

    def causal(self, hidden: Tensor, head: nn.Linear, labels: Tensor) -> Tensor:
        """Shift within each sequence, never across batch rows."""
        if hidden.ndim != 3 or labels.shape != hidden.shape[:2] or hidden.size(1) < 2:
            raise ValueError("Expected aligned [B,T,D] states and [B,T] labels with T >= 2")
        return self(hidden[:, :-1], head, labels[:, 1:], softcap=getattr(head, "cap", None))
