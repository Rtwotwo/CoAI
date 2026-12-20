"""Full-support language-policy statistics without a response-by-vocabulary tensor.

References
----------
PPO, https://arxiv.org/abs/1707.06347
DeepSeekMath GRPO, https://arxiv.org/abs/2402.03300
Completion scoring in TRL,
https://github.com/huggingface/trl/blob/971b6fb31417ed367832554b695618930e255ad0/trl/trainer/grpo_trainer.py
Selective log probabilities in Liger,
https://github.com/linkedin/Liger-Kernel/blob/b8acbbef029e0ee1de00a2b04c4c858d924387cf/src/liger_kernel/chunked_loss/fused_linear_ppo.py

This independent PyTorch implementation augments CoAI's online partition
with a shifted first moment. Both selected log probabilities and Shannon
entropies have first derivatives, including with a trainable projection.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from ..losses.linear import _empty_partition, _merge_partition, _project, _tiles
from .projection import _validate_projection


class ActionStatistics(NamedTuple):
    """Differentiable response-aligned policy statistics in natural units."""

    log_probs: Tensor
    entropy: Tensor


def _validate_chunks(rows, columns, temperature):
    if any(type(n) is not int or n < 1 for n in (rows, columns)):
        raise ValueError("Policy tile dimensions must be positive integers")
    if not 0 < temperature < math.inf:
        raise ValueError("Expected a positive finite policy temperature")


def _row_stats(x, weight, bias, labels, cap, columns, temperature):
    """Accumulate the shifted partition, target logit and entropy in one pass."""
    state = _empty_partition(x)
    moment = x.new_zeros(len(x))
    for span in _tiles(len(weight), columns):
        tile = _project(x, weight, bias, span, cap)[1]
        state = _merge_partition(tile, labels, span, state, temperature=temperature, entropy_moment=moment)
        del tile
    maximum, mass, selected = state
    log_z = mass.log()
    return maximum, log_z, (selected - maximum) / temperature - log_z, log_z - moment / mass


def _score_vjp(scores, labels, span, maximum, log_z, entropy, dlogp, dentropy, temperature, cap):
    """Apply both upstream vectors to a single tile of unnormalized scores.

    For p = softmax(s / T), d log p_y / ds_i = (1[i=y] - p_i) / T
    and dH / ds_i = -p_i (log p_i + H) / T. The derivative of an optional
    tanh soft cap acts last. A vanishing probability has zero entropy VJP.
    """
    derivative = None if cap is None else 1. - (scores / cap).square()
    logp = scores.sub_(maximum[:, None]).div_(temperature).sub_(log_z[:, None])
    probability = logp.exp()
    if dentropy is None:
        grad = probability.mul_(-dlogp[:, None])
    else:
        logp.masked_fill_(probability == 0, 0.)
        grad = logp.add_(entropy[:, None]).mul_(-dentropy[:, None])
        if dlogp is not None:
            grad.sub_(dlogp[:, None])
        grad.mul_(probability)
    if dlogp is not None:
        inside = (labels >= span.start) & (labels < span.stop)
        index = (labels - span.start).clamp(0, grad.size(1) - 1)
        grad.scatter_add_(1, index[:, None], (dlogp * inside)[:, None])
    grad.div_(temperature)
    if derivative is not None:
        grad.mul_(derivative)
    return grad


class _LinearActions(torch.autograd.Function):
    """Keep the active features and three row statistics for recomputation."""

    @staticmethod
    def forward(ctx, inputs, weight, bias, labels, rows, columns, temperature, cap):
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        stats = tuple(inputs.new_empty(len(inputs), dtype=dtype) for _ in range(4))
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            for block in _tiles(len(inputs), rows):
                x = inputs[block].to(dtype)
                values = _row_stats(x, weight, bias, labels[block], cap, columns, temperature)
                for dest, value in zip(stats, values, strict=True):
                    dest[block].copy_(value)
        maximum, log_z, logp, entropy = stats
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight, bias, labels, maximum, log_z, entropy)
        ctx.options = rows, columns, temperature, cap
        return logp, entropy

    @staticmethod
    @once_differentiable
    def backward(ctx, dlogp, dentropy):
        inputs, weight, bias, labels, maximum, log_z, entropy = ctx.saved_tensors
        rows, columns, temperature, cap = ctx.options
        dtype = maximum.dtype
        dx = torch.zeros_like(inputs, dtype=dtype) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        db = torch.empty_like(bias) if ctx.needs_input_grad[2] else None
        # Vocabulary-major traversal permits FP32 accumulation of one weight
        # slice at a time even when the full parameter and gradient use BF16.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            for span in _tiles(len(weight), columns):
                dweight = None
                if dw is not None:
                    dweight = dw[span].zero_() if dw.dtype == dtype else torch.zeros_like(weight[span], dtype=dtype)
                dbias = torch.zeros_like(bias[span], dtype=dtype) if db is not None else None
                for block in _tiles(len(inputs), rows):
                    x = inputs[block].to(dtype)
                    w, scores = _project(x, weight, bias, span, cap)
                    grad = _score_vjp(
                        scores, labels[block], span, maximum[block], log_z[block], entropy[block],
                        None if dlogp is None else dlogp[block],
                        None if dentropy is None else dentropy[block], temperature, cap,
                    )
                    if dx is not None:
                        dx[block].addmm_(grad, w)
                    if dweight is not None:
                        dweight.addmm_(grad.T, x)
                    if dbias is not None:
                        dbias.add_(grad.sum(0))
                    del scores, grad, w
                if dw is not None and dw.dtype != dtype:
                    dw[span].copy_(dweight)
                if db is not None:
                    db[span].copy_(dbias)
                del dweight, dbias
        return dx, dw, db, None, None, None, None, None


def linear_action_stats(
    hidden: Tensor,
    head: nn.Linear,
    actions: Tensor,
    mask: Tensor | None = None,
    *,
    temperature: float = 1.,
    token_chunk_size: int = 128,
    vocab_chunk_size: int = 4096,
) -> ActionStatistics:
    """Score selected actions and full categorical entropies in bounded tiles.

    Args:
        hidden: Floating [batch, response, width] pre-action features. The
            first feature predicts the first completion token. Shift once
            before calling, excluding all earlier prompt positions.
        head: A bias-free or biased linear projection, optionally tied to
            embeddings. Supported capped heads apply their cap before scaling.
        actions: Int64 [batch, response] token IDs. Only active IDs must be
            valid. No mask symbol or padding ID is removed from the vocabulary.
        mask: Optional boolean matrix selecting action rows, including EOS.
        temperature: Positive finite sampling temperature.
        token_chunk_size: Maximum active rows in one projection.
        vocab_chunk_size: Maximum output classes in one projection.

    Returns:
        Two [batch, response] tensors with zeros at inactive positions.
        Autocast is disabled inside the projection. Computation uses FP32
        unless features are FP64. Use finite inputs and representable scaled
        differences. Backward supports arbitrary first-order cotangents.
    """
    _validate_chunks(token_chunk_size, vocab_chunk_size, temperature)
    cap = _validate_projection(hidden, head)
    if actions.shape != hidden.shape[:2] or actions.device != hidden.device or actions.dtype != torch.long:
        raise ValueError("Expected int64 action IDs aligned with pre-action features")
    if mask is not None:
        if mask.shape != actions.shape or mask.device != hidden.device or mask.dtype != torch.bool:
            raise ValueError("Expected an aligned boolean action mask")
        x, ids = hidden[mask], actions[mask]
    else:
        x, ids = hidden.flatten(0, 1), actions.flatten()
    if ((ids < 0) | (ids >= head.out_features)).any():
        raise ValueError("An active action is outside the vocabulary")
    outputs = _LinearActions.apply(
        x, head.weight, head.bias, ids, token_chunk_size, vocab_chunk_size, temperature, cap,
    )
    if mask is None:
        return ActionStatistics(*(item.reshape_as(actions) for item in outputs))
    return ActionStatistics(*(item.new_zeros(actions.shape).masked_scatter(mask, item) for item in outputs))


@torch.no_grad()
def _linear_hellinger(
    current, head, reference, reference_head, mask, *, temperature, rows, columns,
):
    """Compute DGPO's squared Hellinger distance over every vocabulary item.

    The Bhattacharyya coefficient divides the partition of the midpoint
    logits by the geometric mean of the policy and reference partitions.
    Track both maxima separately to keep large independent offsets harmless.
    This auxiliary credit signal is detached from both policies.
    https://arxiv.org/abs/2605.03327v1
    """
    cap = _validate_projection(current, head)
    ref_cap = _validate_projection(reference, reference_head)
    if (reference.shape[:2] != current.shape[:2] or reference.device != current.device
            or head.out_features != reference_head.out_features or mask.shape != current.shape[:2]
            or mask.dtype != torch.bool or mask.device != current.device):
        raise ValueError("Expected aligned DGPO responses and a shared vocabulary")
    _validate_chunks(rows, columns, temperature)
    dtype = torch.float64 if torch.float64 in (current.dtype, reference.dtype) else torch.float32
    x, y = current[mask], reference[mask]
    distance = x.new_empty(len(x), dtype=dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        for block in _tiles(len(x), rows):
            a, b = x[block].to(dtype), y[block].to(dtype)
            left = a.new_full((len(a),), -torch.inf)
            right = left.clone()
            z, w, overlap = a.new_zeros((3, len(a))).unbind()
            for span in _tiles(head.out_features, columns):
                p = _project(a, head.weight, head.bias, span, cap)[1]
                q = _project(b, reference_head.weight, reference_head.bias, span, ref_cap)[1]
                pm, qm = torch.maximum(left, p.amax(1)), torch.maximum(right, q.amax(1))
                du, dv = (left - pm) / temperature, (right - qm) / temperature
                p.sub_(pm[:, None]).div_(temperature)
                q.sub_(qm[:, None]).div_(temperature)
                overlap.mul_(((du + dv) * .5).exp()).add_(((p + q) * .5).exp().sum(1))
                z.mul_(du.exp()).add_(p.exp_().sum(1))
                w.mul_(dv.exp()).add_(q.exp_().sum(1))
                left, right = pm, qm
                del p, q
            distance[block] = (1. - overlap / (z * w).sqrt()).clamp_(0., 1.)
    return distance
