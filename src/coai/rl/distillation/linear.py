"""Vocabulary-tiled on-policy distillation from two language-model heads.

References
----------
GKD and weighted JS divergence, https://arxiv.org/abs/2306.13649
Student-conditioned targets, https://arxiv.org/abs/2601.18734
Control variate and discounted mismatch, https://arxiv.org/abs/2605.07865
and https://arxiv.org/abs/2607.28582
Vocabulary tiling, https://arxiv.org/abs/2411.09009
Completion alignment in TRL, https://github.com/huggingface/trl/blob/971b6fb31417ed367832554b695618930e255ad0/trl/trainer/distillation_trainer.py
Linear JSD in Liger, https://github.com/linkedin/Liger-Kernel/blob/b8acbbef029e0ee1de00a2b04c4c858d924387cf/src/liger_kernel/chunked_loss/jsd_loss.py

This independent PyTorch implementation shares the online normalizer with
CoAI cross entropy. Every vocabulary entry participates, including entries
outside the sampled response. Only the student branch is differentiated.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from ...losses.linear import _empty_partition, _head_softcap, _merge_partition, _project, _tiles
from .objectives import DistillationLoss, DistillationResult, _reduce_responses, _validate_responses


_SAMPLED = ("sampled", "vopd", "beta_opsd")


@dataclass(frozen=True)
class _Options:
    """Immutable scoring policy kept between forward and backward."""

    method: DistillationLoss
    temperature: float
    teacher_weight: float
    beta: float
    rows: int
    columns: int
    student_cap: float | None
    teacher_cap: float | None


def _finish_partition(state):
    maximum, shifted_sum, selected = state
    log_z = shifted_sum.log()
    return maximum, log_z, (selected - maximum) - log_z


def _partitions(x, weight, bias, teacher, target_weight, target_bias, labels, options):
    """First vocabulary pass, retaining three scalars per row and distribution.

    The beta-OPSD policy interpolates the detached student and teacher in
    logit space. Its own normalizer is needed even for a single sampled ID.
    """
    student_state = _empty_partition(x)
    teacher_state = _empty_partition(x)
    anchor = _empty_partition(x) if options.method == "beta_opsd" else None
    for cols in _tiles(len(weight), options.columns):
        s = _project(x, weight, bias, cols, options.student_cap)[1].div_(options.temperature)
        t = _project(teacher, target_weight, target_bias, cols, options.teacher_cap)[1].div_(options.temperature)
        if anchor is not None:
            mixed = s + (t - s) / options.beta
            anchor = _merge_partition(mixed, labels, cols, anchor)
            del mixed
        student_state = _merge_partition(s, labels, cols, student_state)
        teacher_state = _merge_partition(t, labels, cols, teacher_state)
        del s, t
    sm, sz, selected = _finish_partition(student_state)
    tm, tz, target = _finish_partition(teacher_state)
    if anchor is not None:
        target = _finish_partition(anchor)[2]
    return sm, sz, tm, tz, selected, target


def _log_prob(scores, maximum, log_z, temperature):
    """Normalize an owned tile without combining the two partition terms."""
    return scores.div_(temperature).sub_(maximum[:, None]).sub_(log_z[:, None])


def _mixture(log_s, log_t, teacher_weight):
    return torch.logaddexp(log_s + math.log1p(-teacher_weight), log_t + math.log(teacher_weight))


def _divergences(x, weight, bias, teacher, target_weight, target_bias, stats, options):
    """Second pass for full-support metrics and the backward centering term."""
    sm, sz, tm, tz = stats
    reverse = x.new_zeros(len(x))
    other = x.new_zeros(len(x))
    student_js = x.new_zeros(len(x))
    for cols in _tiles(len(weight), options.columns):
        s = _project(x, weight, bias, cols, options.student_cap)[1]
        t = _project(teacher, target_weight, target_bias, cols, options.teacher_cap)[1]
        log_s = _log_prob(s, sm, sz, options.temperature)
        log_t = _log_prob(t, tm, tz, options.temperature)
        p = log_s.exp()
        reverse.add_((p * (log_s - log_t)).sum(-1))
        if options.method == "forward_kl":
            other.add_((log_t.exp() * (log_t - log_s)).sum(-1))
        elif options.method == "jsd":
            mix = _mixture(log_s, log_t, options.teacher_weight)
            student_js.add_((p * (log_s - mix)).sum(-1))
            other.add_((log_t.exp() * (log_t - mix)).sum(-1))
            del mix
        del p, log_s, log_t, s, t
    if options.method == "jsd":
        w = options.teacher_weight
        return reverse, w * other + (1 - w) * student_js, student_js
    if options.method == "forward_kl":
        return reverse, other, reverse
    return reverse, reverse, reverse


def _score_gradient(log_s, log_t, center, labels, cols, options):
    """Derivative with respect to the temperature-scaled student scores.

    For reverse KL and JS, the softmax Jacobian subtracts an expectation
    over the entire vocabulary. For JS the mixture derivatives cancel.
    A tile-local expectation would change both gradients at tile boundaries.
    """
    p = log_s.exp()
    if options.method == "forward_kl":
        return p.sub_(log_t.exp())
    if options.method == "reverse_kl":
        return p.mul_(log_s - log_t - center[:, None])
    if options.method == "jsd":
        w = options.teacher_weight
        mix = _mixture(log_s, log_t, w)
        return p.mul_(log_s - mix - center[:, None]).mul_(1 - w)

    # The detached credit is applied by the outer sequence reduction.
    # Here only the sampled log-probability needs a derivative.
    local = (labels - cols.start).clamp(0, log_s.size(1) - 1)
    inside = ((labels >= cols.start) & (labels < cols.stop)).to(p.dtype)
    return p.neg_().scatter_add_(1, local[:, None], inside[:, None])


class _LinearDistillation(torch.autograd.Function):
    """Compact first-order operator on already selected, valid response rows."""

    @staticmethod
    def forward(ctx, inputs, weight, bias, teacher, target_weight, target_bias, labels, options):
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        stats = inputs.new_empty((5, len(inputs)), dtype=dtype)
        values = inputs.new_empty(len(inputs), dtype=dtype)
        diagnostic = torch.empty_like(values)
        credit = torch.zeros_like(values)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            for block in _tiles(len(inputs), options.rows):
                x, y = inputs[block].to(dtype), teacher[block].to(dtype)
                sm, sz, tm, tz, action, target = _partitions(
                    x, weight, bias, y, target_weight, target_bias, labels[block], options,
                )
                reverse, objective, center = _divergences(
                    x, weight, bias, y, target_weight, target_bias, (sm, sz, tm, tz), options,
                )
                if options.method in _SAMPLED:
                    objective = action
                    credit[block] = action - target
                    if options.method == "vopd":
                        credit[block].sub_(reverse)
                values[block] = objective
                diagnostic[block] = reverse
                for dest, source in zip(stats, (sm, sz, tm, tz, center), strict=True):
                    dest[block] = source

        # Sampled estimators only need the student in backward. Releasing
        # teacher features here is useful for long privileged prefixes.
        if options.method in _SAMPLED:
            teacher = target_weight = target_bias = None
        ctx.options = options
        ctx.save_for_backward(inputs, weight, bias, teacher, target_weight, target_bias, labels, stats)
        ctx.mark_non_differentiable(diagnostic, credit)
        ctx.set_materialize_grads(False)
        return values, diagnostic, credit

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream, _diagnostic, _credit):
        if upstream is None:
            return (None,) * 8
        inputs, weight, bias, teacher, target_weight, target_bias, labels, stats = ctx.saved_tensors
        options = ctx.options
        dtype = stats.dtype
        dx = torch.zeros_like(inputs, dtype=dtype) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        db = torch.empty_like(bias) if ctx.needs_input_grad[2] else None
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            # Iterate columns first so FP16 and BF16 heads need an FP32
            # accumulator for only a single vocabulary slice.
            for cols in _tiles(len(weight), options.columns):
                w = weight[cols].to(dtype)
                tw = target_weight[cols].to(dtype) if teacher is not None else None
                gw = torch.zeros_like(w) if dw is not None else None
                gb = w.new_zeros(len(w)) if db is not None else None
                for block in _tiles(len(inputs), options.rows):
                    x = inputs[block].to(dtype)
                    sm, sz, tm, tz, center = stats[:, block]
                    scores = _project(x, w, None if bias is None else bias[cols], slice(None),
                                      options.student_cap)[1]
                    cap = options.student_cap
                    slope = None if cap is None else 1 - (scores / cap).square()
                    log_s = _log_prob(scores, sm, sz, options.temperature)
                    log_t = None
                    if teacher is not None:
                        tb = None if target_bias is None else target_bias[cols]
                        target = _project(teacher[block].to(dtype), tw, tb, slice(None), options.teacher_cap)[1]
                        log_t = _log_prob(target, tm, tz, options.temperature)
                        del target
                    grad = _score_gradient(log_s, log_t, center, labels[block], cols, options)
                    grad.mul_(upstream[block, None] / options.temperature)
                    if slope is not None:
                        grad.mul_(slope)
                    if dx is not None:
                        dx[block].addmm_(grad, w)
                    if gw is not None:
                        gw.addmm_(grad.T, x)
                    if gb is not None:
                        gb.add_(grad.sum(0))
                    del log_s, log_t, scores, grad, slope
                if dw is not None:
                    dw[cols].copy_(gw)
                if db is not None:
                    db[cols].copy_(gb)
                del gw, gb, w, tw
        return dx, dw, db, None, None, None, None, None


def _validate_projection(hidden, head):
    cap = _head_softcap(head)
    if cap is not None and not 0 < cap < math.inf:
        raise ValueError("A logit soft cap must be positive and finite")
    if hidden.ndim != 3 or not hidden.numel() or hidden.shape[-1] != head.in_features:
        raise ValueError("Expected nonempty [batch, time, head input width] features")
    if head.out_features < 1 or head.weight.shape != (head.out_features, head.in_features):
        raise ValueError("Expected a nonempty [vocab, width] language head")
    tensors = [hidden, head.weight]
    if head.bias is not None:
        if head.bias.shape != (head.out_features,):
            raise ValueError("Expected a vocabulary-sized bias")
        tensors.append(head.bias)
    if any(t.device != hidden.device or t.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ) for t in tensors):
        raise ValueError("Use floating features and projection parameters on the same device")
    return cap


@torch.no_grad()
def _last_action_scores(hidden, head, temperature, columns):
    """Project only the last prefix position with the rescoring precision.

    Multinomial sampling still needs one [batch, vocabulary] distribution.
    Tiling the projection avoids casting the entire low-precision head to
    FP32. The output receives the temperature and cap in training order.
    """
    cap = _validate_projection(hidden, head)
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        x = hidden[:, -1].to(dtype)
        scores = x.new_empty((len(x), head.out_features))
        for cols in _tiles(head.out_features, columns):
            tile = _project(x, head.weight, head.bias, cols, cap)[1]
            scores[:, cols].copy_(tile.div_(temperature))
            del tile
    return scores


def linear_distillation_loss(
    student: Tensor,
    student_head: nn.Linear,
    teacher: Tensor,
    teacher_head: nn.Linear,
    tokens: Tensor,
    valid: Tensor,
    *,
    method: DistillationLoss = "reverse_kl",
    temperature: float = 1.0,
    teacher_weight: float = 0.5,
    beta: float = 1.0,
    gamma: float = 1.0,
    chunk_size: int = 128,
    vocab_chunk_size: int = 4096,
) -> DistillationResult:
    """Match response distributions directly from two sets of pre-head states.

    Args:
        student: Aligned [B, T, Hs] features predicting the sampled actions.
        student_head: Trainable or frozen vocabulary projection [V, Hs].
        teacher: Aligned [B, T, Ht] features, treated as constants.
        teacher_head: Projection [V, Ht] with exactly the same token mapping.
            The same module may serve both roles during self-distillation.
        tokens: Sampled int64 IDs [B, T]. Ignored positions may use sentinels.
        valid: Right-padded boolean [B, T] mask including the first EOS.
        method: One of the six objectives accepted by distillation_loss.
        temperature: Shared softmax temperature. No extra squared scale.
        teacher_weight: Teacher share of the JS mixture, strictly in (0, 1).
        beta: Positive beta-OPSD coefficient. The detached current student
            is the anchor. Use the logits API for a separate reference policy.
        gamma: Temporal discount for beta-OPSD mismatch.
        chunk_size: Maximum valid rows per projection tile.
        vocab_chunk_size: Maximum vocabulary entries per projection tile.

    Returns:
        The same diagnostics and per-response mean loss as distillation_loss.
        Only loss is differentiable. This path supports first derivatives.
        Math uses FP32, or FP64 for double student features, even under AMP.
        Input features, parameters and their gradients remain resident.
    """
    student_cap = _validate_projection(student, student_head)
    teacher_cap = _validate_projection(teacher, teacher_head)
    if student.device != teacher.device or student.shape[:2] != teacher.shape[:2]:
        raise ValueError("Align student and teacher response rows on a single device")
    if student_head.out_features != teacher_head.out_features:
        raise ValueError("Distillation requires a shared token vocabulary")
    if type(vocab_chunk_size) is not int or vocab_chunk_size < 1:
        raise ValueError("vocab_chunk_size must be a positive integer")
    labels = _validate_responses(
        tokens, valid, student.shape[:2], student.device, student_head.out_features,
        method, chunk_size, temperature, teacher_weight, beta,
    )
    options = _Options(method, temperature, teacher_weight, beta, chunk_size, vocab_chunk_size,
                       student_cap, teacher_cap)
    target_bias = teacher_head.bias
    values, diagnostic, credit = _LinearDistillation.apply(
        student[valid], student_head.weight, student_head.bias,
        teacher.detach()[valid], teacher_head.weight.detach(),
        None if target_bias is None else target_bias.detach(), labels, options,
    )
    coefficients = credit if method in _SAMPLED else None
    return _reduce_responses(values, diagnostic, coefficients, valid, method, gamma)
