"""Distribution matching and sampled credit on student-generated prefixes.

References:
    GKD, https://arxiv.org/abs/2306.13649
    OPSD, equations 6-7, https://arxiv.org/abs/2601.18734
    vOPD, https://arxiv.org/abs/2605.07865
    Beta-OPSD, equations 10 and 17-19, https://arxiv.org/abs/2607.28582
"""

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor

DistillationLoss = Literal["forward_kl", "reverse_kl", "jsd", "sampled", "vopd", "beta_opsd"]
METHODS = ("forward_kl", "reverse_kl", "jsd", "sampled", "vopd", "beta_opsd")


@dataclass(frozen=True)
class DistillationResult:
    """Diagnostics do not retain the teacher or the student's autograd graph."""

    loss: Tensor
    reverse_kl: Tensor
    token_loss: Tensor
    credit: Tensor | None
    tokens: int


def discounted_mismatch(mismatch: Tensor, valid: Tensor, gamma: float) -> Tensor:
    """Compute the reverse scan of detached log ratios, resetting after EOS."""
    if mismatch.ndim != 2 or not mismatch.numel() or valid.shape != mismatch.shape or valid.dtype != torch.bool:
        raise ValueError("Expected aligned [batch, time] mismatch and mask")
    if not 0 <= gamma <= 1:
        raise ValueError("Discount must lie in [0, 1]")
    current = torch.zeros_like(mismatch[:, 0])
    out = torch.empty_like(mismatch)
    for i in reversed(range(mismatch.size(1))):
        current = torch.where(valid[:, i], mismatch[:, i].detach() + gamma * current, 0)
        out[:, i] = current
    return out


def _validate_responses(tokens, valid, shape, device, vocab_size, method, chunk_size,
                        temperature, teacher_weight, beta):
    """Validate shared trajectory semantics before either scoring implementation."""
    if method not in METHODS or type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("Invalid distillation method or chunk size")
    if tokens.shape != shape or tokens.dtype != torch.long or tokens.device != device:
        raise ValueError("Expected aligned int64 sampled tokens")
    if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
        raise ValueError("Use a boolean mask aligned with sampled tokens")
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Responses must be nonempty and right padded")
    if not 0 < temperature < math.inf or not 0 < teacher_weight < 1 or not 0 < beta < math.inf:
        raise ValueError("Invalid temperature, JS mixture or beta coefficient")
    selected = tokens[valid]
    if (selected < 0).any() or (selected >= vocab_size).any():
        raise ValueError("Action outside the shared vocabulary")
    return selected


def _reduce_responses(values, diagnostics, coefficients, valid, method, gamma):
    """Put compact rows back in order before assigning credit across time.

    The objective averages each response separately. The diagnostic measures
    reverse KL per valid action, irrespective of response length.
    """
    weights = None
    if coefficients is not None:
        weights = values.new_zeros(valid.shape).masked_scatter(valid, coefficients)
        if method == "beta_opsd":
            weights = discounted_mismatch(weights, valid, gamma)
        values = weights[valid] * values
    matrix = values.new_zeros(valid.shape).masked_scatter(valid, values)
    loss = (matrix.sum(-1) / valid.sum(-1)).mean()
    diagnostic = diagnostics.detach().mean()
    if not torch.isfinite(loss) or not torch.isfinite(diagnostic):
        raise FloatingPointError("Nonfinite divergence on a valid response position")
    return DistillationResult(loss, diagnostic, matrix.detach(), weights, values.numel())


def distillation_loss(
    student: Tensor, teacher: Tensor, tokens: Tensor, valid: Tensor, *,
    method: DistillationLoss = "reverse_kl", temperature: float = 1.0,
    teacher_weight: float = 0.5, beta: float = 1.0, gamma: float = 1.0,
    reference: Tensor | None = None, chunk_size: int = 128,
) -> DistillationResult:
    """Match aligned next-token predictions on the sampled student trajectory.

    Logits have shape [B,T,V]. The prompt has already been removed. A valid
    token includes the first EOS and excludes all later padding. Token chunks
    limit the size of each log-softmax call, not model activation memory.

    The three full-vocabulary losses differentiate the divergence directly.
    Sampled estimators instead differentiate only the sampled student score.
    Their scalar surrogates can be negative. Reverse KL is reported separately
    against the original teacher even when using an interpolated target.
    """
    if student.ndim != 3 or student.shape != teacher.shape or not student.numel():
        raise ValueError("Use aligned [batch, time, vocab] logits")
    if not student.is_floating_point() or not teacher.is_floating_point() or student.device != teacher.device:
        raise ValueError("Use floating point logits on the same device")
    selected = _validate_responses(
        tokens, valid, student.shape[:2], student.device, student.size(-1),
        method, chunk_size, temperature, teacher_weight, beta,
    )
    if reference is not None and (method != "beta_opsd" or reference.shape != student.shape
                                  or reference.device != teacher.device):
        raise ValueError("Reference logits are only supported for aligned beta-OPSD")
    dtype = torch.float64 if student.dtype == torch.float64 else torch.float32
    # Avoid evaluating even a single log-softmax on a padded NaN or an
    # ignored sentinel. Gradients at all excluded rows are exactly zero.
    rows, columns = valid.nonzero(as_tuple=True)
    losses, diagnostics, coefficients = [], [], []
    for start in range(0, selected.numel(), chunk_size):
        index = slice(start, start + chunk_size)
        positions = rows[index], columns[index]
        s = student[positions].to(dtype) / temperature
        t = teacher.detach()[positions].to(dtype) / temperature
        log_s, log_t = s.log_softmax(-1), t.log_softmax(-1)
        reverse = (log_s.exp() * (log_s - log_t)).sum(-1)
        diagnostics.append(reverse.detach())
        if method == "forward_kl":
            objective = (log_t.exp() * (log_t - log_s)).sum(-1)
        elif method == "reverse_kl":
            objective = reverse
        elif method == "jsd":
            w = teacher_weight
            mixture = torch.logaddexp(log_t + math.log(w), log_s + math.log1p(-w))
            objective = (w * log_t.exp() * (log_t - mixture)
                         + (1 - w) * log_s.exp() * (log_s - mixture)).sum(-1)
        else:
            action = selected[index, None]
            objective = log_s.gather(-1, action).squeeze(-1)
            if method == "beta_opsd":
                anchor = s.detach() if reference is None else reference.detach()[positions].to(dtype) / temperature
                log_t = (anchor + (t - anchor) / beta).log_softmax(-1)
            ratio = objective.detach() - log_t.gather(-1, action).squeeze(-1)
            if method == "vopd":
                # The conditional expectation of log p_s - log p_t is KL(s || t).
                ratio = ratio - reverse.detach()
            coefficients.append(ratio)
        losses.append(objective)
    return _reduce_responses(
        torch.cat(losses), torch.cat(diagnostics),
        torch.cat(coefficients) if coefficients else None, valid, method, gamma,
    )
