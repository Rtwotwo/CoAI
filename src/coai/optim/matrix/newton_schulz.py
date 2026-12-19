"""Rectangular Newton-Schulz iterations for Muon-family matrix updates.

References
----------
Muon, https://github.com/KellerJordan/Muon
Muon at LLM scale, https://arxiv.org/abs/2502.16982
Zhang, Amsel, Chen and Dao, Gram Newton-Schulz (2026):
https://github.com/Dao-AILab/gram-newton-schulz/tree/e45d0aca7083cb275c9a303220c05c4abecd9187

Both variants evaluate CoAI's original quintic in FP32 or FP64. This is
an independent implementation of the Gram recurrence in ordinary PyTorch.
It does not depend on specialized symmetric GEMMs or use a new coefficient
schedule. All leading dimensions index independent matrices.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from ..base import _moment_dtype


_A, _B, _C = 3.4445, -4.775, 2.0315


def _restart_schedule(steps: int, backend: str, restarts: Sequence[int] | None) -> tuple[int, ...]:
    """Return completed iteration numbers at which to rebuild the Gram matrix."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Newton-Schulz steps must be a positive integer")
    if backend not in ("standard", "gram"):
        raise ValueError("Expected a standard or gram Newton-Schulz backend")
    if restarts is None:
        # Keep two or three steps per segment. Five steps restart after two.
        return tuple(range(2, steps - 1, 2)) if backend == "gram" else ()
    if not isinstance(restarts, (list, tuple)):
        raise ValueError("Provide restart indices as a tuple or list")
    if backend != "gram" and restarts:
        raise ValueError("Only the gram backend accepts restarts")
    if (any(type(i) is not int or not 0 < i < steps for i in restarts)
            or any(left >= right for left, right in zip(restarts, restarts[1:]))):
        raise ValueError("Restart indices must be strictly increasing integers in (0, steps)")
    return tuple(restarts)


def _normalized(matrix: Tensor) -> Tensor:
    """Place the shorter axis first, then normalize each matrix independently."""
    if (matrix.ndim < 2 or not matrix.numel() or not matrix.is_floating_point()
            or matrix.layout != torch.strided):
        raise ValueError("Expected nonempty dense floating matrices [..., rows, columns]")
    work = matrix.to(_moment_dtype(matrix))
    if work.size(-2) > work.size(-1):
        work = work.mT
    scale = work.norm() if work.ndim == 2 else work.norm(dim=(-2, -1), keepdim=True)
    return work / scale.clamp_min(1e-7)


def _gram_factors(work: Tensor, steps: int, restarts: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    """Return left factor Q and normalized segment input X with result Q @ X.

    At each step G = X X^T for the current *implicit* iterate. Its next
    value is P G P^T, with P = a I + b G + c G^2. Accumulating Q <- P Q
    postpones products with the long axis until the end of each segment.
    A restart materializes Q X and rebuilds G to limit numerical drift.
    There is no second normalization when restarting.
    """
    start = 0
    for stop in (*restarts, steps):
        gram = work @ work.mT
        left = None
        for index in range(start, stop):
            if gram.ndim == 2:
                transform = torch.addmm(gram, gram, gram, beta=_B, alpha=_C)
            else:
                transform = _B * gram + _C * (gram @ gram)
            # The polynomial result is fresh. Only its diagonal needs the
            # identity term, even when the input is a batch of experts.
            transform.diagonal(dim1=-2, dim2=-1).add_(_A)
            left = transform if left is None else transform @ left
            if index + 1 < stop:
                gram = (transform @ gram) @ transform.mT
        if stop == steps:
            return left, work
        work = left @ work
        start = stop


def orthogonalize(
    matrix: Tensor,
    steps: int = 5,
    *,
    backend: str = "standard",
    restarts: Sequence[int] | None = None,
) -> Tensor:
    """Evaluate a finite quintic approximation to the polar factor.

    Args:
        matrix: Dense real tensor [..., rows, columns]. Each trailing
            matrix is independently divided by max(Frobenius norm, 1e-7).
        steps: Positive number of polynomial iterations.
        backend: "standard" updates the rectangular iterate each time.
            "gram" operates on the smaller square factor between restarts.
        restarts: Increasing counts of completed steps. The Gram default
            rebuilds the iterate after step two for a five-step run. An
            empty tuple disables restarts, which can amplify roundoff for
            nearly rank-deficient matrices or long schedules.

    Returns:
        A new tensor of the same shape. FP64 inputs retain their dtype.
        Other floating inputs use FP32 arithmetic with autocast disabled.
        The result is differentiable, including across restart boundaries.
        A finite number of steps need not give unit singular values.
    """
    schedule = _restart_schedule(steps, backend, restarts)
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        work = _normalized(matrix)
        if backend == "gram":
            left, work = _gram_factors(work, steps, schedule)
            work = left @ work
        else:
            # Keep the legacy order of operations on the default path.
            for _ in range(steps):
                gram = work @ work.mT
                polynomial = _B * gram + _C * (gram @ gram)
                work = _A * work + polynomial @ work
        return work.mT if matrix.size(-2) > matrix.size(-1) else work


def _add_gram_update_(
    parameter: Tensor, direction: Tensor, steps: int, restarts: tuple[int, ...],
    *, decay: float, scale: float,
) -> None:
    """Fuse the final rectangular product with a same-dtype Muon update.

    Used under no_grad with FP32 or FP64 weights. A tall parameter stores
    the transposed product, so reverse the factors instead of transposing
    the parameter in place. NorMuon needs the actual product for row norms.
    """
    with torch.autocast(device_type=parameter.device.type, enabled=False):
        left, work = _gram_factors(_normalized(direction), steps, restarts)
        if parameter.size(0) > parameter.size(1):
            parameter.addmm_(work.mT, left.mT, beta=decay, alpha=scale)
        else:
            parameter.addmm_(left, work, beta=decay, alpha=scale)
