"""An explicit fill-drain pipeline for sequential single-tensor stages."""

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor, nn


def pipeline_backward(
    stage: nn.Module, inputs: Tensor, targets: Tensor, criterion: Callable[[Tensor, Tensor], Tensor],
    *, microbatches: int, input_shape: tuple[int, ...] | None = None, group=None,
) -> Tensor:
    """Accumulate gradients for one batch using point-to-point activation exchange.

    Each rank owns a consecutive stage. The first rank consumes inputs; the
    final rank computes a mean-reduced scalar objective. Provide matching
    batches on every rank. Intermediate activations must share the floating
    dtype and device of inputs; input_shape omits the microbatch dimension.
    A stage may change hidden width if the next stage specifies input_shape.

    Forward drains in reverse order during backward. Retained activations
    scale with the microbatch count. Caller controls zero_grad and step.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    if inputs.size(0) != targets.size(0) or not 1 <= microbatches <= inputs.size(0):
        raise ValueError("Expected aligned batches and a valid number of microbatches")
    if not inputs.is_floating_point():
        raise TypeError("Pipeline stage inputs must be floating point")

    def peer(index: int) -> int:
        return index if group is None else dist.get_global_rank(group, index)

    batches = inputs.tensor_split(microbatches)
    labels = targets.tensor_split(microbatches)
    saved = []
    total = inputs.new_zeros((), dtype=torch.float32)
    for batch, target in zip(batches, labels):
        if rank == 0:
            incoming = batch
        else:
            shape = batch.shape[1:] if input_shape is None else input_shape
            incoming = inputs.new_empty((batch.size(0), *shape))
            dist.recv(incoming, src=peer(rank - 1), group=group)
            incoming.requires_grad_()
        result = stage(incoming)
        if rank == size - 1:
            objective = criterion(result, target) * (batch.size(0) / inputs.size(0))
            total.add_(objective.detach().float())
            saved.append((incoming, objective))
        else:
            dist.send(result.detach().contiguous(), dst=peer(rank + 1), group=group)
            saved.append((incoming, result))

    for incoming, output in reversed(saved):
        if rank == size - 1:
            output.backward()
        else:
            gradient = output.new_empty(output.shape)
            dist.recv(gradient, src=peer(rank + 1), group=group)
            output.backward(gradient)
        if rank > 0:
            dist.send(incoming.grad.contiguous(), dst=peer(rank - 1), group=group)
    dist.broadcast(total, src=peer(size - 1), group=group)
    return total
