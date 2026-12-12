"""Column and row sharding for dense or gated feed-forward blocks."""

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as functional

from ..nn import FeedForward


class _ReplicatedInput(torch.autograd.Function):
    """Each output shard contributes only part of the gradient of a replicated input."""

    @staticmethod
    def forward(ctx, inputs, group):
        ctx.group = group
        return inputs

    @staticmethod
    def backward(ctx, gradient):
        total = gradient.contiguous().clone()
        dist.all_reduce(total, group=ctx.group)
        return total, None


class _SumPartials(torch.autograd.Function):
    """Reduce forward contributions and keep a single downstream gradient per shard."""

    @staticmethod
    def forward(ctx, inputs, group):
        result = inputs.contiguous().clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def _slice(tensor: Tensor, axis: int, group) -> Tensor:
    size = dist.get_world_size(group)
    if tensor.size(axis) % size:
        raise ValueError("Projection axis must divide evenly across tensor ranks")
    return tensor.detach().chunk(size, dim=axis)[dist.get_rank(group)].contiguous().clone()


class ColumnParallelLinear(nn.Module):
    """Shard output features; each rank sees the same input and returns local channels."""

    def __init__(self, layer: nn.Linear, group=None):
        super().__init__()
        self.group = group
        self.weight = nn.Parameter(_slice(layer.weight, 0, group), layer.weight.requires_grad)
        self.bias = None
        if layer.bias is not None:
            self.bias = nn.Parameter(_slice(layer.bias, 0, group), layer.bias.requires_grad)

    def forward(self, inputs: Tensor) -> Tensor:
        replicated = _ReplicatedInput.apply(inputs, self.group)
        return functional.linear(replicated, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Consume local input channels and reduce partial products before adding bias."""

    def __init__(self, layer: nn.Linear, group=None):
        super().__init__()
        self.group = group
        self.weight = nn.Parameter(_slice(layer.weight, 1, group), layer.weight.requires_grad)
        self.bias = None
        if layer.bias is not None:
            self.bias = nn.Parameter(layer.bias.detach().clone(), layer.bias.requires_grad)

    def forward(self, inputs: Tensor) -> Tensor:
        local = functional.linear(inputs, self.weight)
        output = _SumPartials.apply(local, self.group)
        return output if self.bias is None else output + self.bias


class TensorParallelFFN(nn.Module):
    """Shard both sides of an FFN around its local activation and optional gate.

    Construct all shards from identical, unmodified FeedForward weights.
    Run the same loss on every rank. Do not apply another data-parallel
    reduction across these already-sharded parameters.
    """

    def __init__(self, layer: FeedForward, group=None):
        super().__init__()
        self.up = ColumnParallelLinear(layer.up, group)
        self.gate = None if layer.gate is None else ColumnParallelLinear(layer.gate, group)
        self.activation = layer.activation
        self.down = RowParallelLinear(layer.down, group)

    def forward(self, inputs: Tensor) -> Tensor:
        local = self.activation(self.up(inputs))
        if self.gate is not None:
            local = local * self.gate(inputs)
        return self.down(local)
