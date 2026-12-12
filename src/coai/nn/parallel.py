"""Variable-size expert dispatch over an explicitly supplied process group."""

import torch
import torch.distributed as distributed
from torch import Tensor, nn


class _Exchange(torch.autograd.Function):
    """Send contiguous rank segments; reverse the communication in backward."""

    @staticmethod
    def forward(ctx, inputs, receive, send, group):
        ctx.receive, ctx.send, ctx.group = receive, send, group
        output = inputs.new_empty((sum(receive), *inputs.shape[1:]))
        distributed.all_to_all_single(output, inputs.contiguous(), receive, send, group=group)
        return output

    @staticmethod
    def backward(ctx, gradient):
        inputs = gradient.new_empty((sum(ctx.send), *gradient.shape[1:]))
        distributed.all_to_all_single(
            inputs, gradient.contiguous(), ctx.send, ctx.receive, group=ctx.group
        )
        return inputs, None, None, None


def local_experts(
    inputs: Tensor,
    assignments: Tensor,
    experts: nn.ModuleList,
) -> Tensor:
    """Run each assigned row once, preserving an autograd edge on empty ranks."""
    outputs = inputs * 0
    for index, expert in enumerate(experts):
        rows = torch.where(assignments == index)[0]
        if rows.numel():
            result = expert(inputs.index_select(0, rows))
            outputs.index_copy_(0, rows, result.to(inputs.dtype))
    return outputs


def dispatch(
    tokens: Tensor,
    indices: Tensor,
    weights: Tensor,
    experts: nn.ModuleList,
    group: distributed.ProcessGroup | None,
) -> Tensor:
    """Gather, evaluate and reduce sparse token-expert pairs without capacity drops.

    Global expert numbers are contiguous by owner rank. Outgoing pairs are
    sorted by owner, exchanged, processed, then sent back in the original
    within-rank order. Router gradients stay on the source rank.
    """
    active = indices.size(1)
    assignments = indices.flatten()
    if group is None:
        expanded = tokens.repeat_interleave(active, dim=0)
        results = local_experts(expanded, assignments, experts)
    else:
        world = distributed.get_world_size(group)
        owners = assignments // len(experts)
        order = owners.argsort()
        send_sizes = torch.bincount(owners, minlength=world)
        receive_sizes = torch.empty_like(send_sizes)
        distributed.all_to_all_single(receive_sizes, send_sizes, group=group)
        send, receive = send_sizes.tolist(), receive_sizes.tolist()
        outgoing = tokens.index_select(0, order // active)
        local_ids = assignments[order].remainder(len(experts))
        incoming_ids = _Exchange.apply(local_ids, receive, send, group)
        # All ranks must participate in reverse exchange even for frozen inputs.
        if torch.is_grad_enabled() and not outgoing.requires_grad:
            outgoing.requires_grad_()
        incoming = _Exchange.apply(outgoing, receive, send, group)
        evaluated = local_experts(incoming, incoming_ids, experts)
        returned = _Exchange.apply(evaluated, send, receive, group)
        results = returned.index_select(0, order.argsort())
    combined = results.unflatten(0, (-1, active)) * weights.unsqueeze(-1)
    return combined.sum(1).to(tokens.dtype)
