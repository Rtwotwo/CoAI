"""Optimizer-state partitioning for replicated dense models."""

from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer


class ZeroStage1:
    """Partition optimizer state by parameter while keeping model replicas synchronized.

    Assign large tensors first to the least-loaded rank. All ranks must supply
    identical parameter order and initial values. Gradients are averaged across
    data ranks, missing local gradients count as zero, and globally unused
    parameters are skipped. No gradient or parameter sharding is claimed.
    """

    def __init__(
        self, parameters: Iterable[nn.Parameter], optimizer: type[Optimizer] = torch.optim.AdamW,
        *, group=None, **options,
    ):
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        if len(self.parameters) < self.world or len(set(self.parameters)) != len(self.parameters):
            raise ValueError("Each rank needs a unique parameter and a consistent ownership plan")
        self.owners = [0] * len(self.parameters)
        loads = [0] * self.world
        order = sorted(range(len(self.parameters)), key=lambda index: -self.parameters[index].numel())
        for index in order:
            owner = min(range(self.world), key=loads.__getitem__)
            self.owners[index] = owner
            loads[owner] += self.parameters[index].numel()
        owned = [param for param, owner in zip(self.parameters, self.owners) if owner == self.rank]
        self.local_optimizer = optimizer(owned, **options)

    def zero_grad(self) -> None:
        """Clear all replica gradients, not just the locally owned optimizer subset."""
        for parameter in self.parameters:
            parameter.grad = None

    @torch.no_grad()
    def step(self) -> None:
        """Synchronize dense gradients, update owned parameters and broadcast their new values."""
        status = torch.tensor(
            [0 if param.grad is None else (1 if param.grad.layout == torch.strided else 2)
             for param in self.parameters],
            dtype=torch.int32, device=self.parameters[0].device,
        )
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        presence = status.tolist()
        if 2 in presence:
            raise ValueError("ZeroStage1 supports dense gradients only")
        for active, parameter in zip(presence, self.parameters):
            if not active:
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad, group=self.group)
            parameter.grad.div_(self.world)
        self.local_optimizer.step()
        for parameter, owner in zip(self.parameters, self.owners):
            source = owner if self.group is None else dist.get_global_rank(self.group, owner)
            dist.broadcast(parameter, src=source, group=self.group)

    def state_dict(self) -> dict:
        """Return this rank's shard. Save every shard for a resumable job."""
        return {
            "rank": self.rank, "world": self.world, "owners": self.owners.copy(),
            "shapes": [tuple(param.shape) for param in self.parameters],
            "optimizer": self.local_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Require the same rank, shape order and partition as the source run."""
        if (state["rank"], state["world"], state["owners"], state["shapes"]) != (
            self.rank, self.world, self.owners, [tuple(param.shape) for param in self.parameters],
        ):
            raise ValueError("Incompatible optimizer shard")
        self.local_optimizer.load_state_dict(state["optimizer"])
