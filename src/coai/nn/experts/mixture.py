"""Sparse feed-forward routing with an optional shared expert."""

import torch.distributed as distributed
from torch import Tensor, nn

from ..layers import Activation, FeedForward
from .parallel import dispatch
from .router import RouterConfig, Routing, TopKRouter


class MixtureOfExperts(nn.Module):
    """Route tokens to the highest-scoring experts without capacity drops.

    The router uses full softmax probabilities for top-1 to retain gradients.
    With multiple active experts, selected weights are normalized to sum to
    one. A shared expert, if enabled, processes every token independently.
    """

    def __init__(self, dim: int, hidden_dim: int, experts: int, active: int,
                 activation: Activation = "swiglu", shared: bool = False, *,
                 routing: RouterConfig = RouterConfig(),
                 group: distributed.ProcessGroup | None = None, gate_shared: bool = False):
        super().__init__()
        if not 1 <= active <= experts:
            raise ValueError("Expected 1 <= active <= experts")
        self.active = active
        self.group = group
        world = distributed.get_world_size(group) if group is not None else 1
        if experts % world:
            raise ValueError("Expert count must divide evenly over participating ranks")
        self.router = TopKRouter(dim, experts, active, routing)
        self.experts = nn.ModuleList(
            FeedForward(dim, hidden_dim, activation) for _ in range(experts // world)
        )
        self.shared = FeedForward(dim, hidden_dim, activation) if shared else None
        if gate_shared and not shared:
            raise ValueError("A shared expert gate requires a shared expert")
        self.shared_gate = nn.Linear(dim, 1, bias=False) if gate_shared else None

    def forward(self, inputs: Tensor, *, diagnostics: list[Routing] | None = None) -> Tensor:
        """Gather each expert's tokens and scatter weighted outputs back."""
        tokens = inputs.reshape(-1, inputs.size(-1))
        routing = self.router(tokens)
        if diagnostics is not None:
            diagnostics.append(routing)
        result = dispatch(tokens, routing.indices, routing.weights, self.experts, self.group)
        if self.shared is not None:
            shared = self.shared(tokens)
            if self.shared_gate is not None:
                # The shared path is outside top-k competition. Its gate can
                # attenuate generic features without changing expert counts.
                shared = shared * self.shared_gate(tokens).sigmoid()
            result = result + shared
        return result.reshape_as(inputs)
