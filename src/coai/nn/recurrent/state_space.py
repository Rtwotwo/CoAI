"""Input-selective state space dynamics and legacy linear attention imports."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ..cache import LayerCache
from ..attention.linear.feature_maps import LinearAttention, MemoryPattern
from .scans import affine_scan

__all__ = ["SelectiveStateSpace", "LinearAttention", "MemoryPattern"]


class SelectiveStateSpace(nn.Module):
    """Diagonal input-selective state transition with a causal convolution.

    Each expanded channel has its own stable continuous-time rates. Tokens
    choose the integration step and the input/output state vectors. The
    discretization uses exponential decay and a step-scaled input write.
    This is a readable reference, not a fused vendor kernel.
    """

    def __init__(
        self, dim: int, state_dim: int = 16, expansion: int = 2, *,
        convolution: int = 4, chunk_size: int = 32,
    ):
        super().__init__()
        if min(dim, state_dim, expansion, convolution, chunk_size) < 1:
            raise ValueError("State, channel, kernel and chunk widths must be positive")
        self.inner = dim * expansion
        self.state_dim, self.chunk_size = state_dim, chunk_size
        self.tail = convolution - 1
        self.rank = max(1, math.ceil(dim / 16))
        self.input = nn.Linear(dim, 2 * self.inner, bias=False)
        self.convolution = nn.Conv1d(self.inner, self.inner, convolution, groups=self.inner)
        self.condition = nn.Linear(self.inner, self.rank + 2 * state_dim, bias=False)
        self.step = nn.Linear(self.rank, self.inner)
        self.skip = nn.Parameter(torch.ones(self.inner))
        initial = torch.arange(1, state_dim + 1, dtype=torch.float32).log()
        self.log_rates = nn.Parameter(initial.repeat(self.inner, 1))
        self.output = nn.Linear(self.inner, dim, bias=False)
        with torch.no_grad():
            times = torch.empty(self.inner).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.step.bias.copy_(times.expm1().log())

    def _local(self, stream: Tensor, cache: LayerCache | None) -> Tensor:
        """Prepend a fixed-size convolution tail, including left padding for short prompts."""
        channels = stream.transpose(1, 2)
        if self.tail:
            if cache is not None and cache.offset:
                channels = torch.cat((cache.previous["tail"], channels), dim=-1)
            else:
                channels = functional.pad(channels, (self.tail, 0))
            if cache is not None:
                cache.current["tail"] = channels[..., -self.tail:].clone()
        return functional.silu(self.convolution(channels).transpose(1, 2))

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Compute per-channel recurrence in FP32 and return a residual update."""
        stream, gate = self.input(inputs).chunk(2, -1)
        stream = self._local(stream, cache)
        steps, writes, reads = self.condition(stream).split(
            (self.rank, self.state_dim, self.state_dim), dim=-1
        )
        delta = functional.softplus(self.step(steps).float())
        rates = -self.log_rates.float().exp()
        memory = None if cache is None else cache.previous.get("memory")
        outputs = []
        for start in range(0, inputs.size(1), self.chunk_size):
            span = slice(start, start + self.chunk_size)
            elapsed = delta[:, span]
            signal = stream[:, span].float()
            decay = (elapsed.unsqueeze(-1) * rates).exp()
            update = (elapsed * signal).unsqueeze(-1) * writes[:, span].float().unsqueeze(2)
            states = affine_scan(decay, update, memory)
            observed = (states * reads[:, span].float().unsqueeze(2)).sum(-1)
            outputs.append(observed + self.skip.float() * signal)
            memory = states[:, -1].clone()
        if cache is not None:
            cache.current["memory"] = memory
        mixed = torch.cat(outputs, 1).to(gate.dtype) * functional.silu(gate)
        return self.output(mixed)
