"""Dynamic multi-stream residual connections with constrained mixing."""

import math

import torch
from torch import Tensor, nn

from .layers import RMSNorm


def sinkhorn(logits: Tensor, iterations: int = 20) -> Tensor:
    """Project square log-scores toward a doubly stochastic mixing matrix.

    Alternate row and column normalization in log space to avoid overflow.
    Finite iterations give an approximation; convergence depends on the
    magnitude of the input logits. The final pass normalizes columns.
    """
    if iterations < 1 or logits.ndim < 2 or logits.size(-1) != logits.size(-2):
        raise ValueError("Expected square matrices and at least one Sinkhorn iteration")
    work = logits if logits.dtype == torch.float64 else logits.float()
    for _ in range(iterations):
        work = work - work.logsumexp(dim=-1, keepdim=True)
        work = work - work.logsumexp(dim=-2, keepdim=True)
    return work.exp()


class HyperConnection(nn.Module):
    """Read, transport and write multiple residual streams around a single branch.

    Inputs have shape [batch, time, streams, dim]. A learned per-token read
    reduces the streams to one branch input. A Sinkhorn-normalized transport
    matrix mixes the bypass. Independent write coefficients redistribute
    the single branch output, without multiplying attention or FFN width.
    """

    def __init__(self, dim: int, streams: int, iterations: int = 20):
        super().__init__()
        if streams < 2 or min(dim, iterations) < 1:
            raise ValueError("Multi-stream residuals need at least two streams")
        self.dim, self.streams, self.iterations = dim, streams, iterations
        self.norm = RMSNorm(dim * streams)
        self.projection = nn.Linear(dim * streams, streams * (2 + streams), bias=False)
        self.strength = nn.Parameter(torch.full((3,), 0.01))
        self.read_bias = nn.Parameter(torch.full((streams,), -math.log(streams - 1)))
        self.write_bias = nn.Parameter(torch.zeros(streams))
        self.transport_bias = nn.Parameter(2.0 * torch.eye(streams))

    def coefficients(self, streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return read weights, write weights and the residual transport matrix."""
        if streams.shape[-2:] != (self.streams, self.dim):
            raise ValueError("Input does not match the configured stream geometry")
        scores = self.projection(self.norm(streams.flatten(-2))).float()
        read, write, mix = scores.split((self.streams, self.streams, self.streams ** 2), dim=-1)
        read = (read * self.strength[0] + self.read_bias).sigmoid()
        write = 2 * (write * self.strength[1] + self.write_bias).sigmoid()
        mix = mix.unflatten(-1, (self.streams, self.streams))
        transport = sinkhorn(mix * self.strength[2] + self.transport_bias, self.iterations)
        return read, write, transport

    def forward(self, streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Prepare a branch input, mixed bypass and broadcastable output weights."""
        read, write, transport = self.coefficients(streams)
        with torch.autocast(device_type=streams.device.type, enabled=False):
            merged = (streams.float() * read.unsqueeze(-1)).sum(-2)
            bypass = transport @ streams.float()
        return merged.to(streams.dtype), bypass.to(streams.dtype), write.to(streams.dtype).unsqueeze(-1)
