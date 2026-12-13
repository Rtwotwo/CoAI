"""Mamba-2 structured state space duality in differentiable PyTorch.

The scalar transition per head permits two exact evaluations of one linear
recurrence. The reference scan advances one time step at a time. The chunked
path contracts a causal matrix inside each tile and carries a fixed-size
matrix across tiles. Both accept the same nonzero incoming state.

Reference: https://arxiv.org/abs/2405.21060
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache_utils import LayerCache


def _inputs(x: Tensor, log_decay: Tensor, write: Tensor, read: Tensor, initial: Tensor | None):
    """Expand grouped B and C coefficients and select an accumulation dtype."""
    if x.ndim != 4 or not x.numel() or log_decay.shape != x.shape[:3]:
        raise ValueError("Expected x [B,T,H,P] and log_decay [B,T,H]")
    batch, time, heads, width = x.shape
    if write.ndim != 4 or write.shape != read.shape or write.shape[:2] != (batch, time):
        raise ValueError("Expected matching B and C of shape [B,T,G,N]")
    groups, state_dim = write.shape[2:]
    if not groups or not state_dim or heads % groups:
        raise ValueError("Each coefficient group needs the same number of heads")
    shape = (batch, heads, width, state_dim)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if initial is None:
        initial = x.new_zeros(shape, dtype=dtype)
    if initial.shape != shape:
        raise ValueError("Initial state must be [B,H,P,N]")
    if any(t.device != x.device or not t.is_floating_point() for t in (x, write, read, log_decay, initial)):
        raise ValueError("Use floating tensors on one device")
    repeat = heads // groups
    b = write.to(dtype).repeat_interleave(repeat, dim=2)
    c = read.to(dtype).repeat_interleave(repeat, dim=2)
    return x.to(dtype), log_decay.to(dtype), b, c, initial.to(dtype)


def recurrent_ssd(
    x: Tensor,
    log_decay: Tensor,
    write: Tensor,
    read: Tensor,
    initial: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate a discretized selective scan as a direct causal recurrence.

    x already includes the input step size. Each new state is the decayed
    preceding matrix plus an outer product. The read includes that new write.
    """
    values, decay, b, c, memory = _inputs(x, log_decay, write, read, initial)
    outputs = []
    for i in range(x.size(1)):
        retain = decay[:, i].exp()[..., None, None]
        memory = retain * memory + values[:, i, :, :, None] * b[:, i, :, None, :]
        outputs.append((memory * c[:, i, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1).to(x.dtype), memory


def _segment_decay(log_decay: Tensor) -> Tensor:
    """Build a lower triangular matrix with entry exp(sum(a[j+1:i+1])).

    The diagonal equals one. A masked cumulative sum avoids subtracting
    nearly equal large negative prefixes when early tokens decay rapidly.
    """
    length = log_decay.size(-1)
    index = torch.arange(length, device=log_decay.device)
    below = index[:, None] > index[None, :]
    terms = log_decay.unsqueeze(-1).expand(*log_decay.shape, length)
    sums = terms.masked_fill(~below, 0).cumsum(-2)
    return sums.masked_fill(below.T, -torch.inf).exp()


def chunked_ssd(
    x: Tensor,
    log_decay: Tensor,
    write: Tensor,
    read: Tensor,
    initial: Tensor | None = None,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Run exact within-chunk contractions with a possibly short final tile.

    Inputs have the same semantics as recurrent_ssd. Only the incoming and
    outgoing [B,H,P,N] states cross tile boundaries. No padding contributes
    to the returned state. Quadratic intermediates are local to a tile.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Chunk size must be positive")
    values, decay, b, c, memory = _inputs(x, log_decay, write, read, initial)
    outputs = []
    for start in range(0, x.size(1), chunk_size):
        stop = start + chunk_size
        block = values[:, start:stop].transpose(1, 2)
        rates = decay[:, start:stop].transpose(1, 2)
        key = b[:, start:stop].transpose(1, 2)
        query = c[:, start:stop].transpose(1, 2)
        weights = _segment_decay(rates)
        prefix = rates.cumsum(-1).exp()

        # Local writes and the incoming state contribute linearly to each read.
        local = ((query @ key.transpose(-2, -1)) * weights) @ block
        history = (query @ memory.transpose(-2, -1)) * prefix.unsqueeze(-1)
        outputs.append((local + history).transpose(1, 2))

        # The last row contains the decay from every write to the tile end.
        tail = block * weights[..., -1, :, None]
        memory = memory * prefix[..., -1, None, None] + tail.transpose(-2, -1) @ key
    return torch.cat(outputs, dim=1).to(x.dtype), memory


class Mamba2Mixer(nn.Module):
    """Input-dependent grouped state matrices with depthwise local convolution.

    A head shares one decay scalar across its feature channels. The causal
    convolution operates on X, B and C together. Its raw input tail and the
    final matrix state are the only persistent tensors required for decoding.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        state_dim: int = 32,
        expansion: int = 2,
        groups: int = 1,
        kernel_size: int = 4,
        chunk_size: int = 32,
    ):
        super().__init__()
        sizes = (dim, heads, state_dim, expansion, groups, kernel_size, chunk_size)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Mixer dimensions must be positive integers")
        inner = dim * expansion
        if inner % heads or heads % groups:
            raise ValueError("Invalid head width or coefficient grouping")
        self.dim = dim
        self.heads = heads
        self.inner = inner
        self.groups = groups
        self.state_dim = state_dim
        self.width = inner // heads
        self.chunk_size = chunk_size
        self.kernel_size = kernel_size
        self.conv_dim = inner + 2 * state_dim * groups
        self.input = nn.Linear(dim, inner + self.conv_dim + heads, bias=False)
        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size, groups=self.conv_dim)
        self.output = nn.Linear(inner, dim, bias=False)

        # Parameterize positive step sizes through inverse softplus and
        # negative transitions through a log magnitude for stable training.
        dt = torch.empty(heads).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.log_rate = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        self.skip = nn.Parameter(torch.ones(heads))
        self.gain = nn.Parameter(torch.ones(inner))

    def _convolve(self, raw: Tensor, cache: LayerCache | None) -> Tensor:
        raw = raw.transpose(1, 2)
        span = self.kernel_size - 1
        shape = (raw.size(0), self.conv_dim, span)
        if cache is not None and cache.offset:
            tail = cache.previous.get("conv")
            if tail is None or tail.shape != shape or tail.dtype != raw.dtype:
                raise ValueError("Missing or incompatible Mamba-2 convolution history")
        else:
            tail = raw.new_zeros(shape)
        padded = torch.cat((tail, raw), dim=2)
        if cache is not None:
            cache.current["conv"] = padded[:, :, padded.size(2) - span:].clone()
        return F.silu(self.conv(padded)).transpose(1, 2)

    def forward(self, states: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Consume an arbitrary nonempty suffix while preserving the source snapshot."""
        if states.ndim != 3 or not states.numel() or states.size(-1) != self.dim:
            raise ValueError("Expected nonempty [batch,time,dim] inputs")
        z, raw, steps = self.input(states).split((self.inner, self.conv_dim, self.heads), -1)
        features = self._convolve(raw, cache)
        size = self.groups * self.state_dim
        x, b, c = features.split((self.inner, size, size), dim=-1)
        x = x.unflatten(-1, (self.heads, self.width))
        b = b.unflatten(-1, (self.groups, self.state_dim))
        c = c.unflatten(-1, (self.groups, self.state_dim))
        dtype = torch.float64 if states.dtype == torch.float64 else torch.float32
        dt = F.softplus(steps.to(dtype) + self.dt_bias.to(dtype))
        decay = -dt * self.log_rate.to(dtype).exp()
        previous = None
        if cache is not None and cache.offset:
            previous = cache.previous.get("ssd")
            if previous is None:
                raise ValueError("Missing Mamba-2 matrix state")
        args = (x.to(dtype) * dt.unsqueeze(-1), decay, b, c, previous)
        if states.size(1) == 1:
            out, memory = recurrent_ssd(*args)
        else:
            out, memory = chunked_ssd(*args, chunk_size=self.chunk_size)
        if cache is not None:
            cache.current["ssd"] = memory
        mixed = out + x.to(dtype) * self.skip.to(dtype)[:, None]
        gated = mixed.flatten(2) * F.silu(z.to(dtype))
        # Normalize independently within each coefficient group.
        grouped = gated.unflatten(-1, (self.groups, self.inner // self.groups))
        normed = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-5)
        return self.output((normed.flatten(2) * self.gain).to(z.dtype))
