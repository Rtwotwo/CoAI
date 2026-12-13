"""Readable recurrent attention baselines using explicit state updates."""
# Gated DeltaNet reference: https://arxiv.org/abs/2412.06464

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize, silu, softplus

from ...cache import LayerCache
from ...layers import RMSNorm


def _validate(query: Tensor, key: Tensor, value: Tensor, decay: Tensor, beta: Tensor,
              state: Tensor | None) -> Tensor:
    """Validate the axes shared by the sequential and triangular solvers."""
    if query.ndim != 4 or query.shape != key.shape or min(query.shape) < 1:
        raise ValueError("Expected matching nonempty [batch, time, heads, width] queries and keys")
    if value.shape[:-1] != key.shape[:-1] or not value.size(-1) or beta.shape != (*key.shape[:-1], 1):
        raise ValueError("Value or scalar update gate has an inconsistent shape")
    if decay.shape not in (key.shape, beta.shape):
        raise ValueError("Use either one decay per head or one per key channel")
    shape = query.size(0), query.size(2), query.size(3), value.size(-1)
    if state is None:
        state = query.new_zeros(shape, dtype=torch.float32)
    if state.shape != shape:
        raise ValueError("Initial state must be a key-by-value matrix per head")
    for x in (query, key, value, beta, decay, state):
        if x.device != query.device or not x.is_floating_point():
            raise ValueError("Use floating inputs on one device")
    return state.float()


def delta_scan(query: Tensor, key: Tensor, value: Tensor, decay: Tensor,
               beta: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Apply the gated delta rule in [batch, time, heads, channels] layout.

    Decay is a multiplicative factor per key channel or per head. Beta is a
    scalar per head. The returned FP32 key-by-value memory can be passed into
    the next chunk without breaking the autograd graph.
    """
    state = _validate(query, key, value, decay, beta, state)
    outputs = []
    for step in range(query.size(1)):
        address = key[:, step].float().unsqueeze(-1)
        state = state * decay[:, step].float().unsqueeze(-1)
        # Erase the prediction at this address before writing the new value.
        error = value[:, step].float() - (state * address).sum(-2)
        state = state + address * (beta[:, step].float() * error).unsqueeze(-2)
        outputs.append((query[:, step].float().unsqueeze(-1) * state).sum(-2))
    return torch.stack(outputs, dim=1).to(query.dtype), state


def chunk_delta_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    chunk_size: int = 32,
) -> tuple[Tensor, Tensor]:
    """Solve the within-chunk delta recurrence as a unit triangular system.

    Let D(i,j) multiply forget gates from j+1 through i. A write at j
    contributes D(i,j) * key[j] times its innovation to the state at i.
    Each innovation depends only on earlier writes. Solving this strictly
    causal dependency in parallel replaces the token loop by one triangular
    solve per chunk. Only the final state crosses chunk boundaries.

    The explicit decay tensor uses O(batch * heads * chunk_size^2 * width)
    space. Small chunks are intentional; this is a native PyTorch reference.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected a positive integer chunk length")
    state = _validate(query, key, value, decay, beta, state)
    outputs = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        for start in range(0, query.size(1), chunk_size):
            rows, addresses, targets, gates, rates = (
                item[:, start:start + chunk_size].transpose(1, 2).float()
                for item in (query, key, value, decay, beta)
            )
            count = rows.size(2)
            identity = torch.eye(count, device=query.device, dtype=torch.float32)
            future = identity.new_ones((count, count)).triu(1).bool()
            # Prefix differences avoid division by tiny cumulative products.
            cumulative = gates.clamp_min(torch.finfo(torch.float32).tiny).log().cumsum(2)
            differences = cumulative.unsqueeze(3) - cumulative.unsqueeze(2)
            zeros = (gates == 0).int().cumsum(2)
            erased = zeros.unsqueeze(3) != zeros.unsqueeze(2)
            factors = differences.masked_fill(future[..., None] | erased, -torch.inf).exp()
            retained = gates.cumprod(2)
            # Scalar decay can be factored out of each dot product. This
            # avoids a quadratic tensor with an additional key-width axis.
            if gates.size(-1) == 1:
                weights = factors.squeeze(-1)
                influence = ((addresses @ addresses.transpose(-1, -2)) * weights).tril(-1)
                read = (rows @ addresses.transpose(-1, -2)) * weights
                final_keys = addresses * factors[:, :, -1]
            else:
                sources = addresses.unsqueeze(2) * factors
                influence = (addresses.unsqueeze(3) * sources).sum(-1).tril(-1)
                read = (rows.unsqueeze(3) * sources).sum(-1)
                final_keys = sources[:, :, -1]
            system = identity + rates * influence
            residual = targets - (retained * addresses) @ state
            writes = torch.linalg.solve_triangular(
                system, rates * residual, upper=False, unitriangular=True
            )
            outputs.append((rows * retained) @ state + read @ writes)
            state = retained[:, :, -1, :, None] * state + final_keys.transpose(-1, -2) @ writes
    return torch.cat(outputs, 2).transpose(1, 2).to(query.dtype), state


class DeltaAttention(nn.Module):
    """KDA-style channel decay or Gated DeltaNet-style scalar head decay."""

    def __init__(self, dim: int, heads: int, channelwise: bool = True, chunk_size: int = 0):
        super().__init__()
        if heads < 1 or dim % heads or chunk_size < 0:
            raise ValueError("Expected positive heads dividing dim")
        self.heads, self.width = heads, dim // heads
        self.chunk_size = chunk_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(3 * dim, 3 * dim, 4, groups=3 * dim, padding=3, bias=False)
        self.forget = nn.Linear(dim, dim if channelwise else heads)
        self.log_rate = nn.Parameter(torch.zeros(heads, 1))
        self.write = nn.Linear(dim, heads)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNorm(self.width)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Mix short causal convolutions with a persistent associative memory."""
        stream = self.qkv(inputs).transpose(1, 2)
        memory = None
        if cache is not None:
            memory = cache.previous.get("memory")
            if cache.offset:
                stream = torch.cat((cache.previous["tail"], stream), -1)
            cache.current["tail"] = stream[..., -3:].clone()
        projected = self.conv(stream)[..., :stream.size(-1)][..., -inputs.size(1):]
        query, key, value = silu(projected.transpose(1, 2)).unflatten(
            -1, (3, self.heads, self.width)
        ).unbind(2)
        decay = self.forget(inputs).unflatten(-1, (self.heads, -1)).float()
        decay = (-self.log_rate.float().exp() * softplus(decay)).exp()
        beta = self.write(inputs).sigmoid().unsqueeze(-1)
        args = (normalize(query.float(), dim=-1) * self.width ** -0.5,
                normalize(key.float(), dim=-1), value, decay, beta, memory)
        if self.chunk_size and inputs.size(1) > 1:
            mixed, memory = chunk_delta_scan(*args, chunk_size=self.chunk_size)
        else:
            mixed, memory = delta_scan(*args)
        if cache is not None:
            cache.current["memory"] = memory
        hidden = self.norm(mixed.to(inputs.dtype)).flatten(2)
        return self.output(hidden * silu(self.gate(inputs)))
