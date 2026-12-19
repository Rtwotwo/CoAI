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


def validate_chunk_batch(value: int | None) -> None:
    """Reject invalid tuning options before the first token reaches a layer."""
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("chunks_per_batch must be a positive integer or None")


def _batch_width(
    query: Tensor, value: Tensor, decay: Tensor, chunk_size: int, requested: int | None,
) -> int:
    """Limit the largest individual pair, projection or carry tensor in automatic mode.

    The 16 MiB target applies to one FP32 array. Other arrays, autograd
    history and library workspaces also consume memory. A single chunk can
    exceed the target. Explicit scheduling gives the caller control when
    benchmarking a particular shape.
    """
    validate_chunk_batch(requested)
    if requested is not None:
        return requested
    keys, values = query.size(-1), value.size(-1)
    cells = max(chunk_size ** 2 * decay.size(-1), chunk_size * (keys + values), keys * values)
    bytes_per_chunk = query.size(0) * query.size(2) * cells * 4
    return max(1, min(16, (16 << 20) // bytes_per_chunk))


def _intra_chunk(rows, keys, gates):
    """Build the strictly causal innovation system and inclusive read coefficients.

    Inputs use [batch * heads, chunks, time, channels]. A write at j is
    multiplied by gates j+1 through i before the read at i. Products preserve
    the derivative at an exact zero gate, where a masked log difference
    would incorrectly disconnect the gate from earlier writes.
    """
    count = rows.size(-2)
    index = torch.arange(count, device=rows.device)
    past = index[:, None] > index
    intervals = torch.where(past[..., None], gates.unsqueeze(-2), 1.)
    if gates.size(-1) == 1:
        # A scalar head decay factors out of each dot product. Only the
        # lower triangle contributes to the read or innovation system.
        weights = intervals.squeeze(-1).cumprod(-2)
        influence = (keys @ keys.transpose(-1, -2)) * weights
        read = (rows @ keys.transpose(-1, -2)) * weights
        final_keys = keys * weights[..., -1, :, None]
    else:
        # Start each source's product at its key instead of one. This
        # avoids storing both a channel-wise decay matrix and decayed keys.
        # The diagonal belongs to this private workspace, never to a caller.
        intervals.diagonal(dim1=-3, dim2=-2).copy_(keys.transpose(-1, -2))
        sources = intervals.cumprod(-3)
        # Contract both queries and erase addresses with the same sources
        # without allocating a separate product for every pair and channel.
        products = torch.stack((rows, keys), dim=-2) @ sources.transpose(-1, -2)
        read, influence = products.unbind(-2)
        final_keys = sources[..., -1, :, :].clone()
    return influence.tril(-1), read.tril(), final_keys.transpose(-1, -2)


def _solve_chunks(rows, keys, targets, gates, rates, state):
    """Factor all independent systems before propagating boundary states.

    With L the unit lower triangular innovation system and S the incoming
    memory, the writes satisfy L W = beta * (V - retained_keys @ S).
    Solving for both right-hand sides at once gives W = U - P @ S.
    Only this small correction and the final memory update are sequential.
    The query readout for all chunks is a second group of batched products.
    """
    influence, read, final_keys = _intra_chunk(rows, keys, gates)
    retained = gates.cumprod(-2)
    projections = retained * keys
    # The unit diagonal is implicit. A strictly lower triangle is sufficient
    # for both the forward solver and its gradient with respect to L.
    system = rates * influence
    if rows.size(1) == 1:
        # With one chunk the incoming state is known. Avoid an extra K
        # columns in the triangular solve, especially for a short tail.
        incoming = state.unsqueeze(1)
        rhs = rates * (targets - projections @ incoming)
        writes = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        state = retained[:, 0, -1, :, None] * state + final_keys[:, 0] @ writes[:, 0]
    else:
        rhs = rates * torch.cat((targets, projections), dim=-1)
        solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        values, corrections = solved.split((targets.size(-1), keys.size(-1)), dim=-1)
        initial, updates = [], []
        # Feed each boundary state to the next chunk without materializing
        # dense K-by-K transitions. Every update remains differentiable.
        parts = (values, corrections, retained[..., -1, :, None], final_keys)
        for value, correction, retention, addresses in zip(*(x.unbind(1) for x in parts), strict=True):
            initial.append(state)
            write = torch.baddbmm(value, correction, state, alpha=-1.)
            updates.append(write)
            state = torch.baddbmm(retention * state, addresses, write)
        incoming = torch.stack(initial, dim=1)
        writes = torch.stack(updates, dim=1)
    return (rows * retained) @ incoming + read @ writes, state


def chunk_delta_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    chunk_size: int = 32,
    chunks_per_batch: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply a chunked gated delta recurrence with batched triangular solves.

    Args:
        query: Scaled read addresses [B, T, H, K].
        key: Write addresses [B, T, H, K].
        value: Write targets [B, T, H, V].
        decay: Multiplicative retention [B, T, H, 1] or [B, T, H, K].
        beta: Update rates [B, T, H, 1].
        state: Optional incoming memory [B, H, K, V] with its gradient history.
        chunk_size: Maximum length of a local triangular system.
        chunks_per_batch: Number of adjacent systems to factor together.
            None selects a shape-dependent schedule. One minimizes the live
            chunk count. The final partial chunk never needs padding.

    Returns:
        Outputs [B, T, H, V] in the query dtype and a new FP32 memory.
        Computation uses FP32 even inside a mixed-precision training step.

    References:
        https://arxiv.org/abs/2412.06464
        https://arxiv.org/abs/2510.26692
        https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule
        https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda
        Independent PyTorch formulation tested on PyTorch 2.5.1 and 2.14.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected a positive integer chunk length")
    state = _validate(query, key, value, decay, beta, state)
    batch, time, heads, _ = query.shape
    group = _batch_width(query, value, decay, chunk_size, chunks_per_batch)
    state = state.flatten(0, 1)
    outputs = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        start = 0
        while start < time:
            width = min(time - start, chunk_size)
            count = min((time - start) // width, group)
            stop = start + count * width
            inputs = (
                x[:, start:stop].transpose(1, 2).reshape(batch * heads, count, width, x.size(-1)).float()
                for x in (query, key, value, decay, beta)
            )
            output, state = _solve_chunks(*inputs, state)
            outputs.append(output.flatten(1, 2))
            start = stop
    combined = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
    return combined.unflatten(0, (batch, heads)).transpose(1, 2).to(query.dtype), state.unflatten(0, (batch, heads))


class DeltaAttention(nn.Module):
    """KDA-style channel decay or Gated DeltaNet-style scalar head decay."""

    def __init__(self, dim: int, heads: int, channelwise: bool = True, chunk_size: int = 0,
                 *, chunks_per_batch: int | None = None):
        super().__init__()
        if heads < 1 or dim % heads or chunk_size < 0:
            raise ValueError("Expected positive heads dividing dim")
        self.heads, self.width = heads, dim // heads
        validate_chunk_batch(chunks_per_batch)
        self.chunk_size = chunk_size
        self.chunks_per_batch = chunks_per_batch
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
            mixed, memory = chunk_delta_scan(*args, chunk_size=self.chunk_size,
                                             chunks_per_batch=self.chunks_per_batch)
        else:
            mixed, memory = delta_scan(*args)
        if cache is not None:
            cache.current["memory"] = memory
        hidden = self.norm(mixed.to(inputs.dtype)).flatten(2)
        return self.output(hidden * silu(self.gate(inputs)))
