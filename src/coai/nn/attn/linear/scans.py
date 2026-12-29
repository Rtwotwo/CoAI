"""Inclusive affine scans and causal feature-map attention in batch-first layout."""
# Causal kernel attention, https://arxiv.org/abs/2006.16236

import torch
from torch import Tensor


def affine_scan(decay: Tensor, update: Tensor, state: Tensor | None = None) -> Tensor:
    """Evaluate a sequence of diagonal affine maps by parallel prefix composition.

    Each input represents state[t] = decay[t] * state[t-1] + update[t].
    The trailing decay axes may broadcast over update, for example when one
    forget gate controls an entire value vector. Initial state has no time
    dimension. All output states, including the last one, are returned.

    Composition is associative: a later pair (b, y) applied after (a, x)
    becomes (b * a, y + b * x). Doubling the span every round avoids dividing
    by products of gates and remains well defined for an exact zero gate.
    The reference uses logarithmic dependency depth and O(T log T) work.
    Call it on bounded chunks for long sequences.
    """
    if update.ndim < 2 or update.ndim != decay.ndim or update.shape[:2] != decay.shape[:2]:
        raise ValueError("Decay and update require matching batch and time axes")
    if not update.size(1) or any(
        gate not in (1, width) for gate, width in zip(decay.shape[2:], update.shape[2:])
    ):
        raise ValueError("Invalid decay layout or empty time axis")
    if state is not None and state.shape != update[:, 0].shape:
        raise ValueError("Initial state must match a single time slice")
    product, total = decay, update
    span = 1
    while span < update.size(1):
        later = product[:, span:]
        composed = total[:, span:] + later * total[:, :-span]
        total = torch.cat((total[:, :span], composed), dim=1)
        product = torch.cat((product[:, :span], later * product[:, :-span]), dim=1)
        span *= 2
    if state is not None:
        total = total + product * state.unsqueeze(1)
    return total


def linear_attention(
    query: Tensor, key: Tensor, value: Tensor, *,
    decay: Tensor | None = None, memory: Tensor | None = None,
    normalize: bool = True, chunk_size: int = 32, eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Accumulate key-value outer products and read them with current queries.

    Args:
        query: [batch, time, heads, key_width] features.
        key: Matching address features. For normalized attention both sets
            of features should be nonnegative.
        value: [batch, time, heads, value_width] payloads.
        decay: Optional multiplicative factors per key channel or per head.
        memory: Previous [batch, heads, key_width, value_width + normalize] state.
        normalize: Include a unit payload to track the denominator recursively.
        chunk_size: Maximum number of outer products assembled per iteration.
        eps: Floor on the read normalization denominator.

    Returns:
        Sequence of reads and the compact final state. This is kernel
        attention, not an exact implementation of the exponential softmax.
    """
    if query.ndim != 4 or query.shape != key.shape or value.shape[:-1] != query.shape[:-1]:
        raise ValueError("Expected aligned query, key and value features")
    if min(chunk_size, query.size(1), value.size(-1)) < 1 or eps <= 0:
        raise ValueError("Invalid chunk size, sequence size, value width or epsilon")
    if decay is not None and decay.shape not in (key.shape, (*key.shape[:-1], 1)):
        raise ValueError("Expected scalar or channelwise decay per head")
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    expected = (key.size(0), key.size(2), key.size(3), value.size(3) + int(normalize))
    if memory is not None and memory.shape != expected:
        raise ValueError("Incompatible memory shape or normalization convention")
    outputs = []
    for start in range(0, query.size(1), chunk_size):
        span = slice(start, start + chunk_size)
        payload = value[:, span].to(dtype)
        if normalize:
            payload = torch.cat((payload, torch.ones_like(payload[..., :1])), dim=-1)
        updates = key[:, span].to(dtype).unsqueeze(-1) * payload.unsqueeze(-2)
        if decay is None:
            states = updates.cumsum(1)
            if memory is not None:
                states = states + memory.unsqueeze(1)
        else:
            states = affine_scan(decay[:, span].to(dtype).unsqueeze(-1), updates, memory)
        read = (query[:, span].to(dtype).unsqueeze(-1) * states).sum(-2)
        if normalize:
            read = read[..., :-1] / read[..., -1:].clamp_min(eps)
        outputs.append(read.to(value.dtype))
        memory = states[:, -1].clone()
    return torch.cat(outputs, dim=1), memory
