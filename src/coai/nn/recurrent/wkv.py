"""Channel-wise time mixing and a stable, streaming weighted key-value scan."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache import LayerCache


@dataclass(frozen=True)
class WKVState:
    """Sufficient statistics of the prefix, both shaped [batch, channels].

    The mean stores a normalized weighted sum. The second tensor is the
    logarithm of its normalizer. Keeping the pair avoids evaluating exp(k)
    directly, including when the raw key contains large positive entries.
    """

    mean: Tensor
    log_mass: Tensor


def wkv_scan(
    keys: Tensor,
    values: Tensor,
    decay: Tensor,
    bonus: Tensor,
    state: WKVState | None = None,
) -> tuple[Tensor, WKVState]:
    """Evaluate an RWKV-style exponentially decayed history.

    Args:
        keys: Per-channel log weights of shape [batch, time, channels].
        values: Features aligned with the log weights.
        decay: Nonnegative per-channel log penalty for each elapsed step.
        bonus: Per-channel bias applied only while reading the current token.
        state: Optional statistics returned by a previous nonempty chunk.

    Returns:
        The mixed values and differentiable statistics after the final row.
        The first token of a fresh sequence has no historical competitor.
        Its output is exactly its value regardless of the current bonus.
    """
    if keys.ndim != 3 or not keys.numel() or keys.shape != values.shape:
        raise ValueError("Expected nonempty aligned [batch, time, channels] projections")
    if not keys.is_floating_point() or keys.dtype != values.dtype:
        raise TypeError("Keys and values must use the same floating point type")
    if decay.shape != keys.shape[-1:] or bonus.shape != decay.shape:
        raise ValueError("Decay and bonus must have one entry per channel")
    if (decay < 0).any():
        raise ValueError("Decay penalties cannot be negative")
    dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    k, v = keys.to(dtype), values.to(dtype)
    decay, bonus = decay.to(dtype), bonus.to(dtype)
    output = []
    if state is None:
        mean, log_mass = v[:, 0], k[:, 0]
        output.append(mean)
        first = 1
    else:
        if any(item.shape != k[:, 0].shape or item.dtype != dtype or item.device != k.device
               for item in (state.mean, state.log_mass)):
            raise ValueError("Incompatible WKV state geometry, device or accumulation precision")
        mean, log_mass = state.mean, state.log_mass
        first = 0

    for step in range(first, keys.size(1)):
        key, value = k[:, step], v[:, step]
        # A softmax over two log masses is a sigmoid of their difference.
        # Read the instantaneous bonus without feeding it back into memory.
        mix = torch.sigmoid((key - log_mass) + bonus)
        output.append(torch.lerp(mean, value, mix))

        # Age the previous history once and write the unmodified current key.
        aged = log_mass - decay
        mean = torch.lerp(mean, value, torch.sigmoid(key - aged))
        log_mass = torch.logaddexp(aged, key)

    return torch.stack(output, dim=1).to(values.dtype), WKVState(mean, log_mass)


class RWKVTimeMix(nn.Module):
    """Mix each input with its predecessor, then gate the history read.

    Only the last raw input, the normalized mean and the log mass cross an
    append boundary. All three are batch-first, so DecoderCache.select can
    duplicate or reorder requests without any special handling. This is a
    time-mixing layer for the CoAI residual stack, not a vendor checkpoint.
    """

    def __init__(self, dim: int):
        super().__init__()
        if dim < 1:
            raise ValueError("Time mixing requires at least one channel")
        # Independent token-shift interpolation for key, value and receptance.
        self.mix_logits = nn.Parameter(torch.zeros(3, dim))
        self.raw_decay = nn.Parameter(torch.linspace(-5.0, 1.0, dim))
        self.bonus = nn.Parameter(torch.zeros(dim))
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Produce one update per input token and optionally save a new snapshot."""
        if inputs.ndim != 3 or not inputs.numel() or inputs.size(-1) != self.key.in_features:
            raise ValueError("Expected nonempty [batch, time, dim] inputs")
        state = None
        if cache is not None and cache.offset:
            if not {"wkv_last", "wkv_mean", "wkv_log_mass"} <= cache.previous.keys():
                raise ValueError("Missing WKV prefix statistics")
            last = cache.previous["wkv_last"]
            if last.shape != inputs[:, :1].shape or last.dtype != inputs.dtype:
                raise ValueError("WKV token-shift history changed shape or precision")
            state = WKVState(cache.previous["wkv_mean"], cache.previous["wkv_log_mass"])
        else:
            last = torch.zeros_like(inputs[:, :1])
        shifted = torch.cat((last, inputs[:, :-1]), dim=1)
        key_mix, value_mix, gate_mix = self.mix_logits.sigmoid().to(inputs.dtype).unbind()
        key = self.key(torch.lerp(shifted, inputs, key_mix))
        value = self.value(torch.lerp(shifted, inputs, value_mix))
        gate = self.receptance(torch.lerp(shifted, inputs, gate_mix)).sigmoid()
        mixed, end = wkv_scan(key, value, F.softplus(self.raw_decay), self.bonus, state)
        if cache is not None:
            cache.current.update(
                wkv_last=inputs[:, -1:].clone(),
                wkv_mean=end.mean.clone(),
                wkv_log_mass=end.log_mass.clone(),
            )
        return self.output(gate * mixed)
