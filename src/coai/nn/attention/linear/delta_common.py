"""Shared causal filters and recurrent state handling for gated delta networks."""
# Gated DeltaNet reference: https://arxiv.org/abs/2412.06464

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache import LayerCache
from .delta_rule import chunk_delta_scan, delta_scan


class CausalChannelFilter(nn.Conv1d):
    """Depthwise short convolution over token time, with a fixed-size left halo.

    Store the unfiltered inputs. Reusing activated channels would apply the
    short convolution twice to tokens at the boundary of a decoding call.
    """

    def __init__(self, width: int, kernel_size: int):
        if min(width, kernel_size) < 1:
            raise ValueError("Both filter dimensions must be positive")
        super().__init__(width, width, kernel_size, groups=width, bias=False)

    def forward(self, x: Tensor, cache: LayerCache | None, name: str) -> Tensor:
        """Return one SiLU-activated output for every incoming token."""
        if x.ndim != 3 or not x.size(1) or x.size(2) != self.in_channels:
            raise ValueError("Expected a nonempty [batch, time, channels] suffix")
        left = self.kernel_size[0] - 1
        stream = x.transpose(1, 2)
        if left:
            if cache is None or cache.offset == 0:
                stream = F.pad(stream, (left, 0))
            else:
                prefix = cache.previous.get(name)
                if prefix is None or prefix.shape != (*stream.shape[:2], left):
                    raise ValueError(f"Missing or inconsistent convolution history for {name}")
                stream = torch.cat((prefix, stream), dim=2)
            if cache is not None:
                # Clone the small halo so it cannot pin a long prefill allocation.
                cache.current[name] = stream[..., -left:].clone()
        return F.silu(super().forward(stream).transpose(1, 2))


def recurrent_state(cache: LayerCache | None) -> Tensor | None:
    """Reject a partial snapshot instead of silently forgetting a prefix."""
    if cache is None or not cache.offset:
        return None
    if "memory" not in cache.previous:
        raise ValueError("Missing recurrent memory at a nonzero offset")
    return cache.previous["memory"]


def mix_delta(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    cache: LayerCache | None,
    chunk_size: int,
    backend: str = "torch",
    *, chunks_per_batch: int | None = None,
) -> Tensor:
    """Normalize addresses, solve the innovation sequence and publish the new memory.

    The sum of squares uses an additive epsilon like the reference Gated
    DeltaNet kernel. Apply query scaling once, after L2 normalization.
    """
    def unit(x: Tensor) -> Tensor:
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    args = (
        unit(query) * query.size(-1) ** -0.5, unit(key), value, log_decay.float().exp(),
        beta.float().sigmoid().unsqueeze(-1), recurrent_state(cache),
    )
    if backend == "cuda":
        from ....kernels import cuda_delta_scan

        result, memory = cuda_delta_scan(*args)
    elif backend != "torch":
        raise ValueError("Unknown delta backend")
    elif chunk_size and query.size(1) > 1:
        result, memory = chunk_delta_scan(*args, chunk_size=chunk_size, chunks_per_batch=chunks_per_batch)
    else:
        result, memory = delta_scan(*args)
    if cache is not None:
        cache.current["memory"] = memory
    return result.to(value.dtype)
