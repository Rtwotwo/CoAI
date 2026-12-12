"""Fixed-state alternatives to storing historical key-value sequences."""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ..cache import LayerCache
from ..layers import RMSNorm, RotaryEmbedding, YaRN
from .scans import affine_scan, linear_attention

MemoryPattern = Literal["linear", "gla", "retention"]


class LinearAttention(nn.Module):
    """Feature-kernel, gated linear or multi-scale retention mixing.

    The feature-kernel path uses positive ELU features with a recurrent
    normalizer. GLA learns a diagonal key decay per token. Retention instead
    uses fixed per-head time scales and relative rotary phase. The latter two
    paths normalize the read per head and learn an output gate.
    """

    def __init__(
        self, dim: int, heads: int, mode: MemoryPattern = "linear", *,
        chunk_size: int = 32, base: float = 10000.0, scale: float = 1.0,
        yarn: YaRN | None = None,
    ):
        super().__init__()
        if min(dim, heads, chunk_size) < 1 or dim % heads:
            raise ValueError("Invalid linear attention geometry")
        if mode not in ("linear", "gla", "retention"):
            raise ValueError(f"Unknown linear memory rule: {mode}")
        self.mode, self.heads, self.width = mode, heads, dim // heads
        self.chunk_size = chunk_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        if mode == "gla":
            rank = max(1, dim // 8)
            self.forget = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim))
        if mode == "retention":
            self.rope = RotaryEmbedding(self.width, base, scale, yarn)
            self.register_buffer("bands", torch.arange(heads), persistent=False)
        if mode != "linear":
            self.norm = RMSNorm(self.width)
            self.gate = nn.Linear(dim, dim, bias=False)

    def forward(self, inputs: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Read and update one matrix per batch item and head, independent of prefix length."""
        projected = self.qkv(inputs).unflatten(-1, (3, self.heads, self.width))
        query, key, value = projected.unbind(2)
        decay = None
        if self.mode == "linear":
            query = functional.elu(query.float()) + 1
            key = functional.elu(key.float()) + 1
        elif self.mode == "gla":
            gates = self.forget(inputs).unflatten(-1, (self.heads, self.width))
            decay = (functional.logsigmoid(gates.float()) / 16).exp()
            query = query * self.width ** -0.5
        else:
            offset = 0 if cache is None else cache.offset
            query = self.rope(query.transpose(1, 2), offset).transpose(1, 2) * self.width ** -0.5
            key = self.rope(key.transpose(1, 2), offset).transpose(1, 2)
            rates = 1 - torch.exp2(-5.0 - self.bands.float())
            decay = rates.view(1, 1, -1, 1).expand(*query.shape[:-1], 1)
        initial = None if cache is None else cache.previous.get("memory")
        result, memory = linear_attention(
            query, key, value, decay=decay, memory=initial,
            normalize=self.mode == "linear", chunk_size=self.chunk_size,
        )
        if cache is not None:
            cache.current["memory"] = memory
        if self.mode != "linear":
            result = self.norm(result).flatten(2) * functional.silu(self.gate(inputs))
        else:
            result = result.flatten(2)
        return self.output(result)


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
