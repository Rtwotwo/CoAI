"""Low-rank updates on floating-point or frozen group-quantized projections."""

import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .quantization import QuantizedLinear, projection_names

Method = Literal["lora", "dora"]


class LowRankLinear(nn.Module):
    """Train a low-rank direction and optionally a separate row magnitude.

    The frozen affine bias is added only once, after any DoRA rescaling.
    The low-rank product starts at zero. A floating-point base can therefore
    be wrapped without changing its initial function. DoRA normalizes the
    effective direction with a detached denominator.
    """

    def __init__(
        self, base: nn.Linear | QuantizedLinear, rank: int, alpha: float, *,
        method: Method = "lora", rank_stabilized: bool = False,
    ):
        super().__init__()
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Rank and alpha must be positive")
        if method not in ("lora", "dora"):
            raise ValueError("Unknown low-rank method")
        self.base = base.requires_grad_(False)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.scale = alpha / (math.sqrt(rank) if rank_stabilized else rank)
        weight = base.weight.detach()
        self.down = nn.Parameter(weight.new_empty((rank, self.in_features)))
        self.up = nn.Parameter(weight.new_zeros((self.out_features, rank)))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.magnitude = None
        if method == "dora":
            self.magnitude = nn.Parameter(weight.float().norm(dim=1))

    @property
    def bias(self) -> Tensor | None:
        """Expose the original, unscaled bias for projection consumers."""
        return self.base.bias

    @property
    def weight(self) -> Tensor:
        """Materialize the adapted projection, including optional row rescaling."""
        base = self.base.weight
        direction = base + (self.up @ self.down).to(base.dtype) * self.scale
        if self.magnitude is None:
            return direction
        norm = direction.detach().float().norm(dim=1).clamp_min(1e-8)
        factor = (self.magnitude.float() / norm).to(direction.dtype)
        return direction * factor.unsqueeze(-1)

    def forward(self, inputs: Tensor) -> Tensor:
        """Use two skinny projections for LoRA and a dense direction for DoRA."""
        if self.magnitude is not None:
            return functional.linear(inputs, self.weight, self.bias)
        residual = functional.linear(functional.linear(inputs, self.down), self.up)
        return self.base(inputs) + residual * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Create an independent frozen floating-point layer for deployment."""
        weight = self.weight
        layer = nn.Linear(
            self.in_features, self.out_features, bias=self.bias is not None,
            dtype=weight.dtype, device=weight.device,
        )
        layer.weight.copy_(weight)
        if self.bias is not None:
            layer.bias.copy_(self.bias)
        return layer.requires_grad_(False).train(self.training)


def add_adapters(
    model: nn.Module, *, targets: Sequence[str] = ("query", "value"),
    rank: int = 8, alpha: float = 16.0, method: Method = "lora",
    rank_stabilized: bool = False,
) -> list[str]:
    """Freeze the model and insert trainable adapters at exact path suffixes.

    Call before constructing the optimizer. Returns the resolved paths so
    callers can inspect coverage on heterogeneous decoder architectures.
    The original model object is modified in place.
    """
    if any(isinstance(module, LowRankLinear) for module in model.modules()):
        raise ValueError("Merge existing adapters before attaching another set")
    names = projection_names(model, targets, packed=True)
    replacements = {}
    for name in names:
        base = model.get_submodule(name)
        wrapper = LowRankLinear(
            base, rank, alpha, method=method, rank_stabilized=rank_stabilized
        )
        replacements[name] = wrapper.train(base.training)
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    for name, replacement in replacements.items():
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, replacement)
    return names


def merge_adapters(model: nn.Module) -> list[str]:
    """Fold updates in place; discard the optimizer and any prior decoding snapshots."""
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, LowRankLinear)]
    for name, layer in layers:
        if not name:
            raise ValueError("For a standalone LowRankLinear call its merged method directly")
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, layer.merged())
    return [name for name, _ in layers]
