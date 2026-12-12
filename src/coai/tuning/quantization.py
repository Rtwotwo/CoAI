"""Symmetric groupwise weight storage with explicit dequantization for inference."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


def pack_int4(codes: Tensor) -> Tensor:
    """Pack adjacent signed four-bit integers, even positions in the lower nibble."""
    if codes.dtype != torch.int8 or codes.size(-1) % 2:
        raise ValueError("Signed byte codes must have even last dimension")
    if (codes < -8).any() or (codes > 7).any():
        raise ValueError("A signed four-bit code must lie in [-8, 7]")
    bits = codes.to(torch.uint8) & 15
    return bits[..., ::2] | (bits[..., 1::2] << 4)


def unpack_int4(packed: Tensor) -> Tensor:
    """Expand nibbles and sign-extend them to int8 without numeric rounding."""
    if packed.dtype != torch.uint8:
        raise TypeError("Expected unsigned storage bytes")
    halves = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return ((halves ^ 8).to(torch.int8) - 8)


class QuantizedLinear(nn.Module):
    """Frozen INT4 or INT8 projection with a floating-point scale per row group.

    This is weight-only storage: inputs and products use ordinary floating-point
    operations. Dequantization materializes a temporary dense matrix every call.
    No reduced peak memory or throughput guarantee is implied. Input gradients
    remain available for adapters or earlier trainable layers.
    """

    def __init__(
        self, codes: Tensor, scales: Tensor, bias: Tensor | None, *,
        bits: int, group_size: int, in_features: int, dtype: torch.dtype,
    ):
        super().__init__()
        self.bits, self.group_size = bits, group_size
        self.in_features, self.out_features = in_features, codes.size(0)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)
        self.register_buffer("precision", scales.new_empty(0, dtype=dtype), persistent=False)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls, layer: nn.Linear, *, bits: int = 4, group_size: int = 64,
    ) -> "QuantizedLinear":
        """Quantize independently over contiguous input-channel groups, padding at the right."""
        if bits not in (4, 8) or group_size < 1 or (bits == 4 and group_size % 2):
            raise ValueError("Use 4 or 8 bits and a positive group size, even for INT4")
        weight = layer.weight.detach().float()
        if not weight.isfinite().all():
            raise ValueError("Quantization requires finite weights")
        padded = functional.pad(weight, (0, -layer.in_features % group_size))
        groups = padded.unflatten(-1, (-1, group_size))
        limit = 2 ** (bits - 1) - 1
        peak = groups.abs().amax(-1, keepdim=True)
        scales = (peak / limit).clamp_min(torch.finfo(torch.float32).tiny)
        scales = torch.where(peak > 0, scales, torch.ones_like(scales))
        codes = (groups / scales).round().clamp(-limit, limit).to(torch.int8)
        if bits == 4:
            codes = pack_int4(codes)
        bias = None if layer.bias is None else layer.bias.detach().clone()
        return cls(
            codes, scales, bias, bits=bits, group_size=group_size,
            in_features=layer.in_features, dtype=layer.weight.dtype,
        )

    @property
    def nbytes(self) -> int:
        """Count persistent storage including scale, padding and optional bias bytes."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self.buffers())

    @property
    def weight(self) -> Tensor:
        """Expose a dense read for consumers that directly inspect projection weights."""
        codes = unpack_int4(self.codes) if self.bits == 4 else self.codes
        dense = (codes.float() * self.scales.float()).flatten(1)
        return dense[:, :self.in_features].to(self.precision.dtype)

    def forward(self, inputs: Tensor) -> Tensor:
        """Evaluate the dequantized weight without making codes trainable."""
        return functional.linear(inputs, self.weight, self.bias)


def projection_names(
    model: nn.Module, targets: Sequence[str] | None, *, packed: bool,
) -> list[str]:
    """Resolve full path suffixes, excluding tied weights and specialized Linear subclasses."""
    if isinstance(targets, str):
        raise TypeError("Pass a sequence of projection names, not one string")
    references: dict[int, int] = {}
    for _, parameter in model.named_parameters(remove_duplicate=False):
        references[id(parameter)] = references.get(id(parameter), 0) + 1
    matches = []
    for name, module in model.named_modules():
        if not name or not (type(module) is nn.Linear or (packed and isinstance(module, QuantizedLinear))):
            continue
        if type(module) is nn.Linear and references[id(module.weight)] > 1:
            continue
        if targets is not None and not any(name == item or name.endswith("." + item) for item in targets):
            continue
        matches.append(name)
    if not matches:
        raise ValueError("No eligible untied projections matched the requested paths")
    return matches


def quantize_linears(
    model: nn.Module, *, bits: int = 4, group_size: int = 64,
    targets: Sequence[str] | None = None,
) -> list[str]:
    """Replace matching linear layers in place, before adapter injection or optimizer creation.

    The caller should keep a separate full-precision checkpoint. Tied embeddings
    and custom router layers are deliberately not rewritten.
    """
    from .adapters import LowRankLinear

    if any(isinstance(module, LowRankLinear) for module in model.modules()):
        raise ValueError("Quantize the base before adding adapters, or merge them first")
    names = projection_names(model, targets, packed=False)
    replacements = {}
    for name in names:
        layer = model.get_submodule(name)
        replacement = QuantizedLinear.from_linear(layer, bits=bits, group_size=group_size)
        replacements[name] = replacement.train(layer.training)
    for name, replacement in replacements.items():
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, replacement)
    return names
