"""Small-scale post-training quantization with explicit calibration and error metrics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .adapters import LowRankLinear
from .quantization import QuantizedLinear, pack_int4, projection_names

Algorithm = Literal["gptq", "awq", "fp8"]


@dataclass(frozen=True)
class CalibrationResult:
    """Per-layer reconstruction diagnostics on the supplied calibration rows."""

    name: str
    rows: int
    original_bytes: int
    packed_bytes: int
    output_mse: float
    max_error: float


class FP8Linear(QuantizedLinear):
    """Row-scaled E4M3FN or E5M2 storage, with a floating-point reference matmul."""

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls, layer: nn.Linear, *, format: Literal["e4m3fn", "e5m2"] = "e4m3fn",
    ) -> "FP8Linear":
        if format not in ("e4m3fn", "e5m2"):
            raise ValueError("Expected e4m3fn or e5m2")
        dtype = getattr(torch, f"float8_{format}", None)
        if dtype is None:
            raise RuntimeError("This PyTorch build does not support the selected FP8 format")
        weight = layer.weight.detach().float()
        if not weight.isfinite().all():
            raise ValueError("FP8 conversion requires finite weights")
        limit = torch.finfo(dtype).max
        peak = weight.abs().amax(dim=1, keepdim=True)
        scales = (peak / limit).clamp_min(torch.finfo(torch.float32).tiny)
        scales = torch.where(peak == 0, torch.ones_like(scales), scales)
        encoded = (weight / scales).clamp(-limit, limit).to(dtype).view(torch.uint8)
        result = cls(
            encoded, scales, None if layer.bias is None else layer.bias.detach().clone(),
            bits=8, group_size=layer.in_features, in_features=layer.in_features, dtype=layer.weight.dtype,
        )
        result.format = format
        return result

    @property
    def weight(self) -> Tensor:
        dtype = getattr(torch, f"float8_{self.format}")
        return (self.codes.view(dtype).float() * self.scales.float()).to(self.precision.dtype)


class AWQLinear(QuantizedLinear):
    """Groupwise INT4 weights with an activation-derived inverse channel scale."""

    @property
    def weight(self) -> Tensor:
        return (super().weight.float() / self.input_scale.float()).to(self.precision.dtype)


def _groups(weight: Tensor, group_size: int) -> Tensor:
    return functional.pad(weight, (0, -weight.size(1) % group_size)).unflatten(-1, (-1, group_size))


def _scales(grouped: Tensor) -> Tensor:
    peak = grouped.abs().amax(-1, keepdim=True)
    return (peak / 7).clamp_min(1e-12)


def _int4(layer: nn.Linear, codes: Tensor, scales: Tensor, group_size: int,
          channel_scale: Tensor | None = None) -> QuantizedLinear:
    constructor = AWQLinear if channel_scale is not None else QuantizedLinear
    packed = constructor(
        pack_int4(codes.to(torch.int8)), scales,
        None if layer.bias is None else layer.bias.detach().clone(),
        bits=4, group_size=group_size, in_features=layer.in_features, dtype=layer.weight.dtype,
    )
    if channel_scale is not None:
        packed.register_buffer("input_scale", channel_scale)
    return packed


def _inputs(layer: nn.Linear, samples: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    if group_size < 2 or group_size % 2:
        raise ValueError("INT4 requires a positive even group width")
    if samples.ndim < 2 or samples.size(-1) != layer.in_features or not samples.numel():
        raise ValueError("Expected nonempty calibration activations with matching width")
    weight = layer.weight.detach().float()
    rows = samples.detach().reshape(-1, layer.in_features).to(weight)
    if not rows.isfinite().all() or not weight.isfinite().all():
        raise ValueError("Calibration requires finite weights and activations")
    return weight, rows


@torch.no_grad()
def awq_linear(
    layer: nn.Linear, samples: Tensor, *, group_size: int = 64, grid: int = 12,
) -> AWQLinear:
    """Search a family of input-channel scales using local output reconstruction error.

    Scale columns according to mean absolute activation, quantize groups of
    scaled weights, then invert the scale before evaluating the candidate.
    The grid includes the unscaled baseline. No cross-layer norm folding or
    vendor-specific clipping kernel is required.
    """
    if grid < 1:
        raise ValueError("Use a positive grid size")
    weight, rows = _inputs(layer, samples, group_size)
    importance = rows.abs().mean(0).clamp_min(1e-6)
    best_error = float("inf")
    best = None
    for index in range(grid + 1):
        scale = importance.pow(index / grid)
        scale = scale / (scale.min() * scale.max()).sqrt()
        grouped = _groups(weight * scale, group_size)
        step = _scales(grouped)
        codes = (grouped / step).round().clamp(-7, 7)
        restored = (step * codes).flatten(1)[:, :layer.in_features] / scale
        error = functional.linear(rows, restored - weight).square().mean().item()
        if error < best_error:
            best_error = error
            best = codes, step, scale
    if best is None:
        raise FloatingPointError("No finite activation-aware candidate")
    codes, step, scale = best
    return _int4(layer, codes, step, group_size, scale)


@torch.no_grad()
def gptq_linear(
    layer: nn.Linear, samples: Tensor, *, group_size: int = 64, damping: float = 0.01,
) -> QuantizedLinear:
    """Quantize one column at a time and propagate reconstruction error to the right.

    The Hessian approximation is the empirical input Gram matrix. Damping
    stabilizes rank-deficient calibration data. An upper Cholesky factor
    of its inverse supplies the normalized compensation directions.
    This reference stores a full quadratic matrix and uses natural column order.
    """
    if not 0 < damping <= 1:
        raise ValueError("Damping must be a fraction in (0, 1]")
    weight, rows = _inputs(layer, samples, group_size)
    hessian = rows.T @ rows / rows.size(0)
    diagonal = hessian.diagonal()
    diagonal.add_(damping * diagonal.mean().clamp_min(1e-6))
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
    factor = torch.linalg.cholesky(inverse, upper=True)
    residual = weight.clone()
    codes = torch.zeros_like(weight)
    steps = []
    for column in range(layer.in_features):
        if column % group_size == 0:
            step = _scales(residual[:, column:column + group_size])
            steps.append(step)
        current = residual[:, column:column + 1]
        quantized = (current / step).round().clamp(-7, 7)
        codes[:, column:column + 1] = quantized
        error = (current - quantized * step) / factor[column, column]
        residual[:, column + 1:] -= error * factor[column, column + 1:]
    return _int4(layer, _groups(codes, group_size), torch.stack(steps, 1), group_size)


@torch.no_grad()
def calibrate_linears(
    model: nn.Module, tokens: Tensor, *, method: Algorithm, targets: Sequence[str],
    group_size: int = 64, max_rows: int = 512,
) -> list[CalibrationResult]:
    """Collect bounded input rows and replace untied projections after all candidates succeed.

    This function mutates the model. Run it before adapter or optimizer
    construction. The complete original model supplies calibration activations,
    so the per-layer metrics do not measure accumulated end-to-end error.
    """
    if method not in ("awq", "gptq", "fp8") or max_rows < 1:
        raise ValueError("Invalid algorithm or sample limit")
    if any(isinstance(module, LowRankLinear) for module in model.modules()):
        raise ValueError("Calibrate before attaching adapters")
    names = projection_names(model, targets, packed=False)
    samples = {name: [] for name in names}
    remaining = {name: max_rows for name in names}

    def capture(name):
        def record(layer, arguments):
            if remaining[name]:
                rows = arguments[0].detach().reshape(-1, layer.in_features)[:remaining[name]]
                if rows.numel():
                    samples[name].append(rows.clone())
                    remaining[name] -= rows.size(0)
        return record

    modes = [(module, module.training) for module in model.modules()]
    hooks = []
    try:
        model.eval()
        for name in names:
            hooks.append(model.get_submodule(name).register_forward_pre_hook(capture(name)))
        model(tokens)
    finally:
        for hook in hooks:
            hook.remove()
        for module, mode in modes:
            module.training = mode

    reports, replacements = [], {}
    for name in names:
        if not samples[name]:
            raise ValueError(f"No calibration rows reached {name}; model has not been modified")
        rows = torch.cat(samples[name])
        layer = model.get_submodule(name)
        if method == "fp8":
            candidate = FP8Linear.from_linear(layer)
        elif method == "awq":
            candidate = awq_linear(layer, rows, group_size=group_size)
        else:
            candidate = gptq_linear(layer, rows, group_size=group_size)
        error = candidate(rows).float() - layer(rows).float()
        if not error.isfinite().all():
            raise FloatingPointError(f"Non-finite quantized outputs for {name}")
        original_bytes = sum(param.numel() * param.element_size() for param in layer.parameters())
        reports.append(CalibrationResult(
            name, rows.size(0), original_bytes, candidate.nbytes,
            error.square().mean().item(), error.abs().max().item(),
        ))
        replacements[name] = candidate.train(layer.training)
    for name, candidate in replacements.items():
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, candidate)
    return reports
