"""Compare SIGReg training loss and feature gradients on a fixed random sketch.

The default quadrature follows the mirrored 17-knot Epps-Pulley grid used in
https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py
A CPU complex128 reference integrates both halves of the interval explicitly.
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch

from ...losses import sigreg
from .training_benchmark import fastest_eligible, measure_training_loss


@dataclass(frozen=True)
class SIGRegBenchmarkConfig:
    """Describe a single FP32 workload with independent views or time steps."""

    populations: int = 2
    samples: int = 32
    width: int = 64
    projections: int = 128
    points: int = 17
    quadrature: str = "epps_pulley"
    device: str = "cpu"
    warmup: int = 1
    repeats: int = 5
    seed: int = 17
    budget_mib: float | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (
            self.populations, self.samples, self.width, self.projections, self.points, self.repeats,
        )):
            raise ValueError("Expected positive integer dimensions and repetitions")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Expected nonnegative warmup")
        if self.quadrature not in ("epps_pulley", "legacy") or self.points < 2:
            raise ValueError("Expected epps_pulley or legacy with at least two grid points")
        if self.quadrature == "legacy" and (self.points < 3 or self.points % 2 == 0):
            raise ValueError("Legacy needs an odd signed grid with at least three knots")
        kind = torch.device(self.device).type
        if kind not in ("cpu", "cuda"):
            raise ValueError("Choose CPU or CUDA")
        if self.budget_mib is not None and (kind != "cuda" or not 0 < self.budget_mib < math.inf):
            raise ValueError("Peak allocation filtering requires CUDA and a positive finite budget")

    @property
    def budget_bytes(self):
        return None if self.budget_mib is None else int(self.budget_mib * (1 << 20))


def _oracle(config, inputs, directions):
    """Keep the complex128 graph local to each projection slice on the host."""
    signed = config.quadrature == "legacy"
    end = 5. if signed else 3.
    knots = config.points if signed else 2 * config.points - 1
    times = torch.linspace(-end, end, knots, dtype=torch.float64, device="cpu")
    window = (-times.square() / 2.).exp()
    x = inputs.double().requires_grad_()
    scale = config.samples / (config.populations * config.projections)
    # Bound the number of complex elements per reference tile whenever
    # possible. This choice does not depend on the candidates being measured.
    tile = max(1, (1 << 19) // (knots * config.populations * config.samples))
    terms = []
    for cols in directions.double().split(tile, 1):
        p = x @ (cols / cols.square().sum(0).sqrt())
        empirical = (1j * p[..., None] * times).exp().mean(1)
        integrand = (empirical - window).abs().square() * window
        term = scale * torch.trapezoid(integrand, times, dim=-1).sum()
        term.backward()
        terms.append(term.item())
    return math.fsum(terms), x.grad


def _check(value, gradients, reference):
    loss, grad = reference
    if not value.isfinite() or gradients[0] is None:
        return False, {"missing_or_nonfinite": True}
    loss_error = abs(value.item() - loss)
    grad_error = (gradients[0].detach().cpu().double() - grad).abs().max().item()
    if not math.isfinite(grad_error):
        return False, {"missing_or_nonfinite": True}
    loss_limit = 1e-5 * abs(loss) + 1e-7
    grad_limit = 2e-4 * grad.abs().max().item() + 1e-9
    return loss_error <= loss_limit and grad_error <= grad_limit, {
        "loss_abs_error": loss_error, "max_grad_abs_error": grad_error,
        "loss_limit": loss_limit, "grad_limit": grad_limit,
    }


@torch.enable_grad()
def benchmark_sigreg(config: SIGRegBenchmarkConfig, tiles=None) -> dict:
    """Measure eager, rematerialized and CUDA phases for the same objective.

    Timings include projection normalization and the complete feature VJP.
    The sketch is resident and fixed. No parameter update or encoder is timed.
    A budget filters measured peak deltas and does not prevent trial allocations.
    """
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    sizes = []
    for size in ([64, config.projections] if tiles is None else tiles):
        if type(size) is not int or size < 1:
            raise ValueError("Projection tile sizes must be positive integers")
        size = min(size, config.projections)
        if size not in sizes:
            sizes.append(size)
    if not sizes:
        raise ValueError("Specify at least one projection tile")
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    options = dict(device="cpu", dtype=torch.float32, generator=generator)
    source = torch.randn(config.populations, config.samples, config.width, **options)
    sketch = torch.randn(config.width, config.projections, **options)
    reference = _oracle(config, source, sketch)
    x, directions = source.to(device).requires_grad_(), sketch.to(device)
    results = []

    def check(value, gradients):
        return _check(value, gradients, reference)

    with torch.autocast(device.type, enabled=False):
        for tile in sizes:
            for method in ("torch", "recompute", "cuda"):
                row = dict(method=method, tile=tile, eligible=False)
                results.append(row)
                if method == "cuda" and (not cuda or torch.version.hip):
                    row.update(status="skipped", reason="Requires NVIDIA CUDA")
                    continue

                def objective(tile=tile, method=method):
                    return sigreg(x, directions=directions, points=config.points, chunk_size=tile,
                                  quadrature=config.quadrature, backend=method).mean()

                try:
                    row.update(measure_training_loss(
                        config, (x,), objective, check, tokens=config.populations * config.samples,
                    ))
                except torch.cuda.OutOfMemoryError:
                    if not cuda:
                        raise
                    row.update(status="out_of_memory")
                finally:
                    x.grad = None
                if "tokens_per_second" in row:
                    row["samples_per_second"] = row.pop("tokens_per_second")

    return {
        "benchmark": "sigreg_fp32", "settings": asdict(config),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
        "reference_loss": reference[0], "results": results, "recommendation": fastest_eligible(results),
    }


def main(argv=None):
    """Print JSON and reject mismatches or workloads with no feasible backend."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench sigreg")
    parser.add_argument("--device", default="cpu")
    for key in ("populations", "samples", "width", "projections", "points", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=getattr(SIGRegBenchmarkConfig, key))
    parser.add_argument("--quadrature", choices=("legacy", "epps_pulley"), default="epps_pulley")
    parser.add_argument("--tile", type=int, action="append", help="Repeat to compare projection tiles")
    parser.add_argument("--budget-mib", type=float, help="Filter by measured extra CUDA allocation")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path, tiles = args.pop("output"), args.pop("tile")
    if path and path.exists():
        parser.error("Choose a new output file")
    try:
        report = benchmark_sigreg(SIGRegBenchmarkConfig(**args), tiles)
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(report["recommendation"] is None or any(r["status"] == "mismatch" for r in report["results"]))
