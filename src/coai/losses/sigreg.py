"""Sliced isotropic Gaussian regularization across uneven microbatches.

Independent implementation of the empirical characteristic function test.
LeJEPA: https://arxiv.org/abs/2511.08544
LeWM: https://arxiv.org/abs/2603.19312
Grid references (the training objective and coefficients are model-specific):
https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/univariate/epps_pulley.py
https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py
"""

from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from ..ops.loss.sigreg import characteristic_sums


def validate_sigreg_options(backend: str, quadrature: str, chunk_size: int) -> None:
    """Validate portable checkpoint settings without probing accelerators."""
    if backend not in ("torch", "recompute", "cuda"):
        raise ValueError("SIGReg backend must be torch, recompute or cuda")
    if quadrature not in ("legacy", "epps_pulley"):
        raise ValueError("SIGReg quadrature must be legacy or epps_pulley")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("SIGReg chunk_size must be a positive integer")


def _grid(points, quadrature, device, dtype):
    if quadrature == "legacy":
        if points < 3 or points % 2 == 0:
            raise ValueError("Expected odd quadrature size >= 3")
        # Preserve the signed grid and trapezoid reduction used by old checkpoints.
        return torch.linspace(-5., 5., points, device=device, dtype=dtype)
    if points < 2:
        raise ValueError("Epps-Pulley needs at least two nonnegative knots")
    # The integrand is even and vanishes exactly at zero. Omit the zero
    # phase and account for negative frequencies in the integration weights.
    return torch.linspace(0., 3., points, device=device, dtype=dtype)[1:]


def sigreg(
    embeddings: Tensor, projections: int = 128, *, generator: torch.Generator | None = None,
    directions: Tensor | None = None, points: int = 17, chunk_size: int = 64,
    quadrature: str = "legacy", backend: str = "torch",
) -> Tensor:
    """Average an Epps-Pulley normality statistic over unit directions.

    Args:
        embeddings: Floating features [..., samples, channels]. Leading
            indices denote independent populations with one common sketch.
        projections: Size of a freshly sampled sketch if directions is absent.
        generator: Optional random generator on the feature device.
        directions: Optional [channels, projections] tensor. Columns are
            normalized inside the graph and determine the projection count.
        points: Number of signed knots for legacy, or nonnegative knots
            including zero for epps_pulley.
        chunk_size: Maximum number of columns in each projection tile.
        quadrature: "legacy" integrates over [-5, 5]. "epps_pulley" uses
            the published [0, 3] half grid with mirrored trapezoid weights.
        backend: "torch", "recompute" or "cuda". Controls phase evaluation
            only. FP16/BF16 inputs use FP32 projections and accumulation.
            FP64 inputs require a PyTorch backend.

    Returns:
        One statistic per population, shape [...]. The loss is not averaged
        across views, time steps or other leading dimensions.
    """
    return sigreg_batches((embeddings,), projections, generator=generator, directions=directions,
                          points=points, chunk_size=chunk_size, quadrature=quadrature, backend=backend)


def sigreg_batches(
    batches: Sequence[Tensor], projections: int = 128, *, directions: Tensor | None = None,
    generator: torch.Generator | None = None, points: int = 17, chunk_size: int = 64,
    quadrature: str = "legacy", backend: str = "torch",
) -> Tensor:
    """Pool sufficient statistics before squaring across uneven sample chunks.

    See sigreg for options. Each item has shape [..., N_i, channels]. This is
    a local, differentiable reduction. Averaging per-chunk losses or pooling
    separate views into the sample axis changes the statistic.
    """
    batches = tuple(batches)
    if not batches:
        raise ValueError("Expected one or more populations")
    x = batches[0]
    if x.ndim < 2 or not x.is_floating_point() or not x.numel():
        raise ValueError("Expected floating-point samples with a channel axis")
    if any(item.shape[:-2] != x.shape[:-2] or item.shape[-1:] != x.shape[-1:] or item.ndim != x.ndim
           or item.dtype != x.dtype or item.device != x.device or not item.numel() for item in batches):
        raise ValueError("Only the sample dimension can differ across batches")
    validate_sigreg_options(backend, quadrature, chunk_size)
    if any(type(v) is not int or v < 1 for v in (projections, points)):
        raise ValueError("Expected positive projection and frequency counts")
    width = x.size(-1)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    count = sum(item.size(-2) for item in batches)
    with torch.autocast(x.device.type, enabled=False):
        frequencies = _grid(points, quadrature, x.device, dtype)
        gaussian = (-.5 * frequencies.square()).exp()
        if quadrature == "epps_pulley":
            weights = (6. / (points - 1)) * gaussian
            weights[-1] *= .5
        if directions is None:
            directions = torch.randn(width, projections, device=x.device, dtype=dtype, generator=generator)
        else:
            if (directions.ndim != 2 or directions.size(0) != width or not directions.size(1)
                    or directions.device != x.device or not directions.is_floating_point()):
                raise ValueError("Expected a floating direction matrix on the feature device")
            directions = directions.to(dtype)
            norms = directions.norm(dim=0)
            if not (norms.isfinite() & (norms > 0)).all():
                raise ValueError("Expected finite nonzero directions on the feature device")
        basis = F.normalize(directions, dim=0, eps=torch.finfo(dtype).tiny)
        result = torch.zeros(x.shape[:-2], device=x.device, dtype=dtype)
        # Share a single cast node so projection-tile gradients add in FP32
        # before conversion back to the input dtype, including under AMP.
        features = [item.to(dtype) for item in batches]
        for tile in basis.split(chunk_size, 1):
            real, imaginary = 0., 0.
            for item in features:
                values = (item @ tile).transpose(-2, -1)
                re, im = characteristic_sums(values, frequencies, backend=backend)
                real = real + re
                imaginary = imaginary + im
            deviation = (real / count - gaussian).square() + (imaginary / count).square()
            if quadrature == "legacy":
                integral = torch.trapezoid(deviation * gaussian, frequencies, dim=-1)
            else:
                integral = (deviation * weights).sum(-1)
            result = result + integral.sum(-1)
        return result * (count / basis.size(1))
