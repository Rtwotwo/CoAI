"""Teacher-free joint embeddings with a sliced characteristic-function test."""
# LeJEPA reference: https://arxiv.org/abs/2511.08544

from typing import NamedTuple, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ..ijepa import IJepaConfig, IJepaModel
from .configuration_lejepa import LeJEPAConfig


def sigreg(
    embeddings: Tensor, projections: int = 128, *, generator: torch.Generator | None = None,
    directions: Tensor | None = None, points: int = 17, chunk_size: int = 64,
) -> Tensor:
    """Average the Epps-Pulley statistic over unit directions.

    Each leading index in [..., samples, channels] defines an independent
    population. Views use a common random sketch and never pool samples
    across views. Supplying [channels, projections] directions makes the
    regularizer deterministic. Use bounded projection tiles to avoid one
    large allocation for every frequency and projection pair.
    """
    return sigreg_batches((embeddings,), projections, generator=generator, directions=directions,
                           points=points, chunk_size=chunk_size)


def sigreg_batches(
    batches: Sequence[Tensor], projections=128, *, directions=None, generator=None,
    points=17, chunk_size=64,
):
    """Evaluate one SIGReg population distributed over uneven microbatches.

    Reference statistic: https://arxiv.org/abs/2511.08544
    The characteristic function must be averaged before squaring. Averaging
    the penalties from different minibatches gives a different estimator.
    This implementation accumulates sufficient statistics per projection
    tile without materializing a concatenated feature or phase tensor.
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
    if (any(type(v) is not int or v < 1 for v in (projections, chunk_size, points))
            or points < 3 or points % 2 == 0):
        raise ValueError("Expected positive projection counts and odd quadrature size >= 3")
    width = x.size(-1)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    count = sum(item.size(-2) for item in batches)
    with torch.autocast(x.device.type, enabled=False):
        if directions is None:
            directions = torch.randn(width, projections, device=x.device, dtype=dtype, generator=generator)
        if (directions.ndim != 2 or directions.size(0) != width or not directions.size(1)
                or directions.device != x.device or not directions.is_floating_point()
                or not directions.isfinite().all() or (directions.norm(dim=0) == 0).any()):
            raise ValueError("Expected finite nonzero directions on the feature device")
        basis = F.normalize(directions.to(dtype), dim=0)
        frequencies = torch.linspace(-5., 5., points, device=x.device, dtype=dtype)
        gaussian = (-.5 * frequencies.square()).exp()
        result = torch.zeros(x.shape[:-2], device=x.device, dtype=dtype)
        for tile in basis.split(chunk_size, 1):
            real, imaginary = 0., 0.
            for item in batches:
                phase = (item.to(dtype) @ tile).unsqueeze(-1) * frequencies
                real = real + phase.cos().sum(-3)
                imaginary = imaginary + phase.sin().sum(-3)
            deviation = (real / count - gaussian).square() + (imaginary / count).square()
            result = result + torch.trapezoid(deviation * gaussian, frequencies, dim=-1).sum(-1)
        return result * (count / basis.size(1))


class ViewPrediction(NamedTuple):
    loss: Tensor
    embeddings: Tensor
    centroid: Tensor
    prediction_loss: Tensor
    regularization: Tensor


class LeJEPAModel(PreTrainedModel):
    """A shared image transformer with a pooled representation for downstream tasks."""

    config_class = LeJEPAConfig

    def __init__(self, config: LeJEPAConfig):
        super().__init__(config)
        self.encoder = IJepaModel(IJepaConfig(
            channels=config.channels, patch_size=config.patch_size, dim=config.dim,
            heads=config.heads, layers=config.layers, hidden_dim=config.hidden_dim,
        ))

    def forward(self, images: Tensor) -> Tensor:
        """Return unprojected image features for a linear probe."""
        return self.encoder(images).mean(1)


class LeJEPAForPreTraining(PreTrainedModel):
    """Regress all views toward a shared, differentiable global-view centroid."""

    config_class = LeJEPAConfig

    def __init__(self, config: LeJEPAConfig):
        super().__init__(config)
        self.backbone = LeJEPAModel(config)
        self.projector = nn.Sequential(
            nn.Linear(config.dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim),
            nn.GELU(), nn.Linear(config.hidden_dim, config.projection_dim),
        )

    def project_views(self, views: Sequence[Tensor] | Tensor) -> Tensor:
        """Accept [B,V,C,H,W] or a list of differently sized global and local crops."""
        if isinstance(views, Tensor):
            if views.ndim != 5:
                raise ValueError("Expected a batch with an explicit view axis")
            views = views.unbind(1)
        if len(views) < max(2, self.config.global_views):
            raise ValueError("Supply every global crop and at least two views")
        if any(view.ndim != 4 or len(view) != len(views[0]) for view in views):
            raise ValueError("View batches must be aligned")
        features = torch.stack([self.backbone(view) for view in views], dim=1)
        return self.projector(features)

    def forward(self, views: Sequence[Tensor] | Tensor, *, generator=None) -> ViewPrediction:
        return self.population((views,), generator=generator)

    def population(self, batches, *, generator=None):
        """Train one global statistic over crops encoded in unequal batches."""
        parts = [self.project_views(views) for views in batches]
        if not parts or any(item.size(1) != parts[0].size(1) for item in parts):
            raise ValueError("Every microbatch needs the same number of crops")
        embeddings = torch.cat(parts, 0)
        centroid = embeddings[:, :self.config.global_views].mean(1, keepdim=True)
        regression = (embeddings.float() - centroid.float()).square().mean()
        statistic = sigreg_batches([part.transpose(0, 1) for part in parts], self.config.projections,
                                   generator=generator).mean()
        return ViewPrediction(regression + self.config.sigreg_weight * statistic, embeddings,
                              centroid, regression, statistic)

    def loss(self, views, **kwargs) -> Tensor:
        """Return the combined multi-view training loss."""
        return self(views, **kwargs).loss
