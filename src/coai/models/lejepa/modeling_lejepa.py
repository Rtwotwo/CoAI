"""Teacher-free joint embeddings with a sliced characteristic-function test."""
# LeJEPA reference: https://arxiv.org/abs/2511.08544

from typing import NamedTuple, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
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
    if embeddings.ndim < 2 or not embeddings.numel() or not embeddings.is_floating_point():
        raise ValueError("Expected floating-point samples with a channel axis")
    if min(projections, chunk_size) < 1 or points < 3 or points % 2 == 0:
        raise ValueError("Expected positive projection counts and an odd quadrature size >= 3")
    width = embeddings.size(-1)
    dtype = torch.float64 if embeddings.dtype == torch.float64 else torch.float32
    with torch.autocast(embeddings.device.type, enabled=False):
        x = embeddings.to(dtype)
        if directions is None:
            directions = torch.randn(width, projections, generator=generator, device=x.device, dtype=dtype)
        elif (directions.ndim != 2 or directions.size(0) != width or not directions.size(1)
              or directions.device != x.device or not directions.is_floating_point()
              or not directions.isfinite().all() or (directions.norm(dim=0) == 0).any()):
            raise ValueError("Expected nonzero finite directions on the embedding device")
        unit = F.normalize(directions.to(dtype), dim=0)
        frequencies = torch.linspace(-5.0, 5.0, points, device=x.device, dtype=dtype)
        gaussian = (-0.5 * frequencies.square()).exp()
        total = x.new_zeros(x.shape[:-2])
        for basis in unit.split(chunk_size, dim=1):
            phase = (x @ basis).unsqueeze(-1) * frequencies
            real = phase.cos().mean(-3) - gaussian
            imag = phase.sin().mean(-3)
            error = (real.square() + imag.square()) * gaussian
            total = total + torch.trapezoid(error, frequencies, dim=-1).sum(-1)
        return total * (x.size(-2) / unit.size(1))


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

    def forward(self, views: Sequence[Tensor] | Tensor, *, generator=None) -> ViewPrediction:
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
        embeddings = self.projector(features)
        centroid = embeddings[:, :self.config.global_views].mean(1, keepdim=True)
        regression = (embeddings.float() - centroid.float()).square().mean()
        statistic = sigreg(embeddings.transpose(0, 1), self.config.projections, generator=generator).mean()
        return ViewPrediction(regression + self.config.sigreg_weight * statistic, embeddings,
                              centroid, regression, statistic)

    def loss(self, views, **kwargs) -> Tensor:
        """Return the combined multi-view training loss."""
        return self(views, **kwargs).loss
