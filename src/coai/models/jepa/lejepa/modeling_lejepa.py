"""Teacher-free joint embeddings with a sliced characteristic-function test."""
# LeJEPA reference: https://arxiv.org/abs/2511.08544

from typing import NamedTuple, Sequence

import torch
from torch import Tensor, nn

from ....losses import sigreg, sigreg_batches
from ....modeling_utils import PreTrainedModel
from ..ijepa import IJepaConfig, IJepaModel
from .configuration_lejepa import LeJEPAConfig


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
        statistic = sigreg_batches(
            [part.transpose(0, 1) for part in parts], self.config.projections, generator=generator,
            backend=self.config.sigreg_backend, quadrature=self.config.sigreg_quadrature,
            chunk_size=self.config.sigreg_chunk_size,
        ).mean()
        return ViewPrediction(regression + self.config.sigreg_weight * statistic, embeddings,
                              centroid, regression, statistic)

    def loss(self, views, **kwargs) -> Tensor:
        """Return the combined multi-view training loss."""
        return self(views, **kwargs).loss
