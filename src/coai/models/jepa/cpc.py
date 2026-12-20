"""Contrastive predictive coding on time-major collections of feature vectors."""
# CPC precursor reference: https://arxiv.org/abs/1807.03748

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CPCOutput(NamedTuple):
    loss: Tensor
    per_horizon: Tensor
    accuracy: Tensor
    context: Tensor
    encoded: Tensor


class ContrastivePredictiveCoding(nn.Module):
    """Learn causal context by discriminating future samples across a batch.

    Inputs have shape [B, T, input_dim]. A pointwise encoder prevents the
    feature at t from seeing t+1. Each horizon uses an independent bilinear
    score between the recurrent context and the encoded target. Negatives
    come from different examples at the same time offset. This assumes
    independent clips in the batch and uses O(T * B**2) score storage per
    horizon. There is no momentum teacher or detached target branch.
    """

    def __init__(self, input_dim: int, dim: int, context_dim: int, horizons: int = 3):
        super().__init__()
        if min(input_dim, dim, context_dim, horizons) <= 0:
            raise ValueError("Dimensions and horizon count must be positive")
        self.encoder = nn.Sequential(nn.Linear(input_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.recurrent = nn.GRU(dim, context_dim, batch_first=True)
        self.predictors = nn.ModuleList(nn.Linear(context_dim, dim, bias=False) for _ in range(horizons))

    def forward(self, sequence: Tensor) -> CPCOutput:
        if sequence.ndim != 3 or sequence.size(0) < 2 or sequence.size(1) <= len(self.predictors):
            raise ValueError("Need at least two clips and a future target for each horizon")
        encoded = self.encoder(sequence)
        context, _ = self.recurrent(encoded)
        size = sequence.size(0)
        labels = torch.arange(size, device=sequence.device)
        losses, accuracy = [], []
        for horizon, projection in enumerate(self.predictors, start=1):
            query = projection(context[:, :-horizon]).transpose(0, 1)
            target = encoded[:, horizon:].permute(1, 2, 0)
            scores = torch.bmm(query, target).reshape(-1, size)
            truth = labels.repeat(query.size(0))
            losses.append(F.cross_entropy(scores, truth))
            accuracy.append((scores.argmax(-1) == truth).float().mean())
        by_step = torch.stack(losses)
        return CPCOutput(by_step.mean(), by_step, torch.stack(accuracy), context, encoded)
