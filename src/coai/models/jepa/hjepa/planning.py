"""Batched top-down planning with the cross-entropy method for H-JEPA."""

from typing import NamedTuple
import math

import torch
from torch import Tensor

from .configuration_hjepa import PredictorContext


class LevelPlan(NamedTuple):
    actions: Tensor
    predictions: Tensor
    cost: Tensor


class HierarchicalPlan(NamedTuple):
    """Plans ordered from primitive controls to the coarsest latent space."""

    actions: Tensor
    levels: tuple[LevelPlan, ...]


def _endpoints(model, observation: Tensor) -> list[Tensor]:
    """Use a static history at the endpoint when a state encoder spans multiple frames."""
    result = [model.encoder(observation.unsqueeze(1)).squeeze(1)]
    for encoder in model.state_encoders:
        window = result[-1][:, None].expand(-1, encoder.length, -1)
        result.append(encoder(window))
    return result


def subgoal_cost(trajectory: Tensor, goal: Tensor, encoder, stride: int, weight: float) -> Tensor:
    """Lift lower-level predictions into their parent's space at aligned offsets.

    Index zero in trajectory denotes the first predicted successor. Thus
    the first upper target starts at stride - 1. The final target always
    has weight one, while earlier subgoals use the supplied coefficient.
    """
    expected = goal.size(1) * stride + encoder.length - 1
    if trajectory.size(1) != expected:
        raise ValueError("Lower-level horizon does not cover all subgoals")
    aligned = trajectory[:, stride - 1:].unfold(1, encoder.length, stride).transpose(-2, -1)
    lifted = encoder(aligned)
    distances = (lifted.float() - goal.float()).square().sum(-1)
    return distances[:, -1] + weight * distances[:, :-1].sum(1)


@torch.no_grad()
def hierarchical_plan(
    model, initial: Tensor, goal: Tensor, *, horizon: int = 4, subgoals: int = 1,
    candidates: int = 64, elites: int = 8, iterations: int = 3, chunk_size: int = 32,
    intermediate_weight: float = 0.5, min_std: float = 0.05,
    action_limit: float | None = 1.0, generator: torch.Generator | None = None,
    predictor_context: PredictorContext = "train",
) -> HierarchicalPlan:
    """Optimize macro-actions first, then match their predictions at each finer level.

    Use 1 for Markov rollouts, "train" for full history, or a tuple of
    per-level settings ordered from primitive controls to coarse actions.
    The same context governs candidate scoring and the winning replay.

    Candidate chunks only bound model activation memory. Elite selection
    uses the whole population for each batch row. Intermediate actions
    are unconstrained latent coordinates. The optional bound applies to
    primitive controls alone. Call again after observing a new state for MPC.
    """
    sizes = (horizon, subgoals, candidates, elites, iterations, chunk_size)
    if any(type(v) is not int or v < 1 for v in sizes) or elites > candidates:
        raise ValueError("Invalid CEM sizes or elite count")
    if not 0 <= intermediate_weight < math.inf or not 0 < min_std < math.inf:
        raise ValueError("Invalid subgoal weighting or exploration scale")
    if action_limit is not None and not 0 < action_limit < math.inf:
        raise ValueError("Expected a positive finite action limit")
    if initial.shape != goal.shape or initial.ndim not in (2, 4) or initial.device != goal.device:
        raise ValueError("Provide matching batches of initial and goal observations")
    if not initial.isfinite().all() or not goal.isfinite().all():
        raise ValueError("Planning observations must be finite")
    contexts = model.config.contexts(predictor_context)
    starts, targets = _endpoints(model, initial), _endpoints(model, goal)
    batch = initial.size(0)
    device = initial.device
    plans = []
    for level in reversed(range(model.config.levels)):
        predictor = model.predictors[level]
        if plans:
            guide = plans[-1].predictions[:, :subgoals]
            stride = model.config.strides[level]
            horizon = guide.size(1) * stride + model.config.windows[level] - 1
        mean = starts[level].new_zeros(batch, horizon, predictor.action_dim)
        std = torch.ones_like(mean)
        best_cost = torch.full((batch,), torch.inf, device=device)
        best = mean
        for _ in range(iterations):
            noise = torch.randn(
                batch, candidates, horizon, predictor.action_dim,
                device=device, dtype=mean.dtype, generator=generator,
            )
            samples = mean[:, None] + std[:, None] * noise
            if not level and action_limit is not None:
                samples = samples.clamp(-action_limit, action_limit)
            scores = []
            for tile in samples.split(chunk_size, 1):
                count = tile.size(1)
                origin = starts[level].repeat_interleave(count, 0)
                trajectory = predictor.rollout(
                    origin, tile.flatten(0, 1), predictor_context=contexts[level],
                )
                if plans:
                    cost = subgoal_cost(
                        trajectory, guide.repeat_interleave(count, 0), model.state_encoders[level],
                        stride, intermediate_weight,
                    )
                else:
                    delta = trajectory[:, -1].float() - targets[level].repeat_interleave(count, 0).float()
                    cost = delta.square().sum(-1)
                scores.append(cost.view(batch, count))
            costs = torch.cat(scores, 1)
            if not costs.isfinite().all():
                raise FloatingPointError("Nonfinite planning objective")
            choices = costs.argsort(dim=1, stable=True)[:, :elites]
            elite = samples[torch.arange(batch, device=device)[:, None], choices]
            low = costs.gather(1, choices[:, :1]).squeeze(1)
            best = torch.where((low < best_cost)[:, None, None], elite[:, 0], best)
            best_cost = torch.minimum(best_cost, low)
            mean = elite.mean(1)
            std = elite.std(1, unbiased=False).clamp_min(min_std)
        predictions = predictor.rollout(starts[level], best, predictor_context=contexts[level])
        plans.append(LevelPlan(best, predictions, best_cost))
    return HierarchicalPlan(plans[-1].actions, tuple(reversed(plans)))
