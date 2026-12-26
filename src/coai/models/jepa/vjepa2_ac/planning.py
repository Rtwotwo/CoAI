"""Offline goal-conditioned planning with V-JEPA 2-AC.

Equation 5, Figure 7, Section 4 and Appendix B.2 (energy, CEM and budgets)
https://arxiv.org/html/2506.09985v1
Terminal patch reduction and feature normalization
https://github.com/facebookresearch/vjepa2/blob/main/notebooks/energy_landscape_example.ipynb
"""

import math
from typing import Callable, NamedTuple

import torch
from torch import Tensor

from .modeling_vjepa2_ac import VJEPA2ACModel


class VJEPA2ACPlan(NamedTuple):
    """Final CEM mean, its replayed patch trajectory and its terminal energy."""

    actions: Tensor
    predictions: Tensor
    cost: Tensor

    def shifted_mean(self) -> Tensor:
        """Drop the first action and append zeros for an optional warm start."""
        return torch.cat((self.actions[:, 1:], torch.zeros_like(self.actions[:, :1])), dim=1)


def latent_goal_cost(predictions: Tensor, goal: Tensor) -> Tensor:
    """Return terminal mean L1 for [B,H,P,D] and [B,P,D] in the same feature space."""
    if (predictions.ndim != 4 or not predictions.numel()
            or goal.shape != predictions[:, -1].shape or goal.device != predictions.device
            or not predictions.is_floating_point() or not goal.is_floating_point()):
        raise ValueError("Expected floating predictions [B,H,P,D] and goal [B,P,D] on one device")
    dtype = torch.float64 if torch.float64 in (predictions.dtype, goal.dtype) else torch.float32
    return (predictions[:, -1].to(dtype) - goal.to(dtype)).abs().mean(dim=(1, 2))


def _check_tensor(name, value, shape, reference):
    if (not isinstance(value, Tensor) or value.shape != shape or value.device != reference.device
            or value.dtype != reference.dtype or not value.isfinite().all()):
        raise ValueError(f"Expected finite {name} of shape {shape} matching start dtype and device")


def _source_states(states, actions, motion_model):
    if motion_model is None:
        return states
    # The last action needs its source state only. Never feed a successor
    # as the state conditioning the action that produced it.
    history = [states]
    for action in actions[:, :-1].unbind(1):
        successor = motion_model(history[-1], action)
        _check_tensor("motion_model output", successor, states.shape, states)
        history.append(successor)
    return torch.stack(history, dim=1)


@torch.no_grad()
def plan_vjepa2_ac(
    model: VJEPA2ACModel, start: Tensor, goal: Tensor, states: Tensor, *,
    horizon: int = 1, motion_model: Callable[[Tensor, Tensor], Tensor] | None = None,
    extrinsics: Tensor | None = None, candidates: int = 800, elites: int = 10,
    iterations: int = 10, chunk_size: int = 32, seed: int = 0,
    action_radius: float | None = 0.075, initial_mean: Tensor | None = None,
) -> VJEPA2ACPlan:
    """Fit independent action Gaussians to each batch row's lowest-energy sequences.

    Supply raw start and goal patches [B,P,D]. Pass fixed source states [B,H,A]
    or an initial [B,A] and a deterministic, row-wise motion_model(state, action)
    returning the next state. A single step only needs the initial state.
    Optional camera poses [B,H,A-1] are fixed across candidates.

    The paper starts each solve at zero mean and unit variance. CoAI optionally
    seeds the mean with [B,H,A], rescales out-of-ball actions radially, and
    streams the population in chunks with stable ties in sampling order.
    """
    sizes = (horizon, candidates, elites, iterations, chunk_size)
    if any(type(n) is not int or n < 1 for n in sizes) or elites > candidates:
        raise ValueError("Expected positive CEM sizes and elites <= candidates")
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    if action_radius is not None and (type(action_radius) not in (int, float) or not 0 < action_radius < math.inf):
        raise ValueError("Expected a positive finite action_radius or None")
    cfg = model.config
    if not isinstance(start, Tensor) or start.ndim != 3 or not start.is_floating_point() or not start.numel():
        raise ValueError("Expected nonempty floating start [B,P,D]")
    batch, width = start.size(0), cfg.action_dim
    shape = (batch, horizon, width)
    _check_tensor("start", start, (batch, cfg.patches, cfg.dim), start)
    _check_tensor("goal", goal, start.shape, start)
    if motion_model is None:
        if horizon == 1 and isinstance(states, Tensor) and states.ndim == 2:
            states = states[:, None]
        _check_tensor("states (or supply a motion_model)", states, shape, start)
    else:
        if not callable(motion_model):
            raise ValueError("Expected a callable motion_model(state, action)")
        _check_tensor("initial states", states, (batch, width), start)
    if cfg.use_extrinsics:
        _check_tensor("extrinsics", extrinsics, (batch, horizon, width - 1), start)
    elif extrinsics is not None:
        raise ValueError("Enable use_extrinsics to supply extrinsics")

    target = model._normalize(goal)

    def evaluate(actions):
        count = actions.size(0) // batch
        source = _source_states(states.repeat_interleave(count, 0), actions, motion_model)
        camera = None if extrinsics is None else extrinsics.repeat_interleave(count, 0)
        predictions = model.rollout(start.repeat_interleave(count, 0), actions, source, camera)
        costs = latent_goal_cost(predictions, target.repeat_interleave(count, 0))
        if not costs.isfinite().all():
            raise FloatingPointError("Nonfinite V-JEPA 2-AC planning cost")
        return predictions, costs

    dtype = torch.float64 if start.dtype == torch.float64 else torch.float32
    mean = torch.zeros(shape, dtype=dtype, device=start.device)
    if initial_mean is not None:
        _check_tensor("initial_mean", initial_mean, shape, start)
        mean = initial_mean.to(dtype)
    std = torch.ones_like(mean)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(iterations):
        elite = mean.new_empty((batch, 0, horizon, width))
        scores = mean.new_empty((batch, 0))
        for offset in range(0, candidates, chunk_size):
            count = min(chunk_size, candidates - offset)
            # A fixed draw shape per candidate keeps the CPU normal stream
            # independent of chunk boundaries, even for the last partial chunk.
            noise = torch.stack([
                torch.randn(shape, generator=rng, device="cpu", dtype=dtype)
                for _ in range(count)
            ], dim=1).to(start.device)
            samples = mean[:, None] + std[:, None] * noise
            if action_radius is not None:
                norm = samples.abs().sum(-1, keepdim=True)
                samples = samples * (action_radius / norm.clamp_min(action_radius))
            samples = samples.to(start.dtype)
            costs = evaluate(samples.flatten(0, 1))[1].view(batch, count)

            # Only earlier elites can still enter the global top k.
            scores = torch.cat((scores, costs), dim=1)
            pool = torch.cat((elite, samples.to(dtype)), dim=1)
            keep = scores.argsort(dim=1, stable=True)[:, :elites]
            scores = scores.gather(1, keep)
            elite = torch.take_along_dim(pool, keep[:, :, None, None], dim=1)
        std, mean = torch.std_mean(elite, dim=1, correction=0)

    # Figure 7 selects the fitted mean. It may never have been sampled.
    actions = mean.to(start.dtype)
    predictions, cost = evaluate(actions)
    return VJEPA2ACPlan(actions, predictions, cost)
