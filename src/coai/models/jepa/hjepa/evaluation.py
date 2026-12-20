"""Latent prediction diagnostics and closed-loop evaluation for H-JEPA.

No environment library is required. The rollout interface takes an explicit
transition function so deterministic simulators and vectorized tasks can share
the same planning loop. State observations and success criteria are provided
by the caller. Predicted latent distances alone do not define task success.
"""

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from .configuration_hjepa import PredictorContext
from .modeling_hjepa import HJEPAModel
from .training import Episode


@contextmanager
def _evaluate(model):
    """Preserve heterogeneous training flags, even if a simulator raises."""
    previous = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in previous:
            module.training = training


@dataclass(frozen=True)
class Forecast:
    """Mean squared error at each prediction horizon in one latent space.

    For upper levels the primitive offset measures time between windows.
    Overlapping state windows may share observations. Compare models with
    the same temporal geometry when using these numbers as a baseline.
    """

    offsets: Tensor
    count: Tensor
    open_loop: Tensor
    one_step: Tensor
    persistence: Tensor
    target_std: Tensor


class _Accumulation:
    """Accumulate unequal clip lengths without giving short batches extra weight."""

    def __init__(self, config, level: int, horizon: int, device):
        self.stride = 1
        for stride in config.strides[:level]:
            self.stride *= stride
        self.count = torch.zeros(horizon, dtype=torch.long, device=device)
        self.errors = torch.zeros(3, horizon, dtype=torch.float64, device=device)
        self.total = torch.zeros(horizon, config.dim, dtype=torch.float64, device=device)
        self.square = torch.zeros_like(self.total)

    def observe(self, predictor, states: Tensor, actions: Tensor, context: int) -> None:
        length = min(self.count.numel(), actions.size(1))
        controls = actions[:, :length]
        expected = states[:, 1:length + 1]
        # Only the teacher-forced metric can use observations after t=0.
        # The other two predictions share the same starting representation.
        rollout = predictor.rollout(states[:, 0], controls, predictor_context=context)
        teacher = predictor(states[:, :length], controls)
        fixed = states[:, :1].expand_as(rollout)
        errors = torch.stack([rollout, teacher, fixed]).float() - expected.float()
        if not errors.isfinite().all():
            raise FloatingPointError("Nonfinite forecast")
        self.errors[:, :length] += errors.double().square().mean(-1).sum(1)
        self.total[:length] += expected.double().sum(0)
        self.square[:length] += expected.double().square().sum(0)
        self.count[:length] += states.size(0)

    def finish(self) -> Forecast:
        valid = self.count > 0
        count = self.count[valid]
        offsets = torch.arange(1, count.numel() + 1, device=count.device) * self.stride
        errors = self.errors[:, valid] / count[None]
        mean = self.total[valid] / count[:, None]
        variance = self.square[valid] / count[:, None] - mean.square()
        std = variance.clamp_min(0).sqrt().mean(dim=-1)
        return Forecast(offsets, count, *errors.unbind(), std)


def evaluate_forecasts(
    model: HJEPAModel, batches: Iterable[Episode], *, horizon: int = 8,
    predictor_context: PredictorContext = "train",
) -> tuple[Forecast, ...]:
    """Compare autoregressive prediction, teacher forcing and state persistence.

    Provide batched episodes with shapes [B,T,...] and [B,T-1,A]. Sequence
    lengths and batch sizes can vary between calls to the iterator. Every
    clip starts one forecast at its first state. No target or encoder state
    is retained between batches. Results stay on the model device.
    """
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Use a positive forecast horizon")
    device = next(model.parameters()).device
    contexts = model.config.contexts(predictor_context)
    records = [
        _Accumulation(model.config, index, horizon, device)
        for index in range(model.config.levels)
    ]
    with _evaluate(model):
        for observations, actions in batches:
            if not observations.size(0):
                raise ValueError("Empty forecast batch")
            levels = model.encode(observations.to(device), actions.to(device))
            for record, predictor, level, context in zip(records, model.predictors, levels, contexts):
                record.observe(predictor, *level, context)
    if not records[0].count[0]:
        raise ValueError("Provide at least one evaluation batch")
    return tuple(record.finish() for record in records)


class Transition(NamedTuple):
    """One step of a batched simulator, with terminal and success indicators."""

    observations: Tensor
    terminal: Tensor
    success: Tensor


@dataclass(frozen=True)
class PlanningTrace:
    """Execution records in primitive time, with a separate replanning clock.

    The state trajectory includes the initial observation. Padding after
    termination repeats the final observation and contains zero controls.
    Costs are indexed by planning round, batch and abstraction level.
    Inactive rows have a cost of NaN and a false entry in planned.
    """

    observations: Tensor
    actions: Tensor
    valid: Tensor
    success: Tensor
    terminal: Tensor
    costs: Tensor
    planned: Tensor
    replanned_at: Tensor

    @property
    def lengths(self) -> Tensor:
        return self.valid.sum(1)

    @property
    def success_rate(self) -> Tensor:
        return self.success.float().mean()

    def success_by_step(self, budget: int) -> Tensor:
        """Fraction of trials solved within each primitive action budget.

        The denominator includes failed and unfinished rows. Report only
        observed horizons unless every row has already reached an outcome.
        The first element measures success after one primitive action.
        """
        if type(budget) is not int or budget < 1:
            raise ValueError("Expected a positive primitive budget")
        if budget > self.valid.size(1) and not (self.terminal | self.success).all():
            raise ValueError("Requested horizon exceeds the measured time budget")
        steps = torch.arange(1, budget + 1, device=self.valid.device)
        within = self.lengths[:, None] <= steps
        return (within & self.success[:, None]).float().mean(0)


def _validate_step(step: Transition, previous: Tensor) -> None:
    obs, terminal, success = step
    if obs.shape != previous.shape or obs.dtype != previous.dtype or obs.device != previous.device:
        raise ValueError("The simulator changed the observation contract")
    if not obs.isfinite().all():
        raise FloatingPointError("Nonfinite simulator output")
    for flag in (terminal, success):
        if flag.shape != (previous.size(0),) or flag.dtype != torch.bool or flag.device != previous.device:
            raise ValueError("The simulator must return two boolean batch vectors")


def evaluate_planning(
    model: HJEPAModel, initial: Tensor, goal: Tensor,
    transition: Callable[[Tensor, Tensor, Tensor], Transition], *,
    max_steps: int, execute: int = 1, **planner_options,
) -> PlanningTrace:
    """Replan from measured states until success, termination or timeout.

    The simulator receives (row_ids, observations, primitive_actions) for the
    active subset. Row IDs are stable original indices even as the population
    shrinks. The callback must return observations in the same row order.
    Successful rows stop immediately, including when the simulator does not
    mark success as terminal. Timeout leaves the terminal flag unset.

    With execute=1 this implements receding-horizon control. Larger values
    commit to a prefix of a plan. The next planning round always starts at
    the most recent measured observation, never at a predicted latent state.
    """
    if any(type(limit) is not int or limit <= 0 for limit in (max_steps, execute)):
        raise ValueError("Positive execution limits are required")
    if initial.ndim not in (2, 4) or not initial.numel() or initial.shape != goal.shape:
        raise ValueError("Expected equal nonempty state or image batches")
    if initial.device != goal.device or initial.dtype != goal.dtype:
        raise ValueError("Initial and goal observations must share dtype and device")
    size, device = initial.size(0), initial.device
    success = torch.zeros(size, device=device, dtype=torch.bool)
    terminal = torch.zeros_like(success)
    states = [initial.detach().clone()]
    actions, valid, costs, planned, times = [], [], [], [], []
    with _evaluate(model):
        while len(actions) < max_steps:
            mask = ~(success | terminal)
            rows = mask.nonzero(as_tuple=True)[0]
            if not rows.numel():
                break
            plan = model.plan(states[-1][rows], goal[rows], **planner_options)
            if execute > plan.actions.size(1):
                raise ValueError("Execution prefix exceeds the primitive plan")
            recorded = torch.full((size, model.config.levels), torch.nan, device=device)
            recorded[rows] = torch.stack([level.cost for level in plan.levels], dim=1).float()
            costs.append(recorded)
            planned.append(mask)
            times.append(len(actions))
            controls = initial.new_zeros(size, execute, model.config.action_dim)
            controls[rows] = plan.actions[:, :execute].to(controls)
            for i in range(min(execute, max_steps - len(actions))):
                live = ~(success | terminal)
                ids = live.nonzero(as_tuple=True)[0]
                if not ids.numel():
                    break
                action = controls[:, i].masked_fill(~live[:, None], 0)
                previous = states[-1][ids]
                result = transition(ids.clone(), previous.clone(), action[ids])
                _validate_step(result, previous)
                next_state = states[-1].clone()
                next_state[ids] = result.observations
                terminal[ids] = result.terminal
                success[ids] = result.success
                states.append(next_state)
                valid.append(live)
                actions.append(action)
    return PlanningTrace(
        torch.stack(states, 1), torch.stack(actions, 1), torch.stack(valid, 1),
        success, terminal, torch.stack(costs), torch.stack(planned),
        torch.tensor(times, dtype=torch.long, device=device),
    )


@dataclass(frozen=True)
class PlanningSummary:
    """Episode-weighted metrics for a collection of independent trial batches."""

    episodes: int
    successes: int
    failed_terminal: int
    timeouts: int
    mean_steps: float
    mean_replans: float
    mean_success_steps: float | None
    mean_latent_cost: tuple[float, ...]

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes


def summarize_planning(traces: Iterable[PlanningTrace]) -> PlanningSummary:
    """Combine different batch sizes and time budgets without averaging ratios.

    Success has priority over a simultaneous terminal flag. Mean latent
    cost describes planning rounds, so it is weighted by the number of
    active plans. Successful episode length is undefined if every trial
    failed. Distances at different levels remain separate because their
    units and forecast horizons may differ.
    """
    episodes = successes = failed = steps = success_steps = replans = 0
    summed = None
    for trace in traces:
        lengths = trace.lengths
        if lengths.shape != trace.success.shape or trace.terminal.shape != trace.success.shape:
            raise ValueError("Inconsistent outcome dimensions")
        active_cost = trace.costs[trace.planned]
        if active_cost.ndim != 2 or not active_cost.numel() or not active_cost.isfinite().all():
            raise ValueError("Missing or invalid planning costs")
        totals = active_cost.double().sum(0).cpu()
        if summed is None:
            summed = torch.zeros_like(totals)
        if summed.shape != totals.shape:
            raise ValueError("Cannot merge different hierarchy depths")
        summed += totals
        episodes += lengths.numel()
        successes += int(trace.success.sum())
        failed += int((trace.terminal & ~trace.success).sum())
        steps += int(lengths.sum())
        success_steps += int(lengths[trace.success].sum())
        replans += active_cost.size(0)
    if not episodes:
        raise ValueError("No evaluation episodes")
    return PlanningSummary(
        episodes, successes, failed, episodes - successes - failed,
        steps / episodes, replans / episodes,
        success_steps / successes if successes else None,
        tuple((summed / replans).tolist()),
    )
