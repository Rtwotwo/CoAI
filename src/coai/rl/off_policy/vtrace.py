"""Off-policy value targets for trajectories collected by a lagging actor."""
# IMPALA V-trace, https://arxiv.org/abs/1802.01561

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class VTraceTargets:
    """Detached critic targets and action advantages aligned to valid transitions."""

    values: Tensor
    advantages: Tensor
    clipped_rho: Tensor


@torch.no_grad()
def vtrace(
    target_log_probs: Tensor,
    behavior_log_probs: Tensor,
    rewards: Tensor,
    values: Tensor,
    terminated: Tensor,
    *,
    valid: Tensor | None = None,
    gamma: float = 0.99,
    trace_lambda: float = 1.0,
    rho_clip: float = 1.0,
    c_clip: float = 1.0,
    policy_clip: float = 1.0,
) -> VTraceTargets:
    """Compute IMPALA V-trace corrections in a reverse scan.

    Args:
        target_log_probs: Current action log probabilities, shape [B, T].
        behavior_log_probs: Frozen sampling log probabilities, shape [B, T].
        rewards: Environment rewards for the observed actions.
        values: Critic predictions, shape [B, T + 1]. For a row of length L,
            column L is the bootstrap for a truncation at that boundary.
        terminated: Boolean flags cutting both the bootstrap and the trace.
        valid: Optional boolean prefix mask for right-padded trajectories.
        gamma: Discount applied only across nonterminal transitions.
        trace_lambda: Additional attenuation of the correction trace.
        rho_clip: Importance cap for individual temporal difference errors.
        c_clip: Importance cap for propagating future corrections backwards.
        policy_clip: Independent importance cap for actor advantages.

    Invalid transitions return zeros. Multiple complete episodes can occupy
    a single row when their last transitions are marked as terminated.
    """
    shape = rewards.shape
    if rewards.ndim != 2 or not rewards.numel() or values.shape != (shape[0], shape[1] + 1):
        raise ValueError("Expect [B, T] rewards and [B, T + 1] critic values")
    if any(item.shape != shape for item in (target_log_probs, behavior_log_probs, terminated)):
        raise ValueError("All transition tensors must align")
    if terminated.dtype != torch.bool:
        raise TypeError("Episode boundaries must be boolean")
    if valid is None:
        valid = torch.ones_like(terminated)
    if valid.shape != shape or valid.dtype != torch.bool:
        raise ValueError("Expected a boolean validity matrix")
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Each trajectory must be a nonempty right-padded prefix")
    if not 0 <= gamma <= 1 or not 0 <= trace_lambda <= 1:
        raise ValueError("Discount and trace factors must lie in [0, 1]")
    if not all(math.isfinite(x) and x > 0 for x in (rho_clip, c_clip, policy_clip)):
        raise ValueError("Importance caps must be positive and finite")
    if c_clip > rho_clip:
        raise ValueError("The trace cap cannot exceed the TD-error cap")

    dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    current = target_log_probs.to(dtype).masked_fill(~valid, 0)
    behavior = behavior_log_probs.to(dtype).masked_fill(~valid, 0)
    log_ratio = current - behavior

    def capped(limit: float) -> Tensor:
        # Clip before exponentiation, including for severely stale actors.
        return log_ratio.clamp_max(math.log(limit)).exp().masked_fill(~valid, 0)

    rho = capped(rho_clip)
    trace = trace_lambda * capped(c_clip)
    alive = valid & ~terminated
    discount = gamma * alive.to(dtype)
    base = values[:, :-1].to(dtype).masked_fill(~valid, 0)
    following = values[:, 1:].to(dtype).masked_fill(~alive, 0)
    immediate = rewards.to(dtype).masked_fill(~valid, 0)
    delta = rho * (immediate + discount * following - base)

    correction = torch.zeros_like(base[:, 0])
    targets = torch.empty_like(base)
    advantages = torch.empty_like(base)
    policy_ratio = capped(policy_clip)
    for t in reversed(range(shape[1])):
        # At entry, correction is v[t+1] - V[t+1]. It vanishes in padding,
        # so the last nonterminal transition uses its own bootstrap column.
        boot = following[:, t] + correction
        advantages[:, t] = policy_ratio[:, t] * (
            immediate[:, t] + discount[:, t] * boot - base[:, t]
        )
        correction = delta[:, t] + discount[:, t] * trace[:, t] * correction
        targets[:, t] = base[:, t] + correction
    return VTraceTargets(targets, advantages, rho)


def vtrace_loss(
    log_probs: Tensor,
    values: Tensor,
    targets: VTraceTargets,
    valid: Tensor | None = None,
    *,
    value_coef: float = 0.5,
) -> Tensor:
    """Combine actor and squared critic losses over the same valid actions.

    Supply the original differentiable policy scores and T + 1 critic
    predictions. Bootstrap values and target construction are excluded
    from the backward pass. Pass the same mask used to compute targets.
    """
    if log_probs.ndim != 2 or values.shape != (log_probs.size(0), log_probs.size(1) + 1):
        raise ValueError("Provide transition scores and one extra bootstrap value")
    if targets.values.shape != log_probs.shape or targets.advantages.shape != log_probs.shape:
        raise ValueError("Targets must align to the observed transitions")
    if not math.isfinite(value_coef) or value_coef < 0:
        raise ValueError("The critic weight must be finite and nonnegative")
    if valid is None:
        valid = torch.ones_like(log_probs, dtype=torch.bool)
    if valid.dtype != torch.bool or valid.shape != log_probs.shape or not valid.any():
        raise ValueError("At least one valid action is required")
    actor = -(log_probs[valid] * targets.advantages.detach()[valid]).mean()
    critic = (values[:, :-1][valid] - targets.values.detach()[valid]).square().mean()
    return actor + 0.5 * value_coef * critic
