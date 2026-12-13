"""Batch-first policy optimization primitives without trainer dependencies."""
# GAE reference: https://arxiv.org/abs/1506.02438
# PPO reference: https://arxiv.org/abs/1707.06347

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy


def token_log_probs(logits: Tensor, tokens: Tensor) -> Tensor:
    """Score observed next tokens, returning [batch, time - 1] log probabilities.

    Pass full sequences including prompts. A response mask must use the same
    one-token shift, so its first element refers to tokens[:, 1].
    """
    if logits.ndim != 3 or logits.shape[:2] != tokens.shape or tokens.size(1) < 2:
        raise ValueError("Expected aligned logits and token IDs with at least two steps")
    return -cross_entropy(logits[:, :-1].float().transpose(1, 2), tokens[:, 1:], reduction="none")


@torch.no_grad()
def gae(rewards: Tensor, values: Tensor, terminated: Tensor,
        gamma: float = 0.99, lam: float = 0.95) -> tuple[Tensor, Tensor]:
    """Compute generalized advantages and critic targets over a rollout.

    Rewards and terminal flags have shape [batch, time]. Values include an
    extra bootstrap column. True terminal flags cut both bootstrap and trace;
    end truncated rollouts with the actual next-state value, not a reset state.
    """
    if rewards.ndim != 2 or terminated.shape != rewards.shape or values.shape != (
        rewards.size(0), rewards.size(1) + 1
    ):
        raise ValueError("Expected aligned rollouts and one extra bootstrap value")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lam must lie in [0, 1]")
    discount = gamma * (~terminated.bool()).float()
    deltas = rewards + discount * values[:, 1:] - values[:, :-1]
    advantages = torch.empty_like(deltas)
    trace = torch.zeros_like(values[:, -1])
    for step in reversed(range(rewards.size(1))):
        trace = deltas[:, step] + lam * discount[:, step] * trace
        advantages[:, step] = trace
    return advantages, advantages + values[:, :-1]


@torch.no_grad()
def group_advantages(rewards: Tensor) -> Tensor:
    """Standardize [prompts, completions] rewards within each GRPO group."""
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("Each prompt needs at least two completions")
    rewards = rewards.float()
    std, mean = torch.std_mean(rewards, dim=1, unbiased=False, keepdim=True)
    return (rewards - mean) / std.clamp_min(1e-6)


def ppo_loss(log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor,
             mask: Tensor | None = None, clip: float = 0.2) -> Tensor:
    """Return the negative clipped policy surrogate averaged over valid actions.

    All tensors have the same shape. Only current log probabilities receive
    gradients. The caller owns value regression, entropy and KL penalties.
    """
    if old_log_probs.shape != log_probs.shape or advantages.shape != log_probs.shape:
        raise ValueError("Policy tensors must have identical shapes")
    if not 0 <= clip < 1:
        raise ValueError("clip must lie in [0, 1)")
    if mask is not None:
        if mask.shape != log_probs.shape or mask.dtype != torch.bool:
            raise ValueError("Expected an aligned boolean action mask")
        log_probs, old_log_probs, advantages = log_probs[mask], old_log_probs[mask], advantages[mask]
    if not log_probs.numel():
        raise ValueError("At least one valid action is required")
    ratio = (log_probs.float() - old_log_probs.detach().float()).exp()
    weights = advantages.detach()
    return -torch.minimum(ratio * weights, ratio.clamp(1 - clip, 1 + clip) * weights).mean()
