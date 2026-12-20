"""Sequence rollouts shared by policy-gradient trainers."""
# PPO reference: https://arxiv.org/abs/1707.06347

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..generation import GenerationMixin
from .projection import _check_tiled_model
from .scoring import linear_action_stats


@dataclass(frozen=True)
class Rollout:
    """Frozen behavior-policy data aligned to generated actions only.

    Tokens contain prompt and response. Other matrices start with the first
    generated action. EOS is an action; repeated padding after it is not.
    """

    tokens: Tensor
    prompt_length: int
    mask: Tensor
    old_log_probs: Tensor
    advantages: Tensor
    rewards: Tensor
    reference: Tensor | None = None
    old_values: Tensor | None = None
    returns: Tensor | None = None

    def __post_init__(self) -> None:
        shape = self.tokens[:, self.prompt_length:].shape
        if self.tokens.ndim != 2 or self.prompt_length < 1 or not shape[1]:
            raise ValueError("Rollouts need both prompt and generated tokens")
        if self.mask.dtype != torch.bool or self.mask.shape != shape or not self.mask.any(1).all():
            raise ValueError("Each response must contain at least one action")
        if self.rewards.shape != (shape[0],):
            raise ValueError("Expected one reward per response")
        if (self.old_values is None) != (self.returns is None):
            raise ValueError("Critic targets and old values must be supplied together")
        for item in (self.old_log_probs, self.advantages, self.reference, self.old_values, self.returns):
            if item is not None and (item.shape != shape or item.requires_grad):
                raise ValueError("Rollout data must be detached and response-aligned")

    def batches(self, size: int, generator: torch.Generator | None = None):
        """Shuffle whole sequences, never independent tokens from different prefixes."""
        if size < 1:
            raise ValueError("Minibatch size must be positive")
        order = torch.randperm(self.tokens.size(0), device=self.tokens.device, generator=generator)
        for indices in order.split(size):
            yield Rollout(
                self.tokens[indices], self.prompt_length, self.mask[indices],
                self.old_log_probs[indices], self.advantages[indices], self.rewards[indices],
                None if self.reference is None else self.reference[indices],
                None if self.old_values is None else self.old_values[indices],
                None if self.returns is None else self.returns[indices],
            )


class ActorCritic(nn.Module):
    """Share one decoder trunk for next-token logits and a scalar pre-action value."""

    def __init__(self, policy: GenerationMixin):
        super().__init__()
        self.policy = policy
        self.value = nn.Linear(policy.config.dim, 1, device=policy.embedding.weight.device,
                               dtype=policy.embedding.weight.dtype)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Return policy logits and state values at the same autoregressive positions."""
        hidden = self.policy.encode(tokens)
        return self.policy.output(hidden), self.value(hidden).squeeze(-1).float()


def response_mask(responses: Tensor, eos_token_id: int | None) -> Tensor:
    """Mark the first EOS inclusive without relying on a distinct padding token."""
    if eos_token_id is None:
        return torch.ones_like(responses, dtype=torch.bool)
    hits = responses.eq(eos_token_id).long()
    return hits.cumsum(-1).sub(hits).eq(0)


def evaluate_actions(
    actor: ActorCritic | GenerationMixin,
    tokens: Tensor,
    prompt_length: int,
    temperature: float,
    *,
    mask: Tensor | None = None,
    token_chunk_size: int = 128,
    vocab_chunk_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Score the temperature-adjusted distribution used for on-policy sampling.

    With a vocabulary tile size, project only the response features. Masked
    statistics are zero in that path. Value estimates cover the full response
    in either mode, including the pre-action baseline at the first EOS.
    """
    actions = tokens[:, prompt_length:]
    offset = prompt_length - 1
    if vocab_chunk_size is not None:
        critic = isinstance(actor, ActorCritic)
        if critic and (type(actor) is not ActorCritic or actor._forward_hooks or actor._forward_pre_hooks
                       or actor._backward_hooks or actor._backward_pre_hooks):
            raise ValueError("Use dense scoring for a custom or hooked ActorCritic")
        policy = actor.policy if critic else actor
        _check_tiled_model(policy)
        hidden = policy.encode(tokens[:, :-1])[:, offset:]
        selected, entropy = linear_action_stats(
            hidden, policy.output, actions, mask, temperature=temperature,
            token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size,
        )
        values = actor.value(hidden).squeeze(-1).float() if critic else None
        return selected, entropy, values
    if isinstance(actor, ActorCritic):
        logits, values = actor(tokens[:, :-1])
        values = values[:, offset:]
    else:
        logits, values = actor(tokens[:, :-1]), None
    scores = logits[:, offset:].float() / temperature
    log_probs = scores.log_softmax(-1)
    selected = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return selected, entropy, values


def masked_mean(inputs: Tensor, mask: Tensor, *, per_sequence: bool = False) -> Tensor:
    """Average over valid tokens or give every completion equal total weight."""
    valid = inputs.masked_fill(~mask, 0)
    if per_sequence:
        return (valid.sum(-1) / mask.sum(-1).clamp_min(1)).mean()
    return valid.sum() / mask.sum().clamp_min(1)


def whiten(inputs: Tensor, mask: Tensor) -> Tensor:
    """Standardize only valid positions; retain a singleton's training signal."""
    valid = inputs[mask]
    if valid.numel() <= 1:
        return inputs.masked_fill(~mask, 0)
    std, mean = torch.std_mean(valid, unbiased=False)
    return ((inputs - mean) / std.clamp_min(1e-6)).masked_fill(~mask, 0)
