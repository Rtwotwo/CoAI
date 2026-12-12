"""On-policy language model trainers with explicit sampling and update boundaries."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from ..models import CausalLM
from .grouped import Baseline, gspo_loss, relative_advantages
from .objectives import gae
from .rollout import ActorCritic, Rollout, evaluate_actions, masked_mean, response_mask, whiten

Reward = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class PolicyConfig:
    """Sampling and optimization settings shared across policy trainers.

    max_new_tokens defines a finite horizon: reaching it terminates a response.
    kl_coef weights a reference-policy penalty; target_kl instead limits how
    far the new policy may move from the sampled behavior policy in one update.
    """

    max_new_tokens: int = 32
    eos_token_id: int | None = None
    temperature: float = 1.0
    epochs: int = 2
    batch_size: int = 8
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_coef: float = 0.0
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    target_kl: float | None = None

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.max_new_tokens) < 1:
            raise ValueError("Batch size, epochs and horizon must be positive")
        if not self.temperature > 0 or not self.max_grad_norm > 0:
            raise ValueError("Training requires positive temperature and gradient bound")
        if not 0 <= self.clip_low < 1 or not 0 <= self.clip_high:
            raise ValueError("Invalid asymmetric policy clipping interval")
        if min(self.kl_coef, self.entropy_coef) < 0:
            raise ValueError("Regularization weights cannot be negative")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("The KL stopping threshold must be positive")


@dataclass(frozen=True)
class PPOConfig(PolicyConfig):
    """Critic loss, generalized advantage and value-clipping parameters."""

    gamma: float = 1.0
    lam: float = 0.95
    value_coef: float = 0.5
    value_clip: float | None = 0.2
    normalize_advantages: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.gamma <= 1 or not 0 <= self.lam <= 1:
            raise ValueError("Discount and trace factors must lie in [0, 1]")
        if self.value_coef < 0 or (self.value_clip is not None and self.value_clip < 0):
            raise ValueError("Value clipping and weighting must be nonnegative")


@dataclass(frozen=True)
class GRPOConfig(PolicyConfig):
    """Number of responses per prompt and aggregation rule for relative policy updates."""

    group_size: int = 4
    per_sequence: bool = True
    importance: Literal["token", "sequence"] = "token"
    baseline: Baseline = "standardize"

    def __post_init__(self):
        super().__post_init__()
        if self.group_size < 2:
            raise ValueError("Relative rewards need at least two responses per prompt")
        if self.importance not in ("token", "sequence"):
            raise ValueError("Choose token or sequence importance weighting")
        if self.importance == "sequence" and not self.per_sequence:
            raise ValueError("Sequence ratios require equal response weighting")
        if self.baseline not in ("center", "standardize", "leave_one_out"):
            raise ValueError("Invalid group baseline")


class _PolicyTrainer:
    """Keep behavior scores fixed across minibatches and optimizer epochs."""

    def __init__(
        self, actor: CausalLM | ActorCritic, optimizer: Optimizer, config: PolicyConfig,
        reference: CausalLM | None,
    ):
        self.actor, self.optimizer, self.config = actor, optimizer, config
        self.policy = actor.policy if isinstance(actor, ActorCritic) else actor
        self.reference = reference
        if config.kl_coef and reference is None:
            raise ValueError("KL regularization requires an independent reference policy")
        if reference is self.policy:
            raise ValueError("The reference cannot be the mutable policy")
        optimized = {parameter for group in optimizer.param_groups for parameter in group["params"]}
        if reference is not None and any(param in optimized for param in reference.parameters()):
            raise ValueError("Reference parameters must not receive optimizer updates")
        if any(param.requires_grad and param not in optimized for param in actor.parameters()):
            raise ValueError("Include all trainable policy and critic parameters in the optimizer")

    @torch.no_grad()
    def collect(
        self, prompts: Tensor, reward: Reward, *, generator: torch.Generator | None = None,
    ) -> Rollout:
        """Sample responses and score them before any optimizer update.

        The reward callback receives repeated prompts, generated response IDs,
        and a boolean response mask. It must return one finite scalar per row.
        """
        if prompts.ndim != 2 or not prompts.numel():
            raise ValueError("Expected nonempty unpadded prompt rows")
        config = self.config
        if isinstance(config, GRPOConfig):
            prompts = prompts.repeat_interleave(config.group_size, dim=0)
        length = prompts.size(1)
        tokens = self.policy.generate(
            prompts, config.max_new_tokens, temperature=config.temperature,
            eos_token_id=config.eos_token_id, generator=generator,
        )
        responses = tokens[:, length:]
        mask = response_mask(responses, config.eos_token_id)
        rewards = reward(prompts, responses, mask).to(device=tokens.device, dtype=torch.float32)
        if rewards.shape != (tokens.size(0),) or not rewards.isfinite().all():
            raise ValueError("Reward must be a finite vector with one score per sequence")
        previous, _, values = evaluate_actions(self.actor, tokens, length, config.temperature)
        baseline = None
        if self.reference is not None:
            baseline = evaluate_actions(self.reference, tokens, length, config.temperature)[0]
        if isinstance(config, GRPOConfig):
            grouped = relative_advantages(rewards.reshape(-1, config.group_size), config.baseline)
            advantages = grouped.flatten()[:, None].expand_as(previous).masked_fill(~mask, 0)
            return Rollout(tokens, length, mask, previous, advantages, rewards, baseline)

        # Only the final valid transition receives the sequence-level reward.
        terminal = mask.sum(1, keepdim=True) - 1
        dense_rewards = torch.zeros_like(previous).scatter_(1, terminal, rewards[:, None])
        done = ~mask
        done.scatter_(1, terminal, True)
        bootstrap = nn.functional.pad(values.masked_fill(~mask, 0), (0, 1))
        advantages, returns = gae(dense_rewards, bootstrap, done, config.gamma, config.lam)
        if config.normalize_advantages:
            advantages = whiten(advantages, mask)
        return Rollout(tokens, length, mask, previous, advantages, rewards, baseline, values, returns)

    def objective(self, batch: Rollout) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute clipped policy, optional clipped value, entropy and reference KL terms."""
        config = self.config
        current, entropy, values = evaluate_actions(
            self.actor, batch.tokens, batch.prompt_length, config.temperature
        )
        per_sequence = isinstance(config, GRPOConfig) and config.per_sequence

        def reduce(items: Tensor) -> Tensor:
            return masked_mean(items, batch.mask, per_sequence=per_sequence)

        log_ratio = (current - batch.old_log_probs).masked_fill(~batch.mask, 0)
        ratio = log_ratio.exp()
        clipped = ratio.clamp(1 - config.clip_low, 1 + config.clip_high)
        if isinstance(config, GRPOConfig) and config.importance == "sequence":
            # Collection broadcasts one fixed advantage over each response.
            # Recover it before reducing the surrogate over whole responses.
            advantage = batch.advantages.masked_fill(~batch.mask, 0).sum(-1) / batch.mask.sum(-1)
            sequence = gspo_loss(
                current, batch.old_log_probs, advantage, batch.mask,
                clip_low=config.clip_low, clip_high=config.clip_high,
            )
            policy = sequence.loss
            clip_fraction = sequence.clip_fraction
        else:
            policy = -reduce(torch.minimum(ratio * batch.advantages, clipped * batch.advantages))
            clip_fraction = reduce((ratio != clipped).float()).detach()
        value_loss = policy.new_zeros(())
        if isinstance(config, PPOConfig):
            if batch.returns is None:
                raise ValueError("PPO requires behavior values and critic targets")
            error = (values - batch.returns).square()
            if config.value_clip is not None:
                bound = config.value_clip
                adjusted = batch.old_values + (values - batch.old_values).clamp(-bound, bound)
                error = torch.maximum(error, (adjusted - batch.returns).square())
            value_loss = 0.5 * reduce(error)
        entropy = reduce(entropy)
        divergence = policy.new_zeros(())
        if batch.reference is not None:
            gap = (batch.reference - current).masked_fill(~batch.mask, 0)
            divergence = reduce(gap.expm1() - gap)
        elif config.kl_coef:
            raise ValueError("Missing rollout reference log probabilities")
        loss = policy - config.entropy_coef * entropy + config.kl_coef * divergence
        if isinstance(config, PPOConfig):
            loss = loss + config.value_coef * value_loss
        metrics = {
            "policy_loss": policy.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "reference_kl": divergence.detach(),
            "approx_kl": reduce(ratio - 1 - log_ratio).detach(),
            "clip_fraction": clip_fraction,
        }
        return loss, metrics

    def update(
        self, rollout: Rollout, *, generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Optimize multiple shuffled epochs and return per-update mean metrics."""
        totals: dict[str, float] = {}
        steps = 0
        stopped = False
        for _ in range(self.config.epochs):
            for batch in rollout.batches(self.config.batch_size, generator):
                self.optimizer.zero_grad(set_to_none=True)
                loss, stats = self.objective(batch)
                if not loss.isfinite():
                    raise FloatingPointError("Non-finite policy objective")
                threshold = self.config.target_kl
                if threshold is not None and stats["approx_kl"].item() > threshold:
                    stopped = True
                    break
                loss.backward()
                norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                stats["gradient_norm"] = norm.detach()
                stats["loss"] = loss.detach()
                steps += 1
                for name, value in stats.items():
                    totals[name] = totals.get(name, 0.0) + value.item()
            if stopped:
                break
        means = {name: value / steps for name, value in totals.items()}
        means.update(reward=rollout.rewards.mean().item(), updates=float(steps), stopped=float(stopped))
        return means

    def step(self, prompts: Tensor, reward: Reward, *, generator=None) -> dict[str, float]:
        """Collect a fresh on-policy batch and consume it exactly once."""
        return self.update(self.collect(prompts, reward, generator=generator), generator=generator)


class PPOTrainer(_PolicyTrainer):
    """Token-level PPO with a shared critic and terminal sequence rewards."""

    def __init__(
        self, actor: ActorCritic, optimizer: Optimizer, config: PPOConfig = PPOConfig(),
        *, reference: CausalLM | None = None,
    ):
        if not isinstance(actor, ActorCritic) or not isinstance(config, PPOConfig):
            raise TypeError("PPO needs an ActorCritic and PPOConfig")
        super().__init__(actor, optimizer, config, reference)


class GRPOTrainer(_PolicyTrainer):
    """Critic-free grouped policy optimization on sampled completions."""

    def __init__(
        self, policy: CausalLM, optimizer: Optimizer, config: GRPOConfig = GRPOConfig(),
        *, reference: CausalLM | None = None,
    ):
        if not isinstance(policy, CausalLM) or not isinstance(config, GRPOConfig):
            raise TypeError("GRPO needs a CausalLM and GRPOConfig")
        super().__init__(policy, optimizer, config, reference)
