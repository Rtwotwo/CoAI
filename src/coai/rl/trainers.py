"""On-policy language model trainers with explicit sampling and update boundaries.

PPO: https://arxiv.org/abs/1707.06347. GRPO: https://arxiv.org/abs/2402.03300.
See grouped/credit.py for GFPO filtering, GDPO and token-level credit sources.
"""
# InstructGPT PPO stage reference: https://arxiv.org/abs/2203.02155
# DAPO reference: https://arxiv.org/abs/2503.14476

from collections.abc import Callable, Iterable
from contextlib import ExitStack
from functools import wraps
import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from ..models import AutoModelForCausalLM
from ..generation import GenerationMixin
from .grouped import (
    POLICY_LOSSES, Baseline, PolicyLoss, grouped_policy_loss, overlength_penalty, relative_advantages,
)
from .grouped.objectives import reduce_policy
from .grouped.credit import _guidance_weights, distribution_guidance, gdpo_advantages, gfpo_indices, stapo_mask
from .distillation import response_logits
from .grouped.sampling import DynamicBatch, select_dynamic_groups
from .grouped.vespo import VESPOConfig
from .objectives import gae
from .projection import _check_tiled_model, _TiledSampler
from .scoring import _linear_hellinger, _validate_chunks
from .rollout import ActorCritic, Rollout, evaluate_actions, masked_mean, response_mask, whiten

Reward = Callable[[Tensor, Tensor, Tensor], Tensor]


def _policy_scoring(method):
    """Disable dropout during both sampling and rescoring without disabling autograd.

    The same behavior probability must be recovered before the first
    optimizer step. Preserve mixed submodule modes even when rewards fail.
    """
    @wraps(method)
    def run(self, *args, **kwargs):
        models = (self.actor,) if self.reference is None else (self.actor, self.reference)
        flags = {part: part.training for model in models for part in model.modules()}
        try:
            for model in models:
                model.eval()
            # A decoder may have additional randomness that eval() preserves.
            # Apply its replay policy to both the behavior and reference models.
            with ExitStack() as stack:
                for model in models:
                    policy = model.policy if isinstance(model, ActorCritic) else model
                    scope = getattr(policy, "policy_replay", None)
                    if scope is not None:
                        stack.enter_context(scope())
                return method(self, *args, **kwargs)
        finally:
            for module, training in flags.items():
                module.training = training

    return run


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
    # Keyword-only options leave positional PPO and GRPO constructors intact.
    # Set a vocabulary tile to opt into the projected full-support scorer.
    token_chunk_size: int = field(default=128, kw_only=True)
    vocab_chunk_size: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.max_new_tokens) < 1:
            raise ValueError("Batch size, epochs and horizon must be positive")
        columns = 1 if self.vocab_chunk_size is None else self.vocab_chunk_size
        _validate_chunks(self.token_chunk_size, columns, self.temperature)
        if not self.max_grad_norm > 0:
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
    dual_clip: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.gamma <= 1 or not 0 <= self.lam <= 1:
            raise ValueError("Discount and trace factors must lie in [0, 1]")
        if self.value_coef < 0 or (self.value_clip is not None and self.value_clip < 0):
            raise ValueError("Value clipping and weighting must be nonnegative")
        if self.dual_clip is not None and not 1 < self.dual_clip < float("inf"):
            raise ValueError("Dual clipping requires a finite coefficient above one")


@dataclass(frozen=True)
class GRPOConfig(PolicyConfig):
    """Number of responses per prompt and aggregation rule for relative policy updates."""

    group_size: int = 4
    per_sequence: bool = True
    importance: Literal["token", "sequence"] = "token"
    baseline: Baseline = "standardize"
    loss_type: PolicyLoss = "grpo"
    tau_positive: float = 1.0
    tau_negative: float = 1.05
    importance_cap: float = 2.0
    length_buffer: int = 0
    vespo: VESPOConfig = VESPOConfig()
    # Sample more than group_size to retain the shortest GFPO responses.
    sample_size: int | None = None
    reward_weights: tuple[float, ...] | None = None
    stapo_probability: float | None = None
    stapo_quantile: float = 0.2
    dgpo_temperature: float | None = None

    @property
    def objective_name(self) -> PolicyLoss:
        """Preserve the original sequence-importance option as a GSPO alias."""
        if self.importance == "sequence" and self.loss_type == "grpo":
            return "gspo"
        return self.loss_type

    def __post_init__(self):
        super().__post_init__()
        if self.loss_type not in POLICY_LOSSES or not 0 <= self.length_buffer <= self.max_new_tokens:
            raise ValueError("Invalid policy method or length penalty buffer")
        if self.importance == "sequence" and self.loss_type not in ("grpo", "gspo", "luspo"):
            raise ValueError("Sequence clipping is reserved for GSPO and LUSPO")
        if self.objective_name in ("gspo", "luspo") and not self.per_sequence:
            raise ValueError("Sequence clipping requires response-level reduction")
        if not isinstance(self.vespo, VESPOConfig):
            raise TypeError("Expected VESPOConfig for the sequence weight parameters")
        if not all(0 < x < float("inf") for x in (self.tau_positive, self.tau_negative, self.importance_cap)):
            raise ValueError("Invalid soft temperatures or importance cap")
        if self.sample_size is not None and (type(self.sample_size) is not int or self.sample_size < self.group_size):
            raise ValueError("GFPO sample size must cover the retained group")
        if self.reward_weights is not None:
            if not self.reward_weights or not all(math.isfinite(w) for w in self.reward_weights):
                raise ValueError("Provide a finite GDPO weight for each reward")
            if self.length_buffer or self.loss_type in ("rloo", "dr_grpo") or self.baseline != "standardize":
                raise ValueError("GDPO computes its own baseline. Supply length as a reward channel")
        if self.stapo_probability is not None:
            if not 0 < self.stapo_probability <= 1 or not 0 <= self.stapo_quantile <= 1:
                raise ValueError("Invalid STAPO thresholds")
            if self.objective_name not in ("grpo", "dapo"):
                raise ValueError("Use STAPO with a token-clipped objective")
        if self.dgpo_temperature is not None:
            if not 0 < self.dgpo_temperature < math.inf or self.objective_name not in ("grpo", "dapo"):
                raise ValueError("DGPO needs positive temperature and a token-clipped objective")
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
        self, actor: GenerationMixin | ActorCritic, optimizer: Optimizer, config: PolicyConfig,
        reference: GenerationMixin | None,
    ):
        self.actor, self.optimizer, self.config = actor, optimizer, config
        self.policy = actor.policy if isinstance(actor, ActorCritic) else actor
        supported = tuple(AutoModelForCausalLM._registry.values())
        if not isinstance(self.policy, supported):
            raise TypeError("Policy updates require a registered autoregressive language model")
        if getattr(self.policy.config, "attention_backend", None) == "cuda":
            raise ValueError("Use eager or sdpa attention for policy gradients")
        if reference is not None and (not isinstance(reference, supported)
                                      or reference.config.vocab_size != self.policy.config.vocab_size):
            raise ValueError("The reference must be a registered decoder with the same vocabulary size")
        if isinstance(config, GRPOConfig) and config.dgpo_temperature is not None and reference is None:
            raise ValueError("DGPO needs an independent reference distribution")
        if config.vocab_chunk_size is not None:
            _check_tiled_model(self.policy)
            if reference is not None:
                _check_tiled_model(reference)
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

    def _score_actions(self, actor, tokens, length, mask):
        """Apply the same projection policy to behavior, reference and update passes."""
        return evaluate_actions(
            actor, tokens, length, self.config.temperature, mask=mask,
            token_chunk_size=self.config.token_chunk_size, vocab_chunk_size=self.config.vocab_chunk_size,
        )

    @torch.no_grad()
    @_policy_scoring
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
            prompts = prompts.repeat_interleave(config.sample_size or config.group_size, dim=0)
        length = prompts.size(1)
        sampler = self.policy
        if config.vocab_chunk_size is not None:
            sampler = _TiledSampler(self.policy, config.vocab_chunk_size)
        tokens = sampler.generate(
            prompts, config.max_new_tokens, temperature=config.temperature,
            eos_token_id=config.eos_token_id, generator=generator,
        )
        responses = tokens[:, length:]
        mask = response_mask(responses, config.eos_token_id)
        if isinstance(config, GRPOConfig) and config.sample_size is not None:
            rows = gfpo_indices(mask, config.sample_size, config.group_size)
            prompts, responses, mask, tokens = (item[rows] for item in (prompts, responses, mask, tokens))
        return self._finish_rollout(tokens, length, mask, reward(prompts, responses, mask))

    def _finish_rollout(self, tokens: Tensor, length: int, mask: Tensor, rewards: Tensor) -> Rollout:
        """Share behavior scoring, reference scores and reward transforms.

        Agentic GRPO may have multiple disjoint action spans. PPO still
        consumes contiguous trajectories with a single terminal reward.
        Both callers collect under no_grad with dropout disabled.
        """
        config = self.config
        rewards = rewards.to(device=tokens.device, dtype=torch.float32)
        grouped = None
        if isinstance(config, GRPOConfig) and config.reward_weights is not None:
            if rewards.shape != (len(tokens), len(config.reward_weights)):
                raise ValueError("GDPO reward callbacks must return [responses, channels]")
            weights = rewards.new_tensor(config.reward_weights)
            grouped = gdpo_advantages(rewards.reshape(-1, config.group_size, len(weights)), weights)
            rewards = rewards @ weights
        if rewards.shape != (tokens.size(0),) or not rewards.isfinite().all():
            raise ValueError("Reward must be a finite vector with one score per sequence")
        previous, _, values = self._score_actions(self.actor, tokens, length, mask)
        baseline = None
        if self.reference is not None:
            baseline = self._score_actions(self.reference, tokens, length, mask)[0]
        if isinstance(config, GRPOConfig):
            if config.length_buffer:
                rewards = rewards + overlength_penalty(mask.sum(1), config.max_new_tokens, config.length_buffer)
            reward_baseline = config.baseline
            if config.loss_type == "rloo":
                reward_baseline = "leave_one_out"
            elif config.loss_type == "dr_grpo":
                reward_baseline = "center"
            if grouped is None:
                grouped = relative_advantages(rewards.reshape(-1, config.group_size), reward_baseline)
            advantages = grouped.flatten()[:, None].expand_as(previous).masked_fill(~mask, 0)
            previous = previous.masked_fill(~mask, 0)
            if baseline is not None:
                baseline = baseline.masked_fill(~mask, 0)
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

    @_policy_scoring
    def objective(self, batch: Rollout) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute clipped policy, optional clipped value, entropy and reference KL terms."""
        config = self.config
        current, entropy, values = self._score_actions(self.actor, batch.tokens, batch.prompt_length, batch.mask)
        per_sequence = isinstance(config, GRPOConfig) and config.per_sequence

        def reduce(items: Tensor) -> Tensor:
            if isinstance(config, GRPOConfig):
                return reduce_policy(items, batch.mask, config.objective_name,
                                     config.max_new_tokens, per_sequence=per_sequence)
            return masked_mean(items, batch.mask, per_sequence=per_sequence)

        log_ratio = (current - batch.old_log_probs).masked_fill(~batch.mask, 0)
        # The diagnostic ratio is detached. Avoid overflow on extreme
        # off-policy batches, including when the clipped loss is finite.
        ratio = log_ratio.detach().clamp_max(60).exp()
        clipped = ratio.clamp(1 - config.clip_low, 1 + config.clip_high)
        if isinstance(config, GRPOConfig):
            advantages = batch.advantages
            if config.dgpo_temperature is not None:
                with torch.no_grad():
                    prompts = batch.tokens[:, :batch.prompt_length]
                    responses = batch.tokens[:, batch.prompt_length:]
                    if config.vocab_chunk_size is None:
                        policy = response_logits(self.actor, prompts, responses) / config.temperature
                        reference = response_logits(self.reference, prompts, responses) / config.temperature
                        weights = distribution_guidance(
                            policy, reference, batch.mask, temperature=config.dgpo_temperature,
                        )
                    else:
                        _check_tiled_model(self.reference)
                        sequence = batch.tokens[:, :-1]
                        suffix = slice(batch.prompt_length - 1, None)
                        distance = _linear_hellinger(
                            self.policy.encode(sequence)[:, suffix], self.policy.output,
                            self.reference.encode(sequence)[:, suffix], self.reference.output, batch.mask,
                            temperature=config.temperature, rows=config.token_chunk_size,
                            columns=config.vocab_chunk_size,
                        )
                        weights = _guidance_weights(
                            distance, entropy[batch.mask], batch.mask, config.dgpo_temperature,
                        )
                    advantages = advantages * weights
            keep = batch.mask
            if config.stapo_probability is not None:
                keep = stapo_mask(current, entropy, advantages, batch.mask,
                                  probability=config.stapo_probability, quantile=config.stapo_quantile)
            # Drop empty rows before computing the token-normalized objective.
            # Keep regularizers on the original population.
            active = keep.any(1)
            if not active.any():
                raise ValueError("No policy tokens left after filtering")
            objective = grouped_policy_loss(
                current[active], batch.old_log_probs[active], advantages[active], keep[active],
                method="dapo" if config.stapo_probability is not None else config.objective_name,
                clip_low=config.clip_low, clip_high=config.clip_high,
                horizon=config.max_new_tokens, per_sequence=config.per_sequence,
                tau_positive=config.tau_positive, tau_negative=config.tau_negative,
                importance_cap=config.importance_cap, vespo=config.vespo,
            )
            policy = objective.loss
            clip_fraction = objective.clip_fraction
        else:
            # Select the active PPO branch in log space before exponentiation.
            upper = math.log1p(config.clip_high)
            lower = math.log1p(-config.clip_low)
            negative = log_ratio.clamp_min(lower)
            if config.dual_clip is not None:
                negative = negative.clamp_max(math.log(config.dual_clip))
            effective = torch.where(batch.advantages >= 0, log_ratio.clamp_max(upper), negative)
            policy = -reduce(effective.exp() * batch.advantages)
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
        # The score-function estimator consumes one full, on-policy batch.
        rloo = isinstance(self.config, GRPOConfig) and self.config.loss_type == "rloo"
        batch_size = rollout.tokens.size(0) if rloo else self.config.batch_size
        for _ in range(1 if rloo else self.config.epochs):
            for batch in rollout.batches(batch_size, generator):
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
        *, reference: GenerationMixin | None = None,
    ):
        if not isinstance(actor, ActorCritic) or not isinstance(config, PPOConfig):
            raise TypeError("PPO needs an ActorCritic and PPOConfig")
        super().__init__(actor, optimizer, config, reference)


class GRPOTrainer(_PolicyTrainer):
    """Critic-free grouped policy optimization on sampled completions."""

    def __init__(
        self, policy: GenerationMixin, optimizer: Optimizer, config: GRPOConfig = GRPOConfig(),
        *, reference: GenerationMixin | None = None,
    ):
        if not isinstance(policy, GenerationMixin) or not isinstance(config, GRPOConfig):
            raise TypeError("GRPO needs a causal language model and GRPOConfig")
        super().__init__(policy, optimizer, config, reference)

    def collect_dynamic(
        self, prompt_batches: Iterable[Tensor], reward: Reward, *,
        target_groups: int, max_batches: int, generator: torch.Generator | None = None,
    ) -> DynamicBatch:
        """Gather complete informative prompt groups without updating the policy.

        Pass equally wide, unpadded batches of fresh prompts. Generation stops
        at the first batch satisfying the quota. Inspect the returned counts,
        then call update on the rollout before taking any further samples.
        """
        if self.config.objective_name != "dapo":
            raise ValueError("Dynamic collection requires loss_type='dapo'")
        stream = (self.collect(rows, reward, generator=generator) for rows in prompt_batches)
        return select_dynamic_groups(
            stream, group_size=self.config.group_size, target_groups=target_groups,
            max_batches=max_batches,
        )
