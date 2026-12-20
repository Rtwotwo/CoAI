"""DreamerV3-style latent dynamics, world learning and imagined discrete control.

Observations x[0:T+1] delimit T transitions. Action a[t] advances the
posterior state at x[t] to a prior for x[t+1]. Only the observation model
may incorporate the new evidence. Rewards and continuation labels belong to
the resulting state. Episode boundaries are explicit and right padding is
ignored by all training objectives.

This compact implementation uses a GRU and categorical straight-through
samples. See https://arxiv.org/abs/2301.04104 for the underlying approach.
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__.startswith("coai.models."):
    from ....native_modeling import NativeModel as PreTrainedModel
else:
    from ._standalone import (
        NativeModel as PreTrainedModel,
    )
from .configuration_dreamer import DreamerConfig


def symlog(x: Tensor) -> Tensor:
    """Compress large-magnitude signed scalar observations and targets."""
    return x.sign() * x.abs().log1p()


def symexp(x: Tensor) -> Tensor:
    """Invert the signed logarithm after taking expectations in transformed space."""
    return x.sign() * x.abs().expm1()


def two_hot(target: Tensor, bins: int, support: float) -> Tensor:
    """Project signed targets onto adjacent atoms of an equally spaced symlog grid.

    Endpoints saturate to unit mass. scatter_add handles the case where the
    upper and lower bin coincide without losing the final bin's weight.
    """
    if bins < 2 or not 0 < support < float("inf") or not target.isfinite().all():
        raise ValueError("Expected finite targets and a positive grid radius")
    values = symlog(target.float()).clamp(-support, support)
    position = ((values / support + 1) * (0.5 * (bins - 1))).clamp(0, bins - 1)
    left = position.floor().long()
    right = (left + 1).clamp_max(bins - 1)
    fraction = position - left
    labels = position.new_zeros(*position.shape, bins)
    return labels.scatter_add(
        -1, torch.stack((left, right), -1), torch.stack((1 - fraction, fraction), -1),
    )


def decode_two_hot(logits: Tensor, support: float) -> Tensor:
    """Compute the expected signed log value and map back to physical units."""
    if logits.ndim < 1 or logits.size(-1) < 2 or not 0 < support <= 40:
        raise ValueError("Invalid categorical support")
    atoms = torch.linspace(-support, support, logits.size(-1), device=logits.device, dtype=torch.float32)
    return symexp((logits.float().softmax(-1) * atoms).sum(-1))


def _cross_entropy(logits: Tensor, target: Tensor, support: float) -> Tensor:
    weights = two_hot(target.detach(), logits.size(-1), support)
    return -(weights * logits.float().log_softmax(-1)).sum(-1)


def _head(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, outputs),
    )


class RSSMState(NamedTuple):
    """Deterministic memory and a set of sampled categorical variables."""

    deterministic: Tensor
    stochastic: Tensor

    @property
    def features(self) -> Tensor:
        return torch.cat((self.deterministic, self.stochastic.flatten(-2)), dim=-1)

    def detach(self) -> "RSSMState":
        return RSSMState(self.deterministic.detach(), self.stochastic.detach())

    def select(self, index: Tensor) -> "RSSMState":
        """Select a batch of states, including arbitrary [batch,time] mask indexing."""
        return RSSMState(self.deterministic[index], self.stochastic[index])

    def replace(self, proposal: "RSSMState", active: Tensor) -> "RSSMState":
        """Preserve prior states for inactive members of a padded batch."""
        return RSSMState(
            torch.where(active[:, None], proposal.deterministic, self.deterministic),
            torch.where(active[:, None, None], proposal.stochastic, self.stochastic),
        )


class PosteriorSequence(NamedTuple):
    states: RSSMState
    prior: Tensor
    posterior: Tensor


class DreamerWorldLoss(NamedTuple):
    loss: Tensor
    reconstruction: Tensor
    reward: Tensor
    continuation: Tensor
    dynamics: Tensor
    representation: Tensor
    starts: RSSMState


class LatentRollout(NamedTuple):
    features: Tensor
    actions: Tensor
    rewards: Tensor
    continuation: Tensor
    weights: Tensor


class DreamerBehaviorLoss(NamedTuple):
    actor: Tensor
    critic: Tensor
    entropy: Tensor
    returns: Tensor
    weights: Tensor


class ObservationCodec(nn.Module):
    """Learn a vector or convolutional observation representation.

    Vector observations use a symlog reconstruction target. Image inputs are
    uint8 or normalized floating pixels in [0,1]. The image decoder upsamples
    a learned spatial grid to the exact sensor resolution.
    """

    def __init__(self, config: DreamerConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        if config.is_image:
            channels, height, width = config.observation_shape
            base = config.image_width
            self.encoder = nn.Sequential(
                nn.Conv2d(channels, base, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(base, 2 * base, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(4),
                nn.Flatten(),
                nn.Linear(32 * base, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(config.feature_dim, 32 * base),
                nn.Unflatten(1, (2 * base, 4, 4)),
                nn.SiLU(),
                nn.ConvTranspose2d(2 * base, base, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.Upsample(size=(height, width), mode="bilinear", align_corners=False),
                nn.Conv2d(base, channels, 3, padding=1),
                nn.Sigmoid(),
            )
        else:
            self.encoder = _head(config.observation_shape[0], hidden, hidden)
            self.decoder = _head(config.feature_dim, hidden, config.observation_shape[0])

    def preprocess(self, observations: Tensor) -> Tensor:
        if not observations.isfinite().all():
            raise ValueError("Non-finite observations")
        if not self.config.is_image:
            return symlog(observations.float())
        if observations.dtype == torch.uint8:
            return observations.float() / 255
        if not observations.is_floating_point() or ((observations < 0) | (observations > 1)).any():
            raise ValueError("Use uint8 images or floating pixels in [0,1]")
        return observations.float()

    def encode(self, target: Tensor) -> Tensor:
        """Collapse batch and time before applying the sensor-specific encoder."""
        dtype = next(self.encoder.parameters()).dtype
        return self.encoder(target.flatten(0, 1).to(dtype)).unflatten(0, target.shape[:2])

    def decode(self, features: Tensor) -> Tensor:
        return self.decoder(features.flatten(0, 1)).unflatten(0, features.shape[:2])


def balanced_kl(prior: Tensor, posterior: Tensor, free_nats: float) -> tuple[Tensor, Tensor]:
    """Split KL(q || p) into dynamics and representation gradient paths.

    Both inputs are normalized log probabilities. Sum the KL over all
    categorical variables before applying the free-nat threshold.
    """
    if prior.shape != posterior.shape or prior.ndim < 3 or free_nats < 0:
        raise ValueError("Expected matching log probabilities ending in [variables,classes]")
    q = posterior.exp()
    dynamics = (q.detach() * (posterior.detach() - prior)).sum((-1, -2))
    representation = (q * (posterior - prior.detach())).sum((-1, -2))
    return dynamics.clamp_min(free_nats), representation.clamp_min(free_nats)


class CategoricalRSSM(nn.Module):
    """Causal recurrent state space model with separate prior and posterior heads."""

    def __init__(self, config: DreamerConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        deterministic = config.deterministic_dim
        logits = config.categories * config.classes
        self.action = nn.Embedding(config.num_actions, hidden)
        self.input = nn.Sequential(nn.Linear(logits + hidden, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRUCell(hidden, deterministic)
        self.prior_head = _head(deterministic, hidden, logits)
        self.posterior_head = _head(deterministic + hidden, hidden, logits)
        self.initial_memory = nn.Parameter(torch.zeros(deterministic))

    def initial(self, batch: int) -> RSSMState:
        """Obtain a fresh state before the first observation and action."""
        cfg = self.config
        memory = self.initial_memory.tanh().expand(batch, -1)
        return RSSMState(memory, memory.new_zeros(batch, cfg.categories, cfg.classes))

    def distribution(self, logits: Tensor) -> Tensor:
        """Mix categorical probabilities with a small uniform component."""
        cfg = self.config
        logits = logits.float().unflatten(-1, (cfg.categories, cfg.classes))
        if not cfg.unimix:
            return logits.log_softmax(-1)
        probs = logits.softmax(-1) * (1 - cfg.unimix) + cfg.unimix / cfg.classes
        return probs.log()

    def draw(self, log_probs: Tensor, sample: bool, generator: torch.Generator | None) -> Tensor:
        """Use hard one-hot samples on the forward pass and soft gradients backward."""
        probs = log_probs.exp()
        if sample:
            indices = torch.multinomial(probs.flatten(0, -2), 1, generator=generator)
            indices = indices.view(probs.shape[:-1])
        else:
            indices = probs.argmax(-1)
        hard = F.one_hot(indices, self.config.classes).to(probs.dtype)
        return (hard + (probs - probs.detach())).to(self.initial_memory.dtype)

    def transition(self, state: RSSMState, action: Tensor) -> Tensor:
        """Compute the deterministic state before reading any new observation."""
        features = torch.cat((state.stochastic.flatten(-2), self.action(action)), dim=-1)
        return self.gru(self.input(features), state.deterministic)

    def predict(
        self, state: RSSMState, action: Tensor, *,
        sample: bool = True, generator: torch.Generator | None = None,
    ) -> RSSMState:
        """Advance the prior in imagination without seeing an observation."""
        memory = self.transition(state, action)
        prior = self.distribution(self.prior_head(memory))
        return RSSMState(memory, self.draw(prior, sample, generator))

    def correct(
        self, memory: Tensor, embedding: Tensor, *,
        sample: bool = True, generator: torch.Generator | None = None,
    ) -> tuple[RSSMState, Tensor]:
        """Condition a predicted memory on the newly observed evidence."""
        posterior = self.distribution(self.posterior_head(torch.cat((memory, embedding), dim=-1)))
        return RSSMState(memory, self.draw(posterior, sample, generator)), posterior

    def observe(
        self, embeddings: Tensor, actions: Tensor, valid: Tensor, *,
        sample: bool, generator: torch.Generator | None,
    ) -> PosteriorSequence:
        """Filter a replay prefix. The initial posterior consumes no dummy action."""
        batch = embeddings.size(0)
        state = self.initial(batch)
        deterministic, stochastic, priors, posteriors = [], [], [], []
        for t in range(embeddings.size(1)):
            memory = state.deterministic if t == 0 else self.transition(state, actions[:, t - 1])
            priors.append(self.distribution(self.prior_head(memory)))
            proposal, posterior = self.correct(memory, embeddings[:, t], sample=sample, generator=generator)
            state = proposal if t == 0 else state.replace(proposal, valid[:, t - 1])
            posteriors.append(posterior)
            deterministic.append(state.deterministic)
            stochastic.append(state.stochastic)
        sequence = RSSMState(torch.stack(deterministic, 1), torch.stack(stochastic, 1))
        return PosteriorSequence(sequence, torch.stack(priors, 1), torch.stack(posteriors, 1))


@torch.no_grad()
def imagined_returns(
    rewards: Tensor,
    continuation: Tensor,
    bootstrap: Tensor,
    discount: float,
    trace_decay: float,
) -> Tensor:
    """Compute soft-continuation lambda returns with a successor-aligned critic."""
    if rewards.shape != continuation.shape or rewards.shape != bootstrap.shape or rewards.ndim != 2:
        raise ValueError("Expected aligned [batch,horizon] predictions")
    if not rewards.numel() or not 0 <= discount <= 1 or not 0 <= trace_decay <= 1:
        raise ValueError("Invalid prediction horizon or return coefficients")
    if not ((continuation >= 0) & (continuation <= 1)).all():
        raise ValueError("Continuation must be a probability")
    result = torch.empty_like(bootstrap)
    value = bootstrap[:, -1]
    for t in reversed(range(rewards.size(1))):
        mix = torch.lerp(bootstrap[:, t], value, trace_decay)
        value = rewards[:, t] + discount * continuation[:, t] * mix
        result[:, t] = value
    return result


class DreamerModel(PreTrainedModel):
    """Train world and behavior objectives with separate gradient ownership.

    The recurrent state stores latent categories instead of reconstructed
    frames. The slow value network provides a stable bootstrap. Call
    update_targets only after a completed policy and value optimizer step.
    """

    config_class = DreamerConfig

    def __init__(self, config: DreamerConfig):
        super().__init__(config)
        self.codec = ObservationCodec(config)
        self.rssm = CategoricalRSSM(config)
        shape = config.feature_dim, config.hidden_dim
        self.reward = _head(*shape, config.bins)
        self.continue_head = _head(*shape, 1)
        self.actor = _head(*shape, config.num_actions)
        self.critic = _head(*shape, config.bins)
        self.slow_critic = deepcopy(self.critic).requires_grad_(False)
        self.register_buffer("percentiles", torch.zeros(2))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def world_parameters(self):
        """Yield the sensor, transition, reward and continuation parameters."""
        for component in (self.codec, self.rssm, self.reward, self.continue_head):
            yield from component.parameters()

    def behavior_parameters(self):
        """Exclude the slow target network from optimization."""
        yield from self.actor.parameters()
        yield from self.critic.parameters()

    def _prepare(self, observations: Tensor, actions: Tensor, valid: Tensor | None):
        cfg = self.config
        if actions.ndim != 2 or actions.dtype != torch.long or not actions.size(0):
            raise ValueError("Use int64 actions [batch,time]")
        batch, length = actions.shape
        if observations.shape != (batch, length + 1, *cfg.observation_shape):
            raise ValueError("Expected one more observation than actions")
        if valid is None:
            valid = torch.ones_like(actions, dtype=torch.bool)
        if valid.shape != actions.shape or valid.dtype != torch.bool or (~valid[:, :-1] & valid[:, 1:]).any():
            raise ValueError("Valid transitions must form a boolean prefix")
        safe = actions.masked_fill(~valid, 0)
        if ((safe < 0) | (safe >= cfg.num_actions)).any():
            raise ValueError("Invalid action ID")
        visible = F.pad(valid, (1, 0), value=True)
        mask = visible.view(batch, length + 1, *([1] * len(cfg.observation_shape)))
        targets = self.codec.preprocess(observations.masked_fill(~mask, 0))
        return targets, safe, valid, visible

    def forward(
        self, observations: Tensor, actions: Tensor, valid: Tensor | None = None, *,
        sample: bool = False, generator: torch.Generator | None = None,
    ) -> PosteriorSequence:
        """Return deterministic mode features by default for comparable checkpoints."""
        targets, actions, valid, _ = self._prepare(observations, actions, valid)
        return self.rssm.observe(
            self.codec.encode(targets), actions, valid, sample=sample, generator=generator,
        )

    @torch.no_grad()
    def observe_step(
        self, observation: Tensor, state: RSSMState | None = None, action: Tensor | None = None,
        *, reset: Tensor | None = None, sample: bool = False, generator: torch.Generator | None = None,
    ) -> RSSMState:
        """Filter a single real observation with optional asynchronous resets."""
        if observation.shape[1:] != self.config.observation_shape:
            raise ValueError("Unexpected observation shape")
        batch = observation.size(0)
        initial = self.rssm.initial(batch)
        if (state is None) != (action is None):
            raise ValueError("Supply both previous state and action, or neither")
        if state is None:
            memory = initial.deterministic
        else:
            if action.shape != (batch,) or action.dtype != torch.long:
                raise ValueError("Use one action ID per observation")
            if reset is not None:
                if reset.shape != (batch,) or reset.dtype != torch.bool:
                    raise ValueError("Use a boolean reset flag per row")
                action = action.masked_fill(reset, 0)
            memory = self.rssm.transition(state, action)
            if reset is not None:
                memory = torch.where(reset[:, None], initial.deterministic, memory)
        target = self.codec.preprocess(observation)
        embedding = self.codec.encode(target[:, None])[:, 0]
        return self.rssm.correct(memory, embedding, sample=sample, generator=generator)[0]

    @torch.no_grad()
    def reconstruct(self, states: RSSMState) -> Tensor:
        """Decode a posterior sequence into normalized images or original vector units."""
        features = states.features
        if features.ndim != 3:
            raise ValueError("Use a sequence of states [batch,time,features]")
        prediction = self.codec.decode(features).float()
        return prediction if self.config.is_image else symexp(prediction)

    def world_loss(
        self, observations: Tensor, actions: Tensor, rewards: Tensor, terminated: Tensor,
        *, valid: Tensor | None = None, truncated: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> DreamerWorldLoss:
        """Fit a single uninterrupted episode segment per row.

        Time limits restrict the replay segment but retain continuation.
        The last valid predecessor can start an imagined trajectory even
        when its real successor was terminal.
        """
        cfg = self.config
        targets, actions, valid, visible = self._prepare(observations, actions, valid)
        if not valid.any(1).all() or rewards.shape != actions.shape or not rewards[valid].isfinite().all():
            raise ValueError("Expected at least one valid transition per row and finite rewards")
        if truncated is None:
            truncated = torch.zeros_like(valid)
        if any(t.dtype != torch.bool or t.shape != valid.shape for t in (terminated, truncated)):
            raise ValueError("Expected aligned boolean episode boundaries")
        if ((terminated | truncated)[:, :-1] & valid[:, 1:]).any():
            raise ValueError("Replay segments cannot cross an episode boundary")
        sequence = self.rssm.observe(
            self.codec.encode(targets), actions, valid, sample=True, generator=generator,
        )
        states = sequence.states
        features = states.features
        predictions = self.codec.decode(features)
        reconstruction = (predictions[visible].float() - targets[visible]).square().mean()
        next_features = features[:, 1:][valid]
        reward = _cross_entropy(self.reward(next_features), rewards[valid], cfg.support).mean()
        continuation = F.binary_cross_entropy_with_logits(
            self.continue_head(next_features).squeeze(-1).float(), (~terminated[valid]).float(),
        )
        dynamics, representation = balanced_kl(
            sequence.prior[visible], sequence.posterior[visible], cfg.free_nats,
        )
        total = reconstruction + reward + continuation
        total = total + cfg.dynamics_weight * dynamics.mean() + cfg.representation_weight * representation.mean()
        starts = RSSMState(states.deterministic[:, :-1], states.stochastic[:, :-1]).select(valid).detach()
        return DreamerWorldLoss(
            total, reconstruction, reward, continuation, dynamics.mean(), representation.mean(), starts,
        )

    @torch.no_grad()
    def imagine(
        self, starts: RSSMState, horizon: int, *, generator: torch.Generator | None = None,
        actions: Tensor | None = None, sample: bool = True,
    ) -> LatentRollout:
        """Advance only the prior. The initial state has weight one.

        A predicted termination reduces the weight of subsequent actions.
        The reward for the transition causing termination is always retained.
        """
        if type(horizon) is not int or horizon <= 0 or starts.deterministic.ndim != 2:
            raise ValueError("Expected a batch of states and positive horizon")
        batch = starts.deterministic.size(0)
        if not batch:
            raise ValueError("At least one starting state is required")
        if actions is not None and (
            actions.shape != (batch, horizon) or actions.dtype != torch.long
            or ((actions < 0) | (actions >= self.config.num_actions)).any()
        ):
            raise ValueError("Invalid action tape")
        state = starts
        trajectory = [state.features]
        chosen = []
        for t in range(horizon):
            if actions is not None:
                action = actions[:, t]
            else:
                logits = self.actor(trajectory[-1]).float()
                if sample:
                    action = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(1)
                else:
                    action = logits.argmax(-1)
            chosen.append(action)
            state = self.rssm.predict(state, action, sample=sample, generator=generator)
            trajectory.append(state.features)
        features = torch.stack(trajectory, dim=1)
        rewards = decode_two_hot(self.reward(features[:, 1:]), self.config.support)
        continuation = self.continue_head(features[:, 1:]).squeeze(-1).float().sigmoid()
        discounts = self.config.discount * continuation[:, :-1]
        weights = F.pad(discounts, (1, 0), value=1).cumprod(1)
        return LatentRollout(features, torch.stack(chosen, 1), rewards, continuation, weights)

    def behavior_loss(
        self, starts: RSSMState, horizon: int, *, generator: torch.Generator | None = None,
    ) -> DreamerBehaviorLoss:
        """Use a discrete score-function actor and a distributional value network."""
        cfg = self.config
        rollout = self.imagine(starts, horizon, generator=generator)
        current = rollout.features[:, :-1]
        with torch.no_grad():
            slow = decode_two_hot(self.slow_critic(rollout.features), cfg.support)
            returns = imagined_returns(
                rollout.rewards, rollout.continuation, slow[:, 1:], cfg.discount, cfg.trace_decay,
            )
            scale = (self.percentiles[1] - self.percentiles[0]).clamp_min(1)
            advantage = (returns - slow[:, :-1]) / scale
        log_probs = self.actor(current).float().log_softmax(-1)
        selected = log_probs.gather(-1, rollout.actions[..., None]).squeeze(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        weights = rollout.weights / rollout.weights.sum()
        actor = -(weights * (selected * advantage + cfg.entropy_weight * entropy)).sum()
        critic = (weights * _cross_entropy(self.critic(current), returns, cfg.support)).sum()
        return DreamerBehaviorLoss(actor, critic, (weights * entropy).sum().detach(), returns, rollout.weights)

    @torch.no_grad()
    def update_targets(self, returns: Tensor) -> None:
        """Update the slow critic and moving 5th/95th percentiles after optimization."""
        if not returns.numel() or not returns.isfinite().all():
            raise ValueError("Expected finite nonempty targets")
        quantiles = torch.quantile(returns.float(), returns.new_tensor([0.05, 0.95], dtype=torch.float32))
        rate = 1 - self.config.percentile_decay if self.updates.item() else 1.
        self.percentiles.lerp_(quantiles.to(self.percentiles), rate)
        for slow, live in zip(self.slow_critic.parameters(), self.critic.parameters(), strict=True):
            slow.lerp_(live, 1 - self.config.slow_decay)
        self.updates.add_(1)
