"""Continuous-control updates for DDPG, SAC, IQL, TD3 and TD3 with behavior cloning.

DDPG: https://arxiv.org/abs/1509.02971
TD3: https://arxiv.org/abs/1802.09477
SAC: https://arxiv.org/abs/1801.01290
IQL: https://arxiv.org/abs/2110.06169
TD3+BC: https://arxiv.org/abs/2106.06860

The trainer consumes normalized actions in [-1, 1]. It is independent of
environment APIs. Use pre-reset observations at time limits and an explicit
bootstrap discount. A user-supplied generator owns all algorithmic sampling.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .replay import PrioritizedReplay, TransitionBatch


@dataclass(frozen=True)
class ControlConfig:
    observation_dim: int
    action_dim: int
    algorithm: str = "sac"
    hidden_dim: int = 256
    lr: float = 3e-4
    target_rate: float = 0.005
    initial_temperature: float = 0.2
    target_entropy: float | None = None
    expectile: float = 0.7
    inverse_temperature: float = 3.
    weight_cap: float = 100.
    policy_delay: int = 2
    target_noise: float = 0.2
    noise_clip: float = 0.5
    bc_alpha: float = 2.5
    grad_clip: float | None = None

    def __post_init__(self):
        if self.algorithm not in ("ddpg", "sac", "iql", "td3", "td3_bc"):
            raise ValueError("Choose ddpg, sac, iql, td3 or td3_bc")
        if any(type(n) is not int or n < 1 for n in (
            self.observation_dim, self.action_dim, self.hidden_dim, self.policy_delay,
        )):
            raise ValueError("Invalid network dimensions or policy interval")
        if not 0 < self.target_rate <= 1 or not 0 < self.expectile < 1:
            raise ValueError("Invalid target rate or expectile")
        if not all(0 < v < math.inf for v in (
            self.lr, self.initial_temperature, self.inverse_temperature, self.weight_cap, self.bc_alpha,
        )):
            raise ValueError("Expected finite positive scales")
        if not all(0 <= v < math.inf for v in (self.target_noise, self.noise_clip)):
            raise ValueError("Invalid target policy noise")
        if self.grad_clip is not None and not 0 < self.grad_clip < math.inf:
            raise ValueError("Invalid gradient clipping norm")
        if self.target_entropy is not None and not math.isfinite(self.target_entropy):
            raise ValueError("Invalid entropy target")


def _network(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


def expectile_loss(residual: Tensor, expectile: float):
    """Weight positive residuals more heavily for upper expectile regression."""
    if not 0 < expectile < 1:
        raise ValueError("The expectile must be strictly between zero and one")
    weight = torch.where(residual >= 0, residual.new_tensor(expectile), residual.new_tensor(1 - expectile))
    return weight * residual.square()


def _normal(shape, like, generator):
    return torch.randn(shape, device=like.device, dtype=like.dtype, generator=generator)


class SquashedPolicy(nn.Module):
    """Diagonal Gaussian followed by tanh, with stable Jacobian correction."""

    def __init__(self, config: ControlConfig):
        super().__init__()
        self.net = _network(config.observation_dim, config.hidden_dim, 2 * config.action_dim)

    def distribution(self, state):
        mean, log_scale = self.net(state).chunk(2, -1)
        return mean, log_scale.clamp(-10, 2)

    @staticmethod
    def _log_density(action, mean, log_scale):
        noise = (action - mean) * torch.exp(-log_scale)
        normal = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_scale
        jacobian = 2 * (math.log(2) - action - F.softplus(-2 * action))
        return (normal - jacobian).sum(-1)

    def sample(self, state, generator=None):
        mean, log_scale = self.distribution(state)
        raw = mean + log_scale.exp() * _normal(mean.shape, mean, generator)
        return raw.tanh(), self._log_density(raw, mean, log_scale)

    def log_prob(self, state, action):
        mean, log_scale = self.distribution(state)
        guard = max(torch.finfo(action.dtype).eps, 1e-6)
        raw = torch.atanh(action.clamp(-1 + guard, 1 - guard))
        return self._log_density(raw, mean, log_scale)

    def forward(self, state):
        return self.distribution(state)[0].tanh()


class DeterministicCritic(nn.Module):
    """Single DDPG Q function with no clipped-double target."""

    def __init__(self, config):
        super().__init__()
        self.network = _network(config.observation_dim + config.action_dim, config.hidden_dim, 1)

    def forward(self, states, actions):
        return self.network(torch.cat((states, actions), -1)).squeeze(-1)


class TwinCritic(nn.Module):
    """Two independent action-value functions. No encoder parameters are shared."""

    def __init__(self, config):
        super().__init__()
        inputs = config.observation_dim + config.action_dim
        self.first = _network(inputs, config.hidden_dim, 1)
        self.second = _network(inputs, config.hidden_dim, 1)

    def forward(self, states, actions):
        inputs = torch.cat((states, actions), -1)
        return self.first(inputs).squeeze(-1), self.second(inputs).squeeze(-1)

    def minimum(self, states, actions):
        return torch.minimum(*self(states, actions))


@contextmanager
def _freeze(module):
    """Preserve gradients through actions while avoiding gradients on Q parameters."""
    flags = [p.requires_grad for p in module.parameters()]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(module.parameters(), flags, strict=True):
            parameter.requires_grad_(flag)


@torch.no_grad()
def _polyak(target, source, rate):
    for dst, src in zip(target.parameters(), source.parameters(), strict=True):
        dst.lerp_(src, rate)


class ControlTrainer:
    """Own optimizers, target networks and the delayed actor update clock.

    SAC uses entropy-regularized Bellman targets and learns log temperature.
    IQL fits a separate expectile value function and performs weighted
    maximum likelihood only on observed actions. TD3 and TD3+BC use noisy
    target actions and update both target networks on delayed policy steps.
    """

    def __init__(self, config: ControlConfig, *, device="cpu"):
        self.config = config
        self.steps = 0
        cfg = config
        self.modules = nn.ModuleDict()
        if cfg.algorithm == "ddpg" or cfg.algorithm.startswith("td3"):
            self.actor = nn.Sequential(
                _network(cfg.observation_dim, cfg.hidden_dim, cfg.action_dim), nn.Tanh(),
            )
            self.target_actor = deepcopy(self.actor).requires_grad_(False).eval()
            self.modules["target_actor"] = self.target_actor
        else:
            self.actor = SquashedPolicy(cfg)
        self.critic = DeterministicCritic(cfg) if cfg.algorithm == "ddpg" else TwinCritic(cfg)
        self.target_critic = deepcopy(self.critic).requires_grad_(False).eval()
        self.modules.update(dict(actor=self.actor, critic=self.critic, target_critic=self.target_critic))
        if cfg.algorithm == "iql":
            self.value = _network(cfg.observation_dim, cfg.hidden_dim, 1)
            self.modules["value"] = self.value
        if cfg.algorithm == "sac":
            self.modules["temperature"] = nn.ParameterDict({
                "log_alpha": nn.Parameter(torch.tensor(math.log(cfg.initial_temperature))),
            })
        self.modules.to(device)
        self.optimizers = {
            name: torch.optim.Adam(module.parameters(), lr=cfg.lr)
            for name, module in self.modules.items() if not name.startswith("target_")
        }

    @property
    def device(self):
        return next(self.actor.parameters()).device

    @property
    def temperature(self):
        return self.modules["temperature"]["log_alpha"].detach().exp()

    @torch.no_grad()
    def act(self, states, *, deterministic=True, exploration=0.1, generator=None):
        """Sample a normalized action or return the deterministic evaluation policy."""
        if deterministic:
            return self.actor(states)
        if isinstance(self.actor, SquashedPolicy):
            return self.actor.sample(states, generator)[0]
        if not 0 <= exploration < math.inf:
            raise ValueError("Invalid exploration scale")
        action = self.actor(states)
        return (action + exploration * _normal(action.shape, action, generator)).clamp(-1, 1)

    def _step(self, name, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {name} loss")
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.modules[name].parameters(), self.config.grad_clip or math.inf, error_if_nonfinite=True,
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach().item()

    @torch.no_grad()
    def bellman_target(self, batch, *, generator=None):
        """Read only target critics for bootstrapping stochastic and deterministic policies."""
        state = batch.next_states
        cfg = self.config
        if cfg.algorithm == "iql":
            baseline = self.value(state).squeeze(-1)
        elif cfg.algorithm == "sac":
            actions, logp = self.actor.sample(state, generator)
            baseline = self.target_critic.minimum(state, actions) - self.temperature * logp
        elif cfg.algorithm == "ddpg":
            baseline = self.target_critic(state, self.target_actor(state))
        else:
            actions = self.target_actor(state)
            noise = cfg.target_noise * _normal(actions.shape, actions, generator)
            smoothed = (actions + noise.clamp(-cfg.noise_clip, cfg.noise_clip)).clamp(-1, 1)
            baseline = self.target_critic.minimum(state, smoothed)
        return batch.rewards + batch.discounts * baseline

    def update(self, batch: TransitionBatch, *, weights=None, generator=None):
        """Update from one batch and return diagnostics and detached replay errors."""
        batch.validate()
        cfg = self.config
        s, a = batch.states.detach(), batch.actions.detach()
        if (s.size(-1) != cfg.observation_dim or a.size(-1) != cfg.action_dim
                or s.device != self.device or s.dtype != next(self.actor.parameters()).dtype):
            raise ValueError("Batch does not match the actor geometry, device or dtype")
        if weights is None:
            weights = torch.ones_like(batch.rewards)
        if (weights.shape != batch.rewards.shape or weights.device != self.device
                or not weights.isfinite().all() or (weights <= 0).any()):
            raise ValueError("Invalid importance weights")
        weights = weights.detach()

        def average(values):
            return (weights * values).mean()

        metrics = {}
        if cfg.algorithm == "iql":
            observed = self.target_critic.minimum(s, a).detach()
            value = self.value(s).squeeze(-1)
            advantage = observed - value.detach()
            regression = expectile_loss(observed - value, cfg.expectile)
            metrics["value_loss"] = self._step("value", average(regression))

        target = self.bellman_target(batch, generator=generator)
        if cfg.algorithm == "ddpg":
            error = self.critic(s, a) - target
            errors, critic = error.detach().abs(), error.square()
        else:
            left, right = self.critic(s, a)
            errors = torch.maximum((left - target).abs(), (right - target).abs()).detach()
            critic = (left - target).square() + (right - target).square()
        metrics["critic_loss"] = self._step("critic", average(critic))
        self.steps += 1
        metrics["step"] = self.steps
        if cfg.algorithm.startswith("td3") and self.steps % cfg.policy_delay:
            return metrics, errors

        with _freeze(self.critic):
            if cfg.algorithm == "iql":
                log_weight = (cfg.inverse_temperature * advantage).clamp_max(math.log(cfg.weight_cap))
                objective = -log_weight.exp() * self.actor.log_prob(s, a)
            elif cfg.algorithm == "sac":
                actions, logp = self.actor.sample(s, generator)
                objective = self.temperature * logp - self.critic.minimum(s, actions)
            else:
                actions = self.actor(s)
                estimate = self.critic(s, actions)
                if cfg.algorithm != "ddpg":
                    estimate = estimate[0]
                objective = -estimate
                if cfg.algorithm == "td3_bc":
                    scale = cfg.bc_alpha / estimate.detach().abs().mean().clamp_min(1e-6)
                    objective = scale * objective + (actions - a).square().mean(-1)
            metrics["actor_loss"] = self._step("actor", average(objective))

        if cfg.algorithm == "sac":
            target_entropy = -cfg.action_dim if cfg.target_entropy is None else cfg.target_entropy
            alpha = self.modules["temperature"]["log_alpha"]
            loss = -alpha * (logp.detach() + target_entropy)
            metrics["temperature_loss"] = self._step("temperature", average(loss))
            metrics["temperature"] = self.temperature.item()
        if cfg.algorithm == "ddpg" or cfg.algorithm.startswith("td3"):
            _polyak(self.target_actor, self.actor, cfg.target_rate)
        _polyak(self.target_critic, self.critic, cfg.target_rate)
        return metrics, errors

    def train_from_replay(self, replay: PrioritizedReplay, size, *, beta=0.4, generator=None):
        sample = replay.sample(size, beta=beta, generator=generator)
        stats, errors = self.update(sample.batch, weights=sample.weights, generator=generator)
        stats["updated_priorities"] = replay.update(sample, errors)
        return stats

    def state_dict(self):
        """Include target networks and step phase. The caller owns RNG and replay."""
        return dict(config=asdict(self.config), steps=self.steps, modules=self.modules.state_dict(),
                    optimizers={name: opt.state_dict() for name, opt in self.optimizers.items()})

    def load_state_dict(self, state):
        if state["config"] != asdict(self.config) or state["optimizers"].keys() != self.optimizers.keys():
            raise ValueError("Incompatible control trainer checkpoint")
        if type(state["steps"]) is not int or state["steps"] < 0:
            raise ValueError("Invalid optimizer step")
        self.modules.load_state_dict(state["modules"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.steps = state["steps"]
