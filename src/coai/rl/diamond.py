"""Episode replay, world fitting and imagined control for DIAMOND.

The trainer owns two optimizers and independent random streams. Its checkpoint
preserves replay order, optimizer moments and the next random draw. A regular
save_pretrained directory remains the lightweight inference format.
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor

from ..models.diamond import (
    DiamondBatch,
    DiamondConfig,
    DiamondModel,
    SamplingConfig,
    normalize_pixels,
)


@dataclass(frozen=True)
class Episode:
    """One trajectory without batch or padding axes, including its final frame."""

    frames: Tensor
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor

    @property
    def length(self) -> int:
        return self.actions.size(0)

    def as_batch(self) -> DiamondBatch:
        """Add a single batch dimension without modifying any storage."""
        return DiamondBatch(
            self.frames.unsqueeze(0),
            self.actions.unsqueeze(0),
            self.rewards.unsqueeze(0),
            self.terminated.unsqueeze(0),
            self.truncated.unsqueeze(0),
        )

    def snapshot(self) -> dict[str, Tensor]:
        """Return an independent CPU copy suitable for a tensor-only checkpoint."""
        return {
            name: value.detach().cpu().clone()
            for name, value in vars(self).items()
        }


class DiamondReplay:
    """Keep complete episode segments on CPU within a fixed transition budget.

    Sample uniformly over eligible prediction starts across the whole replay.
    Longer episodes contain more eligible starts. Near an episode boundary the
    sampler pads missing targets and marks them invalid. Every returned row
    still contains at least one valid successor after the context.

    Capacity counts transitions, not images or bytes. Eviction removes whole
    oldest episodes, preserving all temporal boundaries. A single episode
    larger than the budget is rejected before any existing data is evicted.
    """

    def __init__(self, config: DiamondConfig, capacity: int = 10000):
        if type(capacity) is not int or capacity < config.history:
            raise ValueError("Replay capacity must hold at least one complete context and target")
        self.config = config
        self.capacity = capacity
        self._episodes: deque[Episode] = deque()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def episodes(self) -> int:
        return len(self._episodes)

    @property
    def eligible_starts(self) -> int:
        """Count all windows containing a full context and at least one target."""
        return self._size - self.episodes * (self.config.history - 1)

    def add(self, episode: Episode) -> None:
        """Validate and copy one episode. No caller-owned tensor is retained."""
        if episode.actions.ndim != 1 or episode.length > self.capacity:
            raise ValueError("Expected a single episode within the replay capacity")
        episode.as_batch().prepare(self.config)
        if self._episodes and episode.frames.shape[1:] != self._episodes[0].frames.shape[1:]:
            raise ValueError("Replay requires common image geometry across episodes")
        owned = Episode(**episode.snapshot())
        while self._size + owned.length > self.capacity:
            self._size -= self._episodes.popleft().length
        self._episodes.append(owned)
        self._size += owned.length

    def windows(self, indices: Tensor, predictions: int) -> DiamondBatch:
        """Fetch deterministic global window offsets for debugging and evaluation."""
        if type(predictions) is not int or predictions < 1:
            raise ValueError("At least one future target is required")
        if indices.ndim != 1 or indices.dtype != torch.long or not indices.numel():
            raise ValueError("Expected a nonempty index vector")
        if ((indices < 0) | (indices >= self.eligible_starts)).any():
            raise IndexError("Replay window outside the current buffer")
        indices = indices.cpu()
        history = self.config.history
        episodes = list(self._episodes)
        sizes = torch.tensor([episode.length - history + 1 for episode in episodes])
        ends = sizes.cumsum(0)
        owners = torch.searchsorted(ends, indices.contiguous(), right=True)
        offsets = indices - (ends - sizes)[owners]
        steps = history - 1 + predictions
        batch = indices.numel()
        geometry = episodes[0].frames.shape[1:]
        frames = torch.zeros((batch, steps + 1, *geometry), dtype=torch.float32)
        actions = torch.zeros(batch, steps, dtype=torch.long)
        rewards = torch.zeros(batch, steps, dtype=torch.float32)
        terminal = torch.zeros(batch, steps, dtype=torch.bool)
        timeout = torch.zeros_like(terminal)
        valid = torch.zeros_like(terminal)

        for row, (owner, start) in enumerate(zip(owners.tolist(), offsets.tolist())):
            episode = episodes[owner]
            stop = min(start + steps, episode.length)
            length = stop - start
            frames[row, :length + 1] = normalize_pixels(episode.frames[start:stop + 1])
            actions[row, :length] = episode.actions[start:stop]
            rewards[row, :length] = episode.rewards[start:stop]
            terminal[row, :length] = episode.terminated[start:stop]
            timeout[row, :length] = episode.truncated[start:stop]
            valid[row, :length] = True
        return DiamondBatch(frames, actions, rewards, terminal, timeout, valid)

    def sample(
        self,
        batch_size: int,
        predictions: int,
        *,
        generator: torch.Generator | None = None,
    ) -> DiamondBatch:
        """Draw independent CPU offsets with replacement."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive batch size")
        if not self.eligible_starts:
            raise ValueError("Replay is empty")
        offsets = torch.randint(self.eligible_starts, (batch_size,), generator=generator)
        return self.windows(offsets, predictions)

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "episodes": [episode.snapshot() for episode in self._episodes],
        }

    @classmethod
    def from_state_dict(cls, config: DiamondConfig, state: dict) -> "DiamondReplay":
        """Validate a restored buffer before exposing it to a trainer."""
        replay = cls(config, state["capacity"])
        for row in state["episodes"]:
            episode = Episode(**row)
            if len(replay) + episode.length > replay.capacity:
                raise ValueError("Checkpoint replay exceeds its declared capacity")
            replay.add(episode)
        return replay


@dataclass(frozen=True)
class DiamondTrainingConfig:
    """Local single-device training settings for distinct dynamics and control phases."""

    batch_size: int = 8
    predictions: int = 3
    horizon: int = 5
    world_lr: float = 2e-4
    policy_lr: float = 1e-4
    max_grad_norm: float = 1.0
    feedback: float = 0.0
    gamma: float = 0.99
    trace_decay: float = 0.95
    entropy_weight: float = 0.01
    value_weight: float = 0.5
    ema_decay: float = 0.995
    normalize_advantage: bool = False
    sampling: SamplingConfig = SamplingConfig()

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.batch_size, self.predictions, self.horizon)):
            raise ValueError("Batch size and prediction horizons must be positive integers")
        if not all(0 < x < math.inf for x in (self.world_lr, self.policy_lr, self.max_grad_norm)):
            raise ValueError("Expected finite positive learning rates and gradient bound")
        if not all(0 <= x <= 1 for x in (self.feedback, self.gamma, self.trace_decay)):
            raise ValueError("Invalid feedback, discount or trace decay")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("EMA decay must lie in [0, 1)")
        if not all(0 <= x < math.inf for x in (self.entropy_weight, self.value_weight)):
            raise ValueError("Invalid entropy or critic coefficient")
        if not isinstance(self.sampling, SamplingConfig):
            raise TypeError("Use SamplingConfig for integrator options")


class DiamondTrainer:
    """Alternate real transition fitting and on-policy updates in imagined worlds.

    Move the model to the desired device before constructing this trainer.
    Replay draws always use a CPU generator. The independent world and actor
    streams are created on the model device, preventing diagnostic sampling
    in one phase from advancing the stochastic state of the other.
    """

    def __init__(
        self,
        model: DiamondModel,
        replay: DiamondReplay,
        config: DiamondTrainingConfig = DiamondTrainingConfig(),
        *,
        seed: int = 17,
    ):
        if replay.config != model.config:
            raise ValueError("Replay and world model configurations differ")
        if model.config.objective == "flow" and config.sampling.churn:
            raise ValueError("Flow does not support EDM churn")
        self.model = model
        self.replay = replay
        self.config = config
        self.world_optimizer = torch.optim.AdamW(model.world_parameters(), lr=config.world_lr)
        self.policy_optimizer = torch.optim.AdamW(model.policy.parameters(), lr=config.policy_lr)
        self.data_rng = torch.Generator(device="cpu").manual_seed(seed)
        self.world_rng = torch.Generator(device=model.device).manual_seed(seed + 1)
        self.policy_rng = torch.Generator(device=model.device).manual_seed(seed + 2)
        self.world_steps = 0
        self.policy_steps = 0
        self._averaging = False
        self._ema = {}
        if config.ema_decay:
            self._ema = {
                name: parameter.detach().clone()
                for name, parameter in self._named_world()
            }

    def _named_world(self):
        for name, parameter in self.model.named_parameters():
            if not name.startswith("policy."):
                yield name, parameter

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Track the world parameters only. Keep the policy strictly on-policy."""
        if self._ema:
            for name, parameter in self._named_world():
                self._ema[name].lerp_(parameter, 1 - self.config.ema_decay)

    @contextmanager
    def averaged_world(self):
        """Temporarily use smoothed dynamics for rollout or validation.

        Restoring weights in a finally block prevents a failed rollout from
        leaving the optimizer attached to inconsistent parameter values.
        This context is single-threaded and must not overlap world backprop.
        """
        if self._averaging:
            raise RuntimeError("World averaging cannot be nested")
        if not self._ema:
            yield self.model
            return
        original = {}
        self._averaging = True
        try:
            with torch.no_grad():
                for name, parameter in self._named_world():
                    original[name] = parameter.detach().clone()
                    parameter.copy_(self._ema[name])
            yield self.model
        finally:
            with torch.no_grad():
                for name, parameter in self._named_world():
                    if name in original:
                        parameter.copy_(original[name])
            self._averaging = False

    def _optimize(
        self,
        loss: Tensor,
        parameters: Iterable[Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Clip only the active subsystem and abort before a non-finite update."""
        if not loss.isfinite():
            raise FloatingPointError("Training loss must be finite")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            list(parameters),
            self.config.max_grad_norm,
            error_if_nonfinite=True,
        )
        optimizer.step()
        return norm.item()

    def _draw(self, predictions: int) -> DiamondBatch:
        batch = self.replay.sample(self.config.batch_size, predictions, generator=self.data_rng)
        return batch.to(self.model.device)

    def train_world(self, batch: DiamondBatch | None = None) -> dict[str, float]:
        """Update denoising and outcomes on observed episode segments."""
        if self._averaging:
            raise RuntimeError("Cannot optimize the averaged world")
        if batch is None:
            batch = self._draw(self.config.predictions)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        result = self.model.world_loss(
            batch,
            feedback=self.config.feedback,
            generator=self.world_rng,
        )
        norm = self._optimize(result.loss, self.model.world_parameters(), self.world_optimizer)
        self._update_ema()
        self.world_steps += 1
        return {
            "world_loss": result.loss.item(),
            "image_loss": result.image.item(),
            "reward_loss": result.reward.item(),
            "end_loss": result.end.item(),
            "world_grad_norm": norm,
            "world_targets": float(result.count),
        }

    def train_policy(self, batch: DiamondBatch | None = None) -> dict[str, float]:
        """Initialize from real prefixes and train on newly imagined trajectories."""
        if batch is None:
            batch = self._draw(1)
        data = batch.prepare(self.model.config)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        cfg = self.config
        with self.averaged_world():
            state = self.model.reset(*data.prefix(self.model.config.history))
            result = self.model.policy_loss(
                state,
                cfg.horizon,
                options=cfg.sampling,
                gamma=cfg.gamma,
                trace_decay=cfg.trace_decay,
                value_weight=cfg.value_weight,
                entropy_weight=cfg.entropy_weight,
                normalize_advantage=cfg.normalize_advantage,
                generator=self.policy_rng,
            )
        norm = self._optimize(result.loss, self.model.policy.parameters(), self.policy_optimizer)
        self.policy_steps += 1
        return {
            "policy_loss": result.loss.item(),
            "actor_loss": result.actor.item(),
            "critic_loss": result.critic.item(),
            "entropy": result.entropy.item(),
            "policy_grad_norm": norm,
            "imagined_actions": float(result.count),
        }

    def step(self) -> dict[str, float]:
        """Perform one supervised world update followed by one on-policy update."""
        return {**self.train_world(), **self.train_policy()}

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist a full training snapshot in a newly created local file."""
        if self._averaging:
            raise RuntimeError("Save the live optimizer parameters outside the averaging context")
        snapshot = {
            "format": 1,
            "device": self.model.device.type,
            "model_config": self.model.config.to_dict(),
            "training_config": asdict(self.config),
            "model": self.model.state_dict(),
            "world_optimizer": self.world_optimizer.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "world_steps": self.world_steps,
            "policy_steps": self.policy_steps,
            "ema": self._ema,
            "replay": self.replay.state_dict(),
            "data_rng": self.data_rng.get_state(),
            "world_rng": self.world_rng.get_state(),
            "policy_rng": self.policy_rng.get_state(),
        }
        with Path(path).open("xb") as stream:
            torch.save(snapshot, stream)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "DiamondTrainer":
        """Resume on the original device family to preserve generator semantics."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != 1 or state["device"] != torch.device(device).type:
            raise ValueError("Expected a matching training format and random-generator device type")
        config = DiamondConfig.from_dict(state["model_config"])
        settings = state["training_config"]
        settings["sampling"] = SamplingConfig(**settings["sampling"])
        options = DiamondTrainingConfig(**settings)
        replay = DiamondReplay.from_state_dict(config, state["replay"])
        with torch.random.fork_rng(devices=[]):
            model = DiamondModel(config)
        model.load_state_dict(state["model"], strict=True)
        trainer = cls(model.to(device), replay, options)
        trainer.world_optimizer.load_state_dict(state["world_optimizer"])
        trainer.policy_optimizer.load_state_dict(state["policy_optimizer"])
        if trainer._ema.keys() != state["ema"].keys():
            raise ValueError("Averaged parameter names differ from the restored model")
        for name, value in state["ema"].items():
            if value.shape != trainer._ema[name].shape:
                raise ValueError("Inconsistent averaged parameter geometry")
            trainer._ema[name].copy_(value)
        trainer.world_steps = state["world_steps"]
        trainer.policy_steps = state["policy_steps"]
        trainer.data_rng.set_state(state["data_rng"])
        trainer.world_rng.set_state(state["world_rng"])
        trainer.policy_rng.set_state(state["policy_rng"])
        return trainer
