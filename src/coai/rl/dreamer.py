"""Two-optimizer training for Dreamer-style replay segments and imagination."""
# DreamerV3 reference: https://arxiv.org/abs/2301.04104

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import Tensor

from ..models.world_models.dreamer import DreamerConfig, DreamerModel


@dataclass(frozen=True)
class DreamerTrainingConfig:
    """Bound imagination memory independently from the replay segment length."""

    world_lr: float = 1e-4
    behavior_lr: float = 3e-5
    horizon: int = 15
    max_starts: int = 128
    max_grad_norm: float = 10.0

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.horizon, self.max_starts)):
            raise ValueError("Use positive integers for horizon and start count")
        if not all(0 < value < math.inf for value in (self.world_lr, self.behavior_lr, self.max_grad_norm)):
            raise ValueError("Use finite positive learning rates and gradient bound")


class DreamerTrainer:
    """Optimize world, policy and value from one aligned replay batch.

    Both objectives use the same parameter snapshot. The behavior pass uses
    detached posterior starts and simulated rewards. Check both gradient
    norms before advancing either optimizer. Callers own the replay stream.
    """

    def __init__(
        self, model: DreamerModel, config: DreamerTrainingConfig = DreamerTrainingConfig(), *, seed: int = 17,
    ):
        self.model = model
        self.config = config
        self.world_optimizer = torch.optim.AdamW(model.world_parameters(), lr=config.world_lr)
        self.behavior_optimizer = torch.optim.AdamW(model.behavior_parameters(), lr=config.behavior_lr)
        self.generator = torch.Generator(device=model.rssm.initial_memory.device).manual_seed(seed)
        self.steps = 0

    def step(
        self, observations: Tensor, actions: Tensor, rewards: Tensor, terminated: Tensor,
        *, truncated: Tensor | None = None, valid: Tensor | None = None,
    ) -> dict[str, float]:
        """Train on one segment per row, including a final sensory observation."""
        model = self.model.train()
        model.zero_grad(set_to_none=True)
        world = model.world_loss(
            observations, actions, rewards, terminated,
            valid=valid, truncated=truncated, generator=self.generator,
        )
        if not world.loss.isfinite():
            raise FloatingPointError("Non-finite world objective")
        world.loss.backward()
        starts = world.starts
        n = starts.deterministic.size(0)
        if n > self.config.max_starts:
            selected = torch.randperm(n, device=actions.device, generator=self.generator)[:self.config.max_starts]
            starts = starts.select(selected)
        behavior = model.behavior_loss(starts, self.config.horizon, generator=self.generator)
        total = behavior.actor + behavior.critic
        if not total.isfinite() or not behavior.returns.isfinite().all():
            raise FloatingPointError("Non-finite imagined objective")
        total.backward()
        world_norm = torch.nn.utils.clip_grad_norm_(
            model.world_parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
        )
        behavior_norm = torch.nn.utils.clip_grad_norm_(
            model.behavior_parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
        )
        self.world_optimizer.step()
        self.behavior_optimizer.step()
        model.update_targets(behavior.returns)
        self.steps += 1
        return {
            "world": world.loss.item(), "reconstruction": world.reconstruction.item(),
            "reward": world.reward.item(), "continuation": world.continuation.item(),
            "dynamics_kl": world.dynamics.item(), "representation_kl": world.representation.item(),
            "actor": behavior.actor.item(), "critic": behavior.critic.item(),
            "entropy": behavior.entropy.item(), "world_grad_norm": world_norm.item(),
            "behavior_grad_norm": behavior_norm.item(), "starts": float(starts.deterministic.size(0)),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        """Write a new file. External replay and environment positions are caller-owned."""
        with Path(path).open("xb") as stream:
            torch.save({
                "version": 1, "device": self.generator.device.type,
                "architecture": self.model.config.to_dict(), "training": asdict(self.config),
                "model": self.model.state_dict(), "world": self.world_optimizer.state_dict(),
                "behavior": self.behavior_optimizer.state_dict(), "step": self.steps,
                "generator": self.generator.get_state(),
            }, stream)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str | torch.device = "cpu") -> "DreamerTrainer":
        """Restore the next random draw on the original device family."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1 or state["device"] != torch.device(device).type:
            raise ValueError("Incompatible Dreamer checkpoint or device family")
        with torch.random.fork_rng(devices=[]):
            model = DreamerModel(DreamerConfig.from_dict(state["architecture"]))
        model.load_state_dict(state["model"], strict=True)
        trainer = cls(model.to(device), DreamerTrainingConfig(**state["training"]))
        trainer.world_optimizer.load_state_dict(state["world"])
        trainer.behavior_optimizer.load_state_dict(state["behavior"])
        trainer.generator.set_state(state["generator"])
        trainer.steps = state["step"]
        return trainer
