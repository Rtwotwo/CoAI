"""Episode-aware clip indexing and optimization for the hierarchical world model.

The input contract separates observations from transitions. In particular the
last observation of a terminated episode has no outgoing action. A time-limit
cut still creates an episode boundary for representation learning.
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from .configuration_hjepa import HJEPAConfig
from .modeling_hjepa import HJEPAModel


class Episode(NamedTuple):
    """Unbatched observations [T, ...] and aligned controls [T - 1, A]."""

    observations: Tensor
    actions: Tensor


class ClipBatch(NamedTuple):
    """Batch-major data, episode indices and offsets in primitive steps."""

    observations: Tensor
    actions: Tensor
    episode: Tensor
    start: Tensor

    def to(self, device: torch.device | str) -> "ClipBatch":
        return ClipBatch(*(item.to(device) for item in self))


class EpisodeClips(Dataset):
    """Map consecutive dataset indices to valid clips without copying a replay.

    Construction costs O(number of episodes) time and memory. A binary search
    over cumulative counts locates a clip in logarithmic time. Episodes too
    short for even one top-level transition are skipped. Sampling is uniform
    over valid starting positions, so longer episodes contribute more often.

    Keep episodes immutable while this index is in use. Returned individual
    clips are views. The batched sampling method materializes a new tensor.
    """

    def __init__(
        self, episodes: Sequence[Episode], config: HJEPAConfig, *,
        top_states: int = 3, step: int = 1,
    ):
        if type(step) is not int or step < 1 or type(top_states) is not int or top_states < 2:
            raise ValueError("Use a positive sampling step and at least two coarse states")
        self.step = step
        self.clip_length = max(config.required_frames(top_states), config.training_frames)
        self.episodes = tuple(episodes)
        self.ends = []
        count = 0
        geometry = None
        for episode in self.episodes:
            obs, actions = episode
            if not obs.is_floating_point() or not actions.is_floating_point() or not obs.numel():
                raise ValueError("Normalize observations and actions to floating point")
            if config.observation_dim is None:
                if obs.ndim != 4 or obs.size(1) != config.channels:
                    raise ValueError("Expected [time, channels, height, width] frames")
                if any(size % config.patch_size for size in obs.shape[-2:]):
                    raise ValueError("Image dimensions must be divisible by the patch size")
            elif obs.ndim != 2 or obs.size(1) != config.observation_dim:
                raise ValueError("Wrong vector observation dimension")
            if actions.shape != (obs.size(0) - 1, config.action_dim):
                raise ValueError("Each pair of consecutive observations needs one control")
            if actions.device != obs.device or actions.dtype != obs.dtype:
                raise ValueError("Observations and controls must share dtype and device")
            shape = (obs.shape[1:], obs.device, obs.dtype)
            if geometry is not None and shape != geometry:
                raise ValueError("All episodes must share geometry, device and dtype")
            geometry = shape
            count += max(0, (obs.size(0) - self.clip_length) // step + 1)
            self.ends.append(count)
        if count == 0:
            raise ValueError(f"No episode contains {self.clip_length} consecutive states")

    def __len__(self) -> int:
        return self.ends[-1]

    def locate(self, index: int) -> tuple[int, int]:
        """Return the source episode ID and primitive offset for a dataset row."""
        if type(index) is not int or index < 0 or index >= len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        previous = self.ends[episode - 1] if episode else 0
        return episode, (index - previous) * self.step

    def __getitem__(self, index: int) -> Episode:
        episode, start = self.locate(index)
        obs, actions = self.episodes[episode]
        stop = start + self.clip_length
        return Episode(obs[start:stop], actions[start:stop - 1])

    def sample(self, batch_size: int, *, generator: torch.Generator | None = None) -> ClipBatch:
        """Sample with replacement, using a CPU generator independent of SIGReg."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive batch size")
        rows = torch.randint(len(self), (batch_size,), generator=generator, device="cpu").tolist()
        locations = [self.locate(row) for row in rows]
        clips = [self[row] for row in rows]
        device = clips[0].observations.device
        return ClipBatch(
            torch.stack([x.observations for x in clips]),
            torch.stack([x.actions for x in clips]),
            torch.tensor([pos[0] for pos in locations], device=device),
            torch.tensor([pos[1] for pos in locations], device=device),
        )


@dataclass(frozen=True)
class LevelMetrics:
    """Detached objective components at one temporal resolution."""

    transitions: int
    regression: float
    regularization: float
    inverse: float


@dataclass(frozen=True)
class WorldStep:
    """Diagnostics after a successful optimizer step."""

    step: int
    loss: float
    grad_norm: float
    levels: tuple[LevelMetrics, ...]


class WorldTrainer:
    """Optimize all temporal levels together, with explicit stochastic state.

    Keep the replay and its CPU generator outside the optimizer state. Save
    both RNG streams with the model and optimizer so the next sampled clip
    and random SIGReg projections can be reproduced on the same device.
    """

    def __init__(
        self, model: HJEPAModel, optimizer: torch.optim.Optimizer, *,
        max_grad_norm: float = 1.0, seed: int = 0,
    ):
        if not 0 < max_grad_norm < math.inf:
            raise ValueError("Use a finite positive clipping bound")
        trainable = {p for p in model.parameters() if p.requires_grad}
        optimized = {p for group in optimizer.param_groups for p in group["params"]}
        if not trainable or not trainable <= optimized or not optimized <= set(model.parameters()):
            raise ValueError("Optimizer must include all trainable weights and no foreign parameters")
        self.model = model
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        self.updates = 0
        self.device = next(model.parameters()).device
        self.sampling = torch.Generator(device="cpu").manual_seed(seed)
        self.projections = torch.Generator(device=self.device).manual_seed(seed + 1)

    def train_step(self, data: EpisodeClips, batch_size: int) -> WorldStep:
        """Sample a single joint batch so SIGReg sees the full population."""
        batch = data.sample(batch_size, generator=self.sampling).to(self.device)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            output = self.model(batch.observations, batch.actions, generator=self.projections)
            if not torch.isfinite(output.loss):
                raise FloatingPointError("Nonfinite hierarchical objective")
            output.loss.backward()
            norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True,
            )
            self.optimizer.step()
            self.updates += 1
            levels = tuple(
                LevelMetrics(
                    level.predicted.size(1), float(level.regression.detach()),
                    float(level.regularization.detach()), float(level.inverse.detach()),
                )
                for level in output.levels
            )
            return WorldStep(self.updates, float(output.loss.detach()), float(norm), levels)
        finally:
            self.optimizer.zero_grad(set_to_none=True)

    def state_dict(self) -> dict:
        """Return a PyTorch state dictionary for immediate serialization."""
        return {
            "config": self.model.config.to_dict(),
            "model": self.model.state_dict(),
            "optimizer_type": type(self.optimizer).__qualname__,
            "optimizer": self.optimizer.state_dict(),
            "max_grad_norm": self.max_grad_norm,
            "updates": self.updates,
            "sampling": self.sampling.get_state(),
            "projections": self.projections.get_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a snapshot loaded with map_location='cpu' and weights_only=True."""
        if HJEPAConfig.from_dict(state["config"]) != self.model.config:
            raise ValueError("Checkpoint configuration does not match this hierarchy")
        if type(self.optimizer).__qualname__ != state["optimizer_type"]:
            raise ValueError("Construct the original optimizer type before restoring")
        if type(state["updates"]) is not int or state["updates"] < 0 or not 0 < state["max_grad_norm"] < math.inf:
            raise ValueError("Invalid trainer metadata")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.max_grad_norm = state["max_grad_norm"]
        self.updates = state["updates"]
        self.sampling.set_state(state["sampling"].cpu())
        self.projections.set_state(state["projections"].cpu())
