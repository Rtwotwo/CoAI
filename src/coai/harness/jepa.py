"""Resumable momentum-teacher training for image and video JEPA models."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn

from ..models import IJepaForPreTraining, VJEPAForPreTraining
from ..models.vjepa21 import VJEPA21ForPreTraining


@dataclass(frozen=True)
class JEPASettings:
    """The schedule advances only after a complete optimizer step."""

    total_updates: int
    start_momentum: float = 0.996
    end_momentum: float = 1.
    grad_clip: float = 1.
    seed: int = 17

    def __post_init__(self):
        if type(self.total_updates) is not int or self.total_updates <= 0:
            raise ValueError("Expected a positive number of optimizer updates")
        if not 0 <= self.start_momentum <= self.end_momentum <= 1:
            raise ValueError("Expected nondecreasing teacher momentum")
        if not 0 < self.grad_clip < math.inf:
            raise ValueError("Expected a finite positive gradient clipping norm")

    def momentum(self, update):
        """Cosine interpolation between the initial and final EMA factors."""
        if type(update) is not int or not 0 <= update < self.total_updates:
            raise ValueError("Update outside the configured schedule")
        progress = update / max(self.total_updates - 1, 1)
        return self.start_momentum + 0.5 * (self.end_momentum - self.start_momentum) * (
            1 - math.cos(math.pi * progress)
        )


class JEPAHarness:
    """Accumulate microbatches, update the encoder and track feature statistics.

    A step processes one logical batch, including unequal microbatch sizes.
    Mask selection consumes a private generator, which is checkpointed with
    online weights, predictor, teacher and optimizer. Input ordering and
    data augmentation are owned by the caller.
    """

    def __init__(self, model, optimizer, settings: JEPASettings):
        if not isinstance(model, (IJepaForPreTraining, VJEPAForPreTraining, VJEPA21ForPreTraining)):
            raise TypeError("Use an image or video JEPA pretraining model")
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if any(id(p) not in optimized for p in model.parameters() if p.requires_grad):
            raise ValueError("The optimizer must include every trainable JEPA parameter")
        if any(p.requires_grad for p in model.teacher.parameters()):
            raise ValueError("The teacher must be frozen")
        self.model, self.optimizer = model, optimizer
        self.settings = settings
        self.updates = 0
        self.device = next(model.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(settings.seed)

    def step(self, batches):
        """Weight gradients by image count and update the teacher exactly once."""
        rate = self.settings.momentum(self.updates)
        batches = [batches] if isinstance(batches, Tensor) else list(batches)
        if not batches or any(
            not isinstance(x, Tensor) or x.ndim < 4 or not x.numel() or x.device != self.device for x in batches
        ):
            raise ValueError("Expected one or more nonempty image or video microbatches on the model device")
        size = sum(len(x) for x in batches)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        before = self.generator.get_state()
        losses, cosine = 0., 0.
        total = squares = None
        items = 0
        try:
            for images in batches:
                output = self.model(images, generator=self.generator)
                fraction = len(images) / size
                if not torch.isfinite(output.loss):
                    raise FloatingPointError("Nonfinite prediction loss")
                (output.loss * fraction).backward()
                losses += output.loss.detach().item() * fraction
                with torch.no_grad():
                    _, prediction, target, _ = output
                    features = prediction.float().flatten(0, -2)
                    match = nn.functional.cosine_similarity(features, target.float().reshape_as(features))
                    cosine += match.sum().item()
                    items += len(features)
                    first = features.sum(0)
                    second = features.square().sum(0)
                    total = first if total is None else total + first
                    squares = second if squares is None else squares + second
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.grad_clip, error_if_nonfinite=True)
        except Exception:
            self.generator.set_state(before)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.step()
        self.model.update_teacher(rate)
        self.updates += 1
        variance = (squares / items - (total / items).square()).clamp_min(0)
        return dict(update=self.updates, loss=losses, momentum=rate, gradient_norm=norm.item(),
                    target_count=items, cosine=cosine / items, feature_std=variance.sqrt().mean().item())

    def state_dict(self):
        """Return a self-contained snapshot suitable for torch.save."""
        return deepcopy(dict(model=self.model.state_dict(), config=self.model.config.to_dict(),
                             optimizer=self.optimizer.state_dict(), settings=asdict(self.settings),
                             optimizer_type=type(self.optimizer).__qualname__, updates=self.updates,
                             random=self.generator.get_state(), device_type=self.device.type))

    def load_state_dict(self, state):
        """Resume on the same device type with the original architecture and schedule."""
        if (state["config"] != self.model.config.to_dict() or state["settings"] != asdict(self.settings)
                or state["device_type"] != self.device.type or type(state["updates"]) is not int
                or not 0 <= state["updates"] <= self.settings.total_updates
                or state["optimizer_type"] != type(self.optimizer).__qualname__):
            raise ValueError("Incompatible JEPA training snapshot")
        generator = torch.Generator(device=self.device)
        generator.set_state(state["random"].cpu())
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        self.generator = generator
        self.updates = state["updates"]
