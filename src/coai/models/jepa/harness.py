"""Resumable JEPA optimization for image, video, audio and action sequences.

EMA training reference: https://github.com/facebookresearch/ijepa
Cross-modal targets: https://arxiv.org/abs/2606.25225 and https://arxiv.org/abs/2512.10942
World and action models: https://arxiv.org/abs/2603.19312 and https://arxiv.org/abs/2610.12818
Teacher-free statistics: https://arxiv.org/abs/2511.08544
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn

from . import IJepaForPreTraining, VJEPAForPreTraining, LeWMModel, LeWAMModel
from .hjepa import HJEPAModel
from .lejepa import LeJEPAForPreTraining
from .mjepa import MJEPAForPreTraining
from .music_jepa import MusicJEPAForPreTraining
from .pjepa import PJEPAForPreTraining
from .vljepa import VLJEPAForPreTraining
from .vjepa2_ac import VJEPA2ACModel
from .vjepa21 import VJEPA21ForPreTraining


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
        teacher_models = (IJepaForPreTraining, VJEPAForPreTraining, VJEPA21ForPreTraining,
                          MJEPAForPreTraining, MusicJEPAForPreTraining, PJEPAForPreTraining)
        self.has_teacher = isinstance(model, teacher_models)
        self.world_action = isinstance(model, (LeWMModel, LeWAMModel, VJEPA2ACModel))
        if not (self.has_teacher or self.world_action or isinstance(
                model, (LeJEPAForPreTraining, VLJEPAForPreTraining, HJEPAModel))):
            raise TypeError("Expected a supported JEPA pretraining or hierarchical model")
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if any(id(p) not in optimized for p in model.parameters() if p.requires_grad):
            raise ValueError("The optimizer must include every trainable JEPA parameter")
        if self.has_teacher and any(p.requires_grad for p in model.teacher.parameters()):
            raise ValueError("The teacher must be frozen")
        self.model, self.optimizer = model, optimizer
        self.settings = settings
        self.updates = 0
        self.device = next(model.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(settings.seed)

    def _batch_size(self, batch):
        """Require aligned leading axes before modifying any gradients or RNG."""
        if isinstance(batch, Tensor):
            if batch.ndim < 4:
                raise ValueError("Use a tensor for images, video or multiple image views")
            values = [batch]
        elif isinstance(batch, dict) and batch:
            if "generator" in batch or "mask_options" in batch:
                raise ValueError("The harness owns sampling options")
            values = []
            for key, item in batch.items():
                if key == "views" and isinstance(item, (list, tuple)):
                    values.extend(item)
                elif item is not None:
                    values.append(item)
        else:
            raise ValueError("Supply a tensor or a mapping of named model inputs")
        if not values or any(not isinstance(x, Tensor) or not x.ndim or not x.numel()
                             or x.device != self.device for x in values):
            raise ValueError("Expected nonempty tensors on the model device")
        if any(len(x) != len(values[0]) for x in values):
            raise ValueError("Aligned modalities and masks must share the batch axis")
        return len(values[0])

    def _reports(self, batches, counts, mask_options):
        """Yield a scalar loss, prediction rows, optional target rows and relative weight.

        Global statistics and contrastive negatives must span all microbatches.
        A list of crops is passed as a named views field to avoid confusing it
        with a sequence of independent microbatches.
        """
        model = self.model
        if isinstance(model, MusicJEPAForPreTraining):
            # Training objective and temporal masks follow Algorithm 1.
            # https://arxiv.org/abs/2607.22000
            options = {} if mask_options is None else mask_options
            if (not isinstance(options, dict) or options.keys() - {"random_mask"}
                    or type(options.get("random_mask", False)) is not bool):
                raise ValueError("Music-JEPA accepts only a boolean random_mask option")
            required = {"spectrogram", "piano_roll", "pedal"}
            if any(not isinstance(x, dict) or not required <= x.keys()
                   or x.keys() - required - {"time_mask"} for x in batches):
                raise ValueError("Use named Music-JEPA features and an optional time_mask")
            for batch, count in zip(batches, counts, strict=True):
                result = model(**batch, generator=self.generator, **options)
                # Sound and action have different patch counts. Only the
                # sound pairs contribute to the generic cosine diagnostic.
                yield result.loss, result.predictions, result.targets, count / sum(counts)
            return
        if mask_options is not None and not hasattr(model, "multiblock"):
            raise ValueError("This family has no block mask sampler")
        if self.world_action:
            # V-JEPA 2-AC uses a fixed horizon across aligned clips.
            # https://arxiv.org/abs/2506.09985
            # BatchNorm and the characteristic-function statistic both need
            # the entire population. Materialize one logical batch explicitly.
            if any(not isinstance(x, dict) or x.keys() != batches[0].keys() for x in batches):
                raise ValueError("World model batches need matching named inputs")
            inputs = {}
            for key in batches[0]:
                values = [batch[key] for batch in batches]
                if all(value is None for value in values):
                    continue
                if any(value is None or value.shape[1:] != values[0].shape[1:] for value in values):
                    raise ValueError(f"Inconsistent world model input {key}")
                inputs[key] = torch.cat(values) if len(values) > 1 else values[0]
            # Dropout consumes a device RNG, whereas flow and projection
            # sampling use the harness generator. Fork the former for exact
            # replay without advancing the caller's default random stream.
            devices = [self.device.index] if self.device.type == "cuda" else []
            seed = torch.randint(2 ** 31, (), generator=self.generator, device=self.device).item()
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                result = model(**inputs, generator=self.generator)
            if isinstance(model, LeWMModel):
                yield result.loss, result.predictions, result.states[:, 1:], 1.
            else:
                yield result.loss, result.next_state, result.target_state, 1.
            return
        if isinstance(model, LeJEPAForPreTraining):
            views = [x["views"] if isinstance(x, dict) else x for x in batches]
            result = model.population(views, generator=self.generator)
            yield result.loss, result.embeddings, result.centroid.expand_as(result.embeddings), 1.
            return
        if isinstance(model, VLJEPAForPreTraining):
            # Preserve negatives across variable sequence lengths and singleton shards.
            predictions, targets = [], []
            for x in batches:
                if not isinstance(x, dict) or not {"pixels", "query", "answers"} <= x.keys():
                    raise ValueError("VL-JEPA requires pixels, query and answers")
                if x.keys() - {"pixels", "query", "answers", "query_valid", "answer_valid"}:
                    raise ValueError("Unknown vision-language input")
                predictions.append(model.model(x["pixels"], x["query"], x.get("query_valid")))
                targets.append(model.encode_text(x["answers"], x.get("answer_valid")))
            predicted, target = torch.cat(predictions), torch.cat(targets)
            if len(predicted) < 2:
                raise ValueError("Contrastive learning requires at least two pairs")
            logits = predicted @ target.T / model.config.temperature
            labels = torch.arange(len(logits), device=self.device)
            loss = .5 * (nn.functional.cross_entropy(logits, labels) +
                         nn.functional.cross_entropy(logits.T, labels))
            yield loss, predicted, target, 1.
            return
        size = sum(counts)
        for batch, count in zip(batches, counts, strict=True):
            args, kw = ((), batch) if isinstance(batch, dict) else ((batch,), {})
            if mask_options is None:
                output = model(*args, **kw, generator=self.generator)
            else:
                output = model.multiblock(*args, **kw, generator=self.generator, **mask_options)
            if isinstance(model, PJEPAForPreTraining):
                predicted, target = output.predictions[output.mask], output.targets[output.mask]
            elif isinstance(model, MJEPAForPreTraining):
                # Pooled context vectors have no single paired target across nine losses.
                predicted = torch.cat(tuple(output.representations.values()))
                target = None
            elif isinstance(model, HJEPAModel):
                predicted = torch.cat([level.predicted.flatten(0, 1) for level in output.levels])
                target = torch.cat([level.trajectory.states[:, 1:].flatten(0, 1) for level in output.levels])
            else:
                _, predicted, target, _ = output
            yield output.loss, predicted, target, count / size

    def step(self, batches, *, mask_options=None):
        """Train once from a tensor, named input mapping or iterable of either.

        The generator is restored if forward, backward or gradient checks
        fail. The optimizer and teacher advance once per successful update.
        No teacher is created for the teacher-free objectives.
        """
        rate = self.settings.momentum(self.updates)
        batches = [batches] if isinstance(batches, (Tensor, dict)) else list(batches)
        if not batches:
            raise ValueError("Empty logical batch")
        counts = [self._batch_size(x) for x in batches]
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        before = self.generator.get_state()
        # BatchNorm updates running statistics during forward. Restore them
        # alongside the sampler if a nonfinite loss aborts this update.
        running = [(value, value.clone()) for layer in self.model.modules()
                   if isinstance(layer, nn.BatchNorm1d) for value in layer.buffers()] if self.world_action else []
        losses, cosine = 0., 0.
        total = squares = None
        items = matched = 0
        try:
            for loss, prediction, target, fraction in self._reports(batches, counts, mask_options):
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite prediction loss")
                (loss * fraction).backward()
                losses += loss.detach().item() * fraction
                with torch.no_grad():
                    features = prediction.float().flatten(0, -2)
                    if target is not None:
                        match = nn.functional.cosine_similarity(features, target.float().reshape_as(features))
                        cosine += match.sum().item()
                        matched += len(features)
                    items += len(features)
                    first = features.sum(0)
                    second = features.square().sum(0)
                    total = first if total is None else total + first
                    squares = second if squares is None else squares + second
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.grad_clip, error_if_nonfinite=True)
        except Exception:
            self.generator.set_state(before)
            with torch.no_grad():
                for value, snapshot in running:
                    value.copy_(snapshot)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.step()
        if self.has_teacher:
            self.model.update_teacher(rate)
        self.updates += 1
        variance = (squares / items - (total / items).square()).clamp_min(0)
        return dict(update=self.updates, loss=losses, momentum=rate if self.has_teacher else None,
                    gradient_norm=norm.item(), target_count=matched, feature_count=items,
                    cosine=cosine / matched if matched else None, feature_std=variance.sqrt().mean().item())

    def state_dict(self):
        """Return a self-contained snapshot suitable for torch.save."""
        return deepcopy(dict(model=self.model.state_dict(), config=self.model.config.to_dict(),
                             optimizer=self.optimizer.state_dict(), settings=asdict(self.settings),
                             optimizer_type=type(self.optimizer).__qualname__, updates=self.updates,
                             random=self.generator.get_state(), device_type=self.device.type))

    def load_state_dict(self, state):
        """Resume on the same device type with the original architecture and schedule."""
        saved = state["config"]
        if isinstance(self.model, HJEPAModel):
            # Normalize snapshots predating the optional history and rollout
            # settings. Explicitly different settings must still be rejected.
            saved = type(self.model.config).from_dict(saved).to_dict()
        if (saved != self.model.config.to_dict() or state["settings"] != asdict(self.settings)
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
