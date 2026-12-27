"""Replicated causal training with token-exact accumulation and update-boundary resume.

The denominator is the number of supervised next tokens across *all*
microbatches and ranks. DDP averages gradients, so the local sum needs a
world-size factor before backward. See the discussion and PyTorch contract:
https://huggingface.co/blog/gradient_accumulation
https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F

from ..losses import linear_cross_entropy, router_load_balancing_loss
from ..optim import build_optimizer, warmup_cosine
from .recipe import TrainingRecipe, _configure_parameters, build_model
from .scales import get_scale


@dataclass(frozen=True)
class StepMetrics:
    """Global target counts, objective per target and norm before clipping."""

    step: int
    targets: int
    seen_targets: int
    loss: float
    grad_norm: float
    learning_rate: float


class _Objective(nn.Module):
    """Route each family's native hidden states through the same shifted objective."""

    def __init__(self, model, recipe):
        super().__init__()
        self.model = model
        self.recipe = recipe

    def forward(self, input_ids, labels, attention_mask, *, draft_scale=0.0, **inputs):
        total = self._loss(input_ids, labels, attention_mask, draft_scale=draft_scale, **inputs)
        if self.recipe.trainable_scope == "connector" and not total.requires_grad:
            # A text-only microbatch on one rank has no connector graph.
            # Keep its zero contribution inside DDP.forward so all ranks
            # participate in the same reduction, including unused parameters.
            first = next(p for p in self.model.parameters() if p.requires_grad)
            total = total + first.reshape(-1)[0] * 0
        return total

    def _loss(self, input_ids, labels, attention_mask, *, draft_scale, **inputs):
        recipe = self.recipe
        config = self.model.config
        if recipe.mtp_weight:
            # Use the family's aligned mRoPE phases and teacher token mask.
            # Recompose the terms here so the global draft count can differ
            # from the language count. Never add the model's default router
            # coefficient on top of the explicit recipe weight.
            result = self.model.training_loss(
                input_ids, labels=labels, attention_mask=attention_mask, mtp_weight=recipe.mtp_weight,
                output_router_logits=bool(recipe.router_aux_weight), token_chunk_size=recipe.token_chunk_size,
                vocab_chunk_size=recipe.vocab_chunk_size, **inputs,
            )
            main = result.language_loss
            if recipe.router_aux_weight:
                main = main + recipe.router_aux_weight * result.aux_loss
            return main * result.language_targets + result.draft_loss * (result.draft_targets * draft_scale)
        auxiliary = None
        # GPT-OSS attends strictly to earlier tokens. Pads are validated to
        # occur only at the right end and their targets are always ignored.
        if config.model_type == "coai_gpt_oss":
            if inputs:
                raise ValueError("GPT-OSS requires a text-only batch")
            hidden = self.model.model.run(input_ids, 0, None)
        elif config.model_type == "llama4":
            # The published hierarchy keeps the head under language_model.
            # Ask for hidden states to avoid projecting unsupervised tiles.
            hidden = self.model.forward_features(input_ids, attention_mask=attention_mask, **inputs).last_hidden_state
        elif recipe.router_aux_weight:
            output = self.model.model.inspect(
                input_ids, attention_mask=attention_mask, output_router_logits=True, **inputs,
            )
            hidden = output.last_hidden_state
            if config.model_type == "qwen3_5_moe":
                auxiliary = output.aux_loss
            else:
                auxiliary = router_load_balancing_loss(
                    output.router_logits, config.num_experts_per_tok, attention_mask,
                    token_chunk_size=recipe.token_chunk_size,
                )
        else:
            hidden = self.model.model(input_ids, attention_mask=attention_mask, **inputs)
        head = self.model.lm_head
        targets = labels[:, 1:]
        # Keep the vocabulary projection and normalizer in master precision.
        # Only the decoder uses autocast. Chunking bounds the score workspace.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden[:, :-1].to(head.weight.dtype)
            if recipe.loss == "tiled":
                loss = linear_cross_entropy(
                    hidden, head.weight, targets, head.bias, token_chunk_size=recipe.token_chunk_size,
                    vocab_chunk_size=recipe.vocab_chunk_size, reduction="sum",
                )
            else:
                logits = head(hidden)
                loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="sum")
            if auxiliary is not None:
                # Routing is a microbatch statistic. Scale its local mean by
                # the same supervision weight as the corresponding CE mean.
                loss = loss + recipe.router_aux_weight * auxiliary * targets.ne(-100).sum()
            return loss


class RecipeTrainer:
    """Drive local or torchrun training. One call to step performs one optimizer update.

    Set up the process group before construction for replicated DDP. Every
    rank must call step, save and restore in the same order. For large
    models, call recipe.plan() first. The default parameter budget catches
    accidental full-size allocation from a CLI typo.
    """

    def __init__(self, recipe: TrainingRecipe, *, device="cpu", model=None,
                 max_parameters: int = 50_000_000):
        self.recipe = recipe
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use cpu or cuda")
        if self.device.type == "cuda":
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.device = torch.device("cuda", index)
        self.distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.plan = recipe.plan(self.world_size)
        if type(max_parameters) is not int or self.plan.parameters > max_parameters:
            raise ValueError(f"{self.plan.parameters} parameters exceed max_parameters={max_parameters}")
        profile = get_scale(recipe.model)
        if isinstance(model, (str, Path)):
            from ..models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForImageTextToText

            normalized = profile.validate_config(model)
            factory = AutoModelForImageTextToText if profile.task == "image_text_to_text" else AutoModelForCausalLM
            # Preserve an explicitly selected legacy family when two
            # checkpoints share the same upstream model_type.
            model = factory._resolve(normalized).from_pretrained(model)
        if model is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(recipe.seed)
                model = build_model(profile)
        elif model.config.to_dict() != profile.config().to_dict():
            raise ValueError("Supplied model configuration differs from recipe")
        # Freeze before DDP and optimizer group construction. Keep the
        # decoder differentiable with respect to the projected visual inputs.
        # https://docs.pytorch.org/docs/stable/notes/autograd.html#setting-requires-grad
        counts = _configure_parameters(model, recipe.trainable_scope)
        if counts.total != self.plan.parameters:
            raise ValueError("Supplied parameters differ from planned model")
        self.plan = recipe._plan(self.world_size, counts)
        self.model = model.to(device=self.device, dtype=torch.float32).train()
        self._trainable = self._trainable_names()
        if recipe.activation_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.objective = _Objective(self.model, recipe)
        if self.world_size > 1:
            ids = [self.device.index] if self.device.type == "cuda" else None
            self.objective = nn.parallel.DistributedDataParallel(
                self.objective, device_ids=ids, find_unused_parameters=True,
            )
        self.optimizer = build_optimizer(self.model, recipe.optimizer, lr=recipe.learning_rate,
                                         weight_decay=recipe.weight_decay)
        self.schedule = warmup_cosine(self.optimizer, recipe.total_steps, recipe.warmup_steps, recipe.min_lr_ratio)
        self.completed = 0
        self.seen_targets = 0
        # Keep training randomness separate from external data augmentation.
        self.cpu_rng = torch.Generator(device="cpu").manual_seed(recipe.seed + self.rank).get_state()
        self.cuda_rng = None
        if self.device.type == "cuda":
            self.cuda_rng = torch.Generator(device=self.device).manual_seed(recipe.seed + self.rank).get_state()

    def _trainable_names(self):
        return tuple(name for name, p in self.model.named_parameters() if p.requires_grad)

    def _prepare(self, batch):
        if not isinstance(batch, Mapping) or not {"input_ids", "labels"} <= batch.keys():
            raise ValueError("Batch requires input_ids and aligned labels")
        if not all(isinstance(value, Tensor) for value in batch.values()):
            raise ValueError("Processor outputs must contain only tensors")
        ids = batch["input_ids"]
        labels = batch["labels"]
        if (ids.ndim != 2 or ids.shape != labels.shape or ids.dtype != torch.long or labels.dtype != torch.long
                or ids.size(0) != self.recipe.micro_batch_size or not 2 <= ids.size(1) <= self.recipe.sequence_length):
            raise ValueError("Expected aligned int64 [micro_batch_size, sequence] tensors")
        mask = batch.get("attention_mask", torch.ones_like(ids, dtype=torch.bool))
        if mask.shape != ids.shape or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Expected a binary attention mask matching input_ids")
        mask = mask.bool()
        if self.plan.model_type == "coai_gpt_oss" and (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("GPT-OSS requires right padding")
        vocab = self.model.config.vocab_size
        if (ids < 0).any() or (ids >= vocab).any():
            raise ValueError("Input ID outside vocabulary")
        labels = labels.clone()
        labels[:, 0] = -100
        labels[:, 1:].masked_fill_(~(mask[:, 1:] & mask[:, :-1]), -100)
        if ((labels != -100) & ((labels < 0) | (labels >= vocab))).any():
            raise ValueError("Target outside vocabulary")
        if self.plan.task == "image_text_to_text":
            # A packed visual slot is conditioning, never a generated word.
            media = getattr(self.model.config, "media_ids", ())
            for symbol in (*media, getattr(self.model.config, "image_token_id", None)):
                if symbol is not None:
                    labels.masked_fill_(ids == symbol, -100)
        visual_target = False
        if self.recipe.trainable_scope == "connector":
            # At least one supervised token in the global update must
            # attend to the output of a live connector in its own row.
            visual = torch.zeros_like(mask)
            for key, field in (("pixel_values", "image_token_id"), ("pixel_values_videos", "video_token_id")):
                symbol = getattr(self.model.config, field, None)
                if symbol is None:
                    continue
                slots = (ids == symbol) & mask
                if slots.any() and (key not in batch or not batch[key].numel()):
                    raise ValueError(f"Connector training requires {key} for visual tokens")
                visual |= slots
            visual_target = bool(((visual.cumsum(1) > 0) & labels.ne(-100)).any())
        draft_count = 0
        if self.recipe.mtp_weight:
            # The family masks visual and padded teachers. A supervised t+2
            # target needs context at t and a textual teacher at t+1. The
            # teacher may itself be a prompt token with no loss.
            valid, text, targets = self.model._targets(ids, labels, mask)
            draft_count = int((valid[:, :-2] & text[:, 1:-1] & targets[:, 2:].ne(-100)).sum())
        return dict(batch, labels=labels, attention_mask=mask), int(labels.ne(-100).sum()), draft_count, visual_target

    def _global_sum(self, scalar):
        if self.world_size > 1:
            dist.all_reduce(scalar, op=dist.ReduceOp.SUM)
        return scalar

    def step(self, batches: Sequence[Mapping[str, Tensor]]) -> StepMetrics:
        """Accumulate without averaging batch means. Reject invalid input before backward."""
        if self.completed >= self.recipe.total_steps:
            raise RuntimeError("Training schedule exhausted")
        failure = None
        try:
            if self._trainable_names() != self._trainable:
                raise ValueError("Trainable parameters changed after optimizer construction")
            if len(batches) != self.recipe.accumulation_steps:
                raise ValueError("Expected exactly accumulation_steps microbatches")
            prepared = [self._prepare(batch) for batch in batches]
        except (TypeError, ValueError, RuntimeError) as exc:
            failure = exc
            prepared = []
        totals = self._global_sum(torch.tensor(
            [sum(row[1] for row in prepared), int(failure is not None), sum(row[2] for row in prepared),
             int(any(row[3] for row in prepared))],
            device=self.device, dtype=torch.long,
        ))
        if totals[1].item():
            raise ValueError(str(failure) if failure else "Invalid batch on a peer rank") from failure
        targets = int(totals[0])
        if not targets:
            raise ValueError("No supervised next tokens across the whole update")
        if self.recipe.trainable_scope == "connector" and not totals[3].item():
            raise ValueError("Connector training needs a supervised token after visual input in the same row")
        # Backward divides by global main targets below. Convert draft sums
        # to the same denominator before the DDP average across all ranks.
        drafts = int(totals[2])
        draft_scale = self.recipe.mtp_weight * targets / drafts if drafts else 0.0
        devices = [self.device.index] if self.device.type == "cuda" else []
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, self.device)
            for i, (batch, _, _, _) in enumerate(prepared):
                # For sparse experts, a parameter may only be used by an
                # earlier microbatch. Synchronize each backward in that case.
                defer_sync = self.world_size > 1 and i + 1 < len(prepared) and self.plan.model_type in {"llama", "qwen3"}
                with self.objective.no_sync() if defer_sync else nullcontext():
                    inputs = {key: value.to(self.device) for key, value in batch.items()}
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.recipe.precision == "bf16"):
                        total = self.objective(**inputs, draft_scale=draft_scale)
                    loss_sum.add_(total.detach())
                    (total * (self.world_size / targets)).backward()
            next_cpu = torch.get_rng_state()
            next_cuda = torch.cuda.get_rng_state(self.device) if self.cuda_rng is not None else None
        mean = self._global_sum(loss_sum) / targets
        if not torch.isfinite(mean):
            raise FloatingPointError("Non-finite training objective")
        active = (p for p in self.model.parameters() if p.requires_grad)
        norm = nn.utils.clip_grad_norm_(active, self.recipe.max_grad_norm, error_if_nonfinite=True)
        current_lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.schedule.step()
        self.completed += 1
        self.seen_targets += targets
        self.cpu_rng, self.cuda_rng = next_cpu, next_cuda
        return StepMetrics(self.completed, targets, self.seen_targets, mean.item(), norm.item(), current_lr)

    def save(self, path: str | Path, *, data_id: str = ""):
        """Atomically replace a checkpoint only after every rank has contributed RNG state.

        The dataset itself stays outside the archive. A stable data_id lets a
        caller reject resumes against a changed source or sampling order.
        """
        state = (self.cpu_rng, self.cuda_rng)
        generators = [state]
        if self.world_size > 1:
            generators = [None] * self.world_size
            dist.all_gather_object(generators, state)
        error = None
        if self.rank == 0:
            target = Path(path)
            temp = None
            try:
                if self._trainable_names() != self._trainable:
                    raise ValueError("Trainable parameters changed after optimizer construction")
                target.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    torch.save({
                        "format": 1, "recipe": asdict(self.recipe), "config": self.model.config.to_dict(),
                        "device_type": self.device.type, "data_id": data_id, "generators": generators,
                        "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                        "trainable": self._trainable,
                        "schedule": self.schedule.state_dict(), "completed": self.completed,
                        "seen_targets": self.seen_targets,
                    }, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, target)
            except Exception as exc:
                error = exc
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        failed = self._global_sum(torch.tensor(int(error is not None), device=self.device))
        if failed.item():
            raise RuntimeError("Rank zero could not publish the checkpoint") from error

    def restore(self, path: str | Path, *, data_id: str = ""):
        """Restore model, optimizer, schedule, rank-local RNG and dataset cursor."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        # Older format-1 checkpoints used the caller's requires_grad flags.
        # Keep their exact name list authoritative even for manual freezes.
        previous = dict(saved.get("recipe", {}))
        previous.setdefault("mtp_weight", 0.0)
        previous.setdefault("trainable_scope", "all")
        geometry = saved.get("config", {})
        if self.plan.model_type == "smolvlm" and isinstance(geometry.get("vision_config"), dict):
            geometry["vision_config"].setdefault("position_bucket_policy", "legacy")
        if (saved.get("format") != 1 or previous != asdict(self.recipe)
                or geometry != self.model.config.to_dict()
                or saved["device_type"] != self.device.type or saved["data_id"] != data_id
                or saved.get("trainable") != self._trainable or self._trainable_names() != self._trainable
                or len(saved["generators"]) != self.world_size):
            raise ValueError("Checkpoint recipe, model, device type, world size or dataset mismatch")
        if not 0 <= saved["completed"] <= self.recipe.total_steps or saved["seen_targets"] < 0:
            raise ValueError("Invalid checkpoint cursor")
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.schedule.load_state_dict(saved["schedule"])
        self.completed = saved["completed"]
        self.seen_targets = saved["seen_targets"]
        self.cpu_rng, self.cuda_rng = saved["generators"][self.rank]
        self.optimizer.zero_grad(set_to_none=True)
