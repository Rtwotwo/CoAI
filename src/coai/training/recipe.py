"""Serializable training policies, independent of the decoder's published dimensions.

A recipe describes a CoAI run, not the data or schedule used by a model vendor.
Configuration and execution are kept separate as in TorchTitan and torchtune.
https://github.com/pytorch/torchtitan/tree/main/torchtitan
https://github.com/pytorch/torchtune/tree/main/recipes
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import torch

from ..models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForImageTextToText
from .scales import ModelScale, get_scale


# Projection-only feature alignment follows stage 1 of Visual Instruction Tuning.
# https://arxiv.org/html/2304.08485v2
# Select actual submodules. The LLaVA-NeXT newline is a separate parameter,
# and the Qwen3.5 merger lives inside the otherwise frozen visual encoder.
# https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
# https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
# https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
_CONNECTORS = {
    "llava": "model.multi_modal_projector",
    "llava_next": "model.multi_modal_projector",
    "llava_next_video": "model.multi_modal_projector",
    "llama4": "multi_modal_projector",
    "internvl": "model.multi_modal_projector",
    "mistral3": "model.multi_modal_projector",
    "ministral3_vl": "model.multi_modal_projector",
    "smolvlm": "model.connector",
    "qwen3_5_moe": "model.visual.merger",
}


@dataclass(frozen=True)
class _ParameterCounts:
    total: int
    tensors: int
    trainable: int
    trainable_tensors: int


def _configure_parameters(model, scope: str, *, meta: bool = False) -> _ParameterCounts:
    """Restrict the existing trainable set by parameter identity on meta or a live model."""
    allowed = None
    if scope == "connector":
        path = _CONNECTORS[model.config.model_type]
        try:
            allowed = set(model.get_submodule(path).parameters())
        except AttributeError as exc:
            raise ValueError(f"Missing visual connector {path}") from exc
        if not any(p.requires_grad for p in allowed):
            raise ValueError(f"No trainable parameters in visual connector {path}")

    # parameters() counts shared embeddings and repeated layers only once.
    total = tensors = trainable = trainable_tensors = 0
    for p in model.parameters():
        if meta and not p.is_meta:
            raise RuntimeError("A model parameter bypassed the meta device")
        total += p.numel()
        tensors += 1
        if allowed is not None and p not in allowed:
            p.requires_grad_(False)
            p.grad = None
        if p.requires_grad:
            trainable += p.numel()
            trainable_tensors += 1
    if not trainable:
        raise ValueError("At least one trainable parameter is required")
    return _ParameterCounts(total, tensors, trainable, trainable_tensors)


@dataclass(frozen=True)
class TrainingRecipe:
    """Combine an exact architecture with an update schedule and loss policy.

    The global batch size is micro_batch_size * accumulation_steps * world_size.
    Sequence length includes the first token. Labels have the same shape as
    input IDs and the objective shifts them exactly once. Padding never
    contributes to the loss. A zero prompt loss is implemented by -100 labels.
    trainable_scope selects all currently trainable parameters or only those
    in the visual connector. Both policies respect explicit manual freezes.
    """

    model: str
    sequence_length: int = 128
    micro_batch_size: int = 1
    accumulation_steps: int = 1
    total_steps: int = 10
    warmup_steps: int = 1
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    optimizer: str = "adamw"
    precision: str = "fp32"
    loss: str = "tiled"
    router_aux_weight: float = 0.0
    vocab_chunk_size: int = 4096
    token_chunk_size: int = 256
    activation_checkpointing: bool = False
    seed: int = 17
    mtp_weight: float = 0.0
    trainable_scope: str = "all"

    def __post_init__(self):
        for name in ("sequence_length", "micro_batch_size", "accumulation_steps", "total_steps",
                     "vocab_chunk_size", "token_chunk_size"):
            x = getattr(self, name)
            if type(x) is not int or x < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError("Expected a nonnegative 32-bit seed")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("warmup_steps must be in [0, total_steps)")
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be a boolean")
        for name in ("learning_rate", "min_lr_ratio", "weight_decay", "max_grad_norm", "router_aux_weight",
                     "mtp_weight"):
            x = getattr(self, name)
            if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
                raise ValueError(f"Expected a finite nonnegative {name}")
        if not self.learning_rate or not self.max_grad_norm or self.min_lr_ratio > 1:
            raise ValueError("Invalid learning rate, decay floor or gradient clipping threshold")
        if self.precision not in ("fp32", "bf16") or self.optimizer not in ("adamw", "lion"):
            raise ValueError("Choose fp32 or bf16 and either adamw or lion")
        if self.loss not in ("tiled", "dense"):
            raise ValueError("Choose dense or tiled cross entropy")
        if not isinstance(self.model, str):
            raise ValueError("Expected a registered size name")
        profile = get_scale(self.model)
        if type(self.trainable_scope) is not str or self.trainable_scope not in ("all", "connector"):
            raise ValueError("Choose trainable_scope 'all' or 'connector'")
        if self.trainable_scope == "connector" and (
            profile.task != "image_text_to_text" or profile.model_type not in _CONNECTORS
        ):
            raise ValueError(f"Connector training requires a supported visual model, got {self.model}")
        config = profile.config()
        if self.router_aux_weight and config.model_type not in ("qwen3_moe", "qwen3_5_moe"):
            raise ValueError("The softmax balancing objective requires a supported MoE router")
        if self.mtp_weight and (
            config.model_type != "qwen3_5_moe" or not config.mtp_num_hidden_layers or self.loss != "tiled"
        ):
            raise ValueError("MTP requires a Qwen3.5 MoE draft head and tiled loss")
        text = getattr(config, "text_config", config)
        capacity = getattr(config, "recipe_context_length", text.max_position_embeddings)
        if not 2 <= self.sequence_length <= capacity:
            raise ValueError("Sequence length is outside the configured context window")

    def save(self, path: str | Path):
        """Write one explicit, reviewable JSON document."""
        Path(path).write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf8")

    @classmethod
    def load(cls, path: str | Path):
        """Reject misspelled fields instead of silently falling back to defaults."""
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError("A recipe must be a JSON object")
        return cls(**value)

    def plan(self, world_size: int = 1) -> "TrainingPlan":
        """Resolve the actual native model on meta, without a CPU or GPU allocation of weights."""
        if type(world_size) is not int or world_size < 1:
            raise ValueError("world_size must be positive")
        counts, checkpointable = _measure(self.model, self.trainable_scope)
        if self.activation_checkpointing and not checkpointable:
            raise ValueError(f"{self.model} has no native gradient checkpointing switch")
        return self._plan(world_size, counts)

    def _plan(self, world_size: int, counts: _ParameterCounts) -> "TrainingPlan":
        """Use the same byte accounting for factory defaults and manually frozen models."""
        profile = get_scale(self.model)
        batch = self.micro_batch_size * self.accumulation_steps * world_size
        # The runner keeps FP32 master parameters and uses autocast for BF16.
        # Count one gradient plus two Adam moments or one Lion momentum tensor.
        weights = counts.total * 4
        gradients = counts.trainable * 4
        states = counts.trainable * (8 if self.optimizer == "adamw" else 4)
        return TrainingPlan(
            model=self.model, model_type=profile.model_type, task=profile.task, source=profile.source,
            parameters=counts.total, parameter_tensors=counts.tensors, trainable_scope=self.trainable_scope,
            trainable_parameters=counts.trainable, trainable_parameter_tensors=counts.trainable_tensors,
            world_size=world_size, global_batch_size=batch, max_targets_per_update=batch * (self.sequence_length - 1),
            weight_bytes_per_rank=weights, gradient_bytes_per_rank=gradients, optimizer_bytes_per_rank=states,
            parameter_gradient_optimizer_bytes_per_rank=weights + gradients + states,
        )


@dataclass(frozen=True)
class TrainingPlan:
    """Logical sizes for replicated training, excluding buffers, activations and workspaces."""

    model: str
    model_type: str
    task: str
    source: str | None
    parameters: int
    parameter_tensors: int
    trainable_scope: str
    trainable_parameters: int
    trainable_parameter_tensors: int
    world_size: int
    global_batch_size: int
    max_targets_per_update: int
    weight_bytes_per_rank: int
    gradient_bytes_per_rank: int
    optimizer_bytes_per_rank: int
    parameter_gradient_optimizer_bytes_per_rank: int


def build_model(profile: ModelScale):
    """Select the same Auto factory for shape checks and real training."""
    factory = AutoModelForImageTextToText if profile.task == "image_text_to_text" else AutoModelForCausalLM
    return factory.from_config(profile.config())


@lru_cache(maxsize=128)
def _measure(name: str, scope: str) -> tuple[_ParameterCounts, bool]:
    # Cache only counts and capabilities. Never retain a large meta graph.
    with torch.device("meta"):
        model = build_model(get_scale(name))
    counts = _configure_parameters(model, scope, meta=True)
    return counts, callable(getattr(model, "gradient_checkpointing_enable", None))
