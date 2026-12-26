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


@dataclass(frozen=True)
class TrainingRecipe:
    """Combine an exact architecture with an update schedule and loss policy.

    The global batch size is micro_batch_size * accumulation_steps * world_size.
    Sequence length includes the first token. Labels have the same shape as
    input IDs and the objective shifts them exactly once. Right padding never
    contributes to the loss. A zero prompt loss is implemented by -100 labels.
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
        config = get_scale(self.model).config()
        if self.router_aux_weight and config.model_type not in ("qwen3_moe", "qwen3_5_moe"):
            raise ValueError("The softmax balancing objective requires a supported MoE router")
        if self.mtp_weight and (
            config.model_type != "qwen3_5_moe" or not config.mtp_num_hidden_layers or self.loss != "tiled"
        ):
            raise ValueError("MTP requires a Qwen3.5 MoE draft head and tiled loss")
        text = getattr(config, "text_config", config)
        if not 2 <= self.sequence_length <= text.max_position_embeddings:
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
        profile = get_scale(self.model)
        count, tensors, checkpointable = _measure(self.model)
        if self.activation_checkpointing and not checkpointable:
            raise ValueError(f"{self.model} has no native gradient checkpointing switch")
        batch = self.micro_batch_size * self.accumulation_steps * world_size
        # The runner keeps FP32 master parameters and uses autocast for BF16.
        # Count one gradient plus two Adam moments or one Lion momentum tensor.
        states = count * (8 if self.optimizer == "adamw" else 4)
        return TrainingPlan(self.model, profile.model_type, profile.task, profile.source, count, tensors,
                            world_size, batch, batch * (self.sequence_length - 1),
                            count * 4, states, count * 8 + states)


@dataclass(frozen=True)
class TrainingPlan:
    """Logical sizes for replicated training, excluding buffers, activations and workspaces."""

    model: str
    model_type: str
    task: str
    source: str | None
    parameters: int
    parameter_tensors: int
    world_size: int
    global_batch_size: int
    max_targets_per_update: int
    weight_bytes_per_rank: int
    optimizer_bytes_per_rank: int
    parameter_gradient_optimizer_bytes_per_rank: int


def build_model(profile: ModelScale):
    """Select the same Auto factory for shape checks and real training."""
    factory = AutoModelForImageTextToText if profile.task == "image_text_to_text" else AutoModelForCausalLM
    return factory.from_config(profile.config())


@lru_cache(maxsize=128)
def _measure(name: str) -> tuple[int, int, bool]:
    # Cache only integers. Retaining a meta module can pin tens of thousands
    # of Python objects for a large expert model. PyTorch deduplicates tied
    # Parameter objects in parameters(), including shared loop visits.
    with torch.device("meta"):
        model = build_model(get_scale(name))
    total = tensors = 0
    for parameter in model.parameters():
        if not parameter.is_meta:
            raise RuntimeError("A model parameter bypassed the meta device")
        total += parameter.numel()
        tensors += 1
    return total, tensors, callable(getattr(model, "gradient_checkpointing_enable", None))
