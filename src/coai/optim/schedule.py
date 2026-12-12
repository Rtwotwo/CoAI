"""Parameter partitioning and update-indexed learning-rate schedules."""

import math
from typing import Literal

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .adafactor import Adafactor
from .algorithms import AdamW, Lion, Muon


def build_optimizer(
    model: nn.Module,
    name: Literal["adamw", "adafactor", "lion", "muon"] = "adamw",
    *,
    lr: float = 3e-4,
    matrix_lr: float = 0.02,
    weight_decay: float = 0.1,
    **options,
) -> Optimizer:
    """Group each trainable tensor once, even when embeddings and logits are tied.

    Matrix updates target hidden linear layers. Embeddings, the final output
    projection and non-matrix parameters receive AdamW in hybrid Muon mode.
    Biases and normalization vectors are exempt from weight decay.
    """
    if name not in ("adamw", "adafactor", "lion", "muon"):
        raise ValueError(f"Unknown optimizer: {name}")
    if min(lr, matrix_lr, weight_decay) < 0:
        raise ValueError("Learning rates and weight decay must be nonnegative")
    matrices = {module.weight for module in model.modules() if isinstance(module, nn.Linear)}
    matrices.difference_update(
        module.weight for module in model.modules() if isinstance(module, nn.Embedding)
    )
    head = getattr(model, "output", None)
    if isinstance(head, nn.Linear):
        matrices.discard(head.weight)
    groups = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        matrix = name == "muon" and parameter in matrices
        decay = weight_decay if parameter.ndim >= 2 else 0.0
        groups.setdefault((matrix, decay), []).append(parameter)
    if not groups:
        raise ValueError("Model has no trainable parameters")
    parameters = [
        dict(params=members, matrix=matrix, lr=matrix_lr if matrix else lr, weight_decay=decay)
        for (matrix, decay), members in groups.items()
    ]
    optimizer = {"adamw": AdamW, "adafactor": Adafactor, "lion": Lion, "muon": Muon}[name]
    return optimizer(parameters, lr=lr, weight_decay=weight_decay, **options)


def warmup_cosine(
    optimizer: Optimizer, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0,
) -> LambdaLR:
    """Schedule update zero through total_steps - 1; call step after each update.

    Linear warmup starts at 1 / warmup_steps. Cosine decay reaches min_ratio
    at the final scheduled update and remains there on subsequent calls.
    """
    if not 0 <= warmup_steps < total_steps or not 0 <= min_ratio <= 1:
        raise ValueError("Invalid warmup length or minimum ratio")

    def multiplier(index: int) -> float:
        if index < warmup_steps:
            return (index + 1) / warmup_steps
        peak = max(0, warmup_steps - 1)
        progress = min(1.0, (index - peak) / max(1, total_steps - 1 - peak))
        return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, multiplier)
