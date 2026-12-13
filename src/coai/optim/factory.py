"""Model-aware optimizer construction with one group per update policy."""

import math

from torch import nn
from torch.optim import Optimizer

from .adaptive.belief import AdaBelief, Yogi
from .adaptive.lamb import LAMB
from .matrix.shampoo import Shampoo
from .adaptive import Adadelta, Adafactor, Adagrad, Adam, Adamax, AdamW, NAdam, RAdam, RMSprop
from .matrix import Muon
from .matrix.normuon import NorMuon
from .adaptive.cautious import CautiousAdamW
from .momentum import SGD
from .sign import Lion


OPTIMIZERS = {
    "normuon": NorMuon,
    "cautious_adamw": CautiousAdamW,
    "adabelief": AdaBelief,
    "lamb": LAMB,
    "shampoo": Shampoo,
    "yogi": Yogi,
    "adadelta": Adadelta,
    "adafactor": Adafactor,
    "adagrad": Adagrad,
    "adam": Adam,
    "adamax": Adamax,
    "adamw": AdamW,
    "nadam": NAdam,
    "radam": RAdam,
    "rmsprop": RMSprop,
    "sgd": SGD,
    "lion": Lion,
    "muon": Muon,
}


def build_optimizer(
    model: nn.Module,
    name: str = "adamw",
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
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {name}")
    if not all(math.isfinite(x) and x >= 0 for x in (lr, matrix_lr, weight_decay)):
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
        matrix = name in ("muon", "normuon") and parameter in matrices
        decay = weight_decay if parameter.ndim >= 2 else 0.0
        groups.setdefault((matrix, decay), []).append(parameter)
    if not groups:
        raise ValueError("Model has no trainable parameters")
    parameters = [
        dict(params=members, matrix=matrix, lr=matrix_lr if matrix else lr, weight_decay=decay)
        for (matrix, decay), members in groups.items()
    ]
    optimizer = OPTIMIZERS[name]
    return optimizer(parameters, lr=lr, weight_decay=weight_decay, **options)
