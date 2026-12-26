"""Model-aware optimizer construction with one group per update policy."""

from collections.abc import Mapping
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


def _resolve_module_rates(model, module_lrs):
    """Index explicit rates by parameter identity, including tied aliases.

    A more specific nested module overrides its parent. An unspecified
    alias inherits the explicit policy of the same tensor. Two different
    explicit policies for one tensor are an error before any state exists.
    """
    if not isinstance(module_lrs, Mapping):
        raise TypeError("module_lrs must map exact module paths to absolute learning rates")
    available = {key for key, _ in model.named_modules(remove_duplicate=False)}
    for name, rate in module_lrs.items():
        if not isinstance(name, str) or not name or name not in available:
            raise ValueError(f"Unknown module path {name!r}")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid learning rate for module {name!r}")

    result = {}
    matched = set()
    for name, param in model.named_parameters(remove_duplicate=False):
        if not param.requires_grad:
            continue
        path = name.rpartition(".")[0]
        while path:
            if path in module_lrs:
                rate = float(module_lrs[path])
                if param in result and result[param] != rate:
                    raise ValueError(f"Conflicting rates for shared parameter {name}")
                result[param] = rate
                matched.add(path)
                break
            path = path.rpartition(".")[0]
    if unused := set(module_lrs) - matched:
        raise ValueError(f"No trainable parameters left for policies on {sorted(unused)}")
    return result


def build_optimizer(
    model: nn.Module,
    name: str = "adamw",
    *,
    lr: float = 3e-4,
    matrix_lr: float = 0.02,
    weight_decay: float = 0.1,
    module_lrs: Mapping[str, float] | None = None,
    legacy_matrix_heads: bool = False,
    **options,
) -> Optimizer:
    """Group each trainable tensor once, even when embeddings and logits are tied.

    Matrix updates target hidden linear layers. Embeddings, the final output
    projection and non-matrix parameters receive AdamW in hybrid Muon mode.
    Biases and normalization vectors are exempt from weight decay.

    Pass module_lrs to set absolute learning rates for selected subtrees,
    e.g. {"model.visual": 1e-5, "model.visual.merger": 2e-4}. A policy
    overrides lr and matrix_lr but preserves the algorithm and decay policy.
    Freeze parameters with requires_grad_(False) before constructing groups.
    Set legacy_matrix_heads only to resume older Muon checkpoints whose
    untied lm_head was optimized as a matrix. Preserve the original order.
    See https://pytorch.org/docs/stable/optim.html#per-parameter-options
    """
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {name}")
    if not all(math.isfinite(x) and x >= 0 for x in (lr, matrix_lr, weight_decay)):
        raise ValueError("Learning rates and weight decay must be nonnegative")
    rates = _resolve_module_rates(model, module_lrs) if module_lrs is not None else {}
    matrices = set()
    if name in ("muon", "normuon"):
        matrices = {module.weight for module in model.modules() if isinstance(module, nn.Linear)}
        matrices.difference_update(
            module.weight for module in model.modules() if isinstance(module, nn.Embedding)
        )
        # Hugging Face style decoders expose lm_head. CoAI also supports
        # output and get_output_embeddings(). Untied heads must not enter
        # Newton-Schulz iterations merely because they are linear maps.
        names = ("output",) if legacy_matrix_heads else ("output", "lm_head")
        heads = [getattr(model, attr, None) for attr in names]
        getter = getattr(model, "get_output_embeddings", None)
        if not legacy_matrix_heads and callable(getter):
            heads.append(getter())
        for head in heads:
            if isinstance(head, nn.Linear):
                matrices.discard(head.weight)
    groups = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        matrix = name in ("muon", "normuon") and parameter in matrices
        decay = weight_decay if parameter.ndim >= 2 else 0.0
        rate = rates.get(parameter, matrix_lr if matrix else lr)
        groups.setdefault((matrix, decay, rate), []).append(parameter)
    if not groups:
        raise ValueError("Model has no trainable parameters")
    parameters = [
        dict(params=members, matrix=matrix, lr=rate, weight_decay=decay)
        for (matrix, decay, rate), members in groups.items()
    ]
    optimizer = OPTIMIZERS[name]
    return optimizer(parameters, lr=lr, weight_decay=weight_decay, **options)
