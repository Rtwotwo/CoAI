"""Measure top-k balancing loss and gradients on identical FP32 score matrices.

The dense candidate materializes the historical [rows, slots, experts] mask.
The eager candidate reduces each layer with ordinary softmax autograd. The
compact candidate pools rows and the tiled candidate recomputes softmax
in backward. All four reduce across layers on a single device.

References
----------
https://arxiv.org/abs/2101.03961
https://github.com/huggingface/transformers/blob/cf82933a315976907510084fbd937499f5341c7a/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ...losses import router_load_balancing_loss
from .training_benchmark import fastest_eligible, measure_training_loss


_MIB = 1 << 20


@dataclass(frozen=True)
class RouterBenchmarkConfig:
    """One token count per layer. Padding rows are part of the resident input.

    dense_limit_mib limits the estimated integer one-hot allocation alone.
    Set it to zero to omit the dense baseline. budget_mib filters measured
    CUDA candidates by extra allocated bytes, excluding resident scores.
    """

    layers: int = 4
    tokens: int = 256
    experts: int = 64
    top_k: int = 4
    padding: int = 0
    device: str = "cpu"
    warmup: int = 1
    repeats: int = 5
    seed: int = 73
    dense_limit_mib: float = 512
    budget_mib: float | None = None

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (
            self.layers, self.tokens, self.experts, self.top_k, self.repeats,
        )):
            raise ValueError("Use positive integer dimensions and repetitions")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Use a nonnegative warmup count")
        if type(self.padding) is not int or not 0 <= self.padding < self.tokens:
            raise ValueError("Each layer needs at least one valid token")
        if self.top_k > self.experts:
            raise ValueError("top_k exceeds the number of experts")
        if not 0 <= self.dense_limit_mib < math.inf:
            raise ValueError("The dense limit must be finite and nonnegative")
        kind = torch.device(self.device).type
        if kind not in ("cpu", "cuda"):
            raise ValueError("Choose a CPU or CUDA device")
        if self.budget_mib is not None and (kind != "cuda" or not 0 < self.budget_mib < math.inf):
            raise ValueError("A positive finite peak budget requires CUDA")

    @property
    def budget_bytes(self):
        return None if self.budget_mib is None else int(self.budget_mib * _MIB)

    @property
    def valid_rows(self):
        return self.layers * (self.tokens - self.padding)


def _dense(scores, config, mask):
    """Reproduce the former CoAI implementation for measured comparisons."""
    joined = torch.cat(scores)
    if mask is not None:
        joined = joined[mask.repeat(config.layers)]
    probs = joined.softmax(-1)
    ids = probs.topk(config.top_k, -1).indices
    slots = F.one_hot(ids, config.experts).float().mean(0)
    return (slots * probs.mean(0)).sum() * config.experts


def _eager(scores, config, mask):
    """Layerwise baseline with native softmax backward and a compact histogram."""
    counts = scores[0].new_zeros(config.experts, dtype=torch.long)
    mass = scores[0].new_zeros(config.experts)
    for layer in scores:
        p = layer.softmax(-1)
        ids = p.topk(config.top_k, -1).indices
        if mask is not None:
            p = p * mask[:, None]
            values = mask.long().repeat_interleave(config.top_k)
        else:
            values = counts.new_ones(1).expand(ids.numel())
        counts.scatter_add_(0, ids.flatten(), values)
        mass = mass + p.sum(0)
    return config.experts * ((counts.float() / config.valid_rows) * (mass / config.valid_rows)).sum()


def _reference(inputs, config):
    """Build an independent FP64 CPU oracle, one layer graph at a time.

    Top-k of scores equals top-k of exact softmax probabilities. Use raw
    scores and bincount here, then differentiate the fixed global load
    against each layer with native autograd. FP32 ties can change a discrete
    decision. Such differences must remain visible in the comparison.
    """
    end = config.tokens - config.padding
    population = torch.zeros(config.experts, dtype=torch.float64, device="cpu")
    for scores in inputs:
        ids = scores[:end].double().topk(config.top_k, -1).indices
        population += torch.bincount(ids.flatten(), minlength=config.experts)
    scale = config.experts * population / config.valid_rows ** 2
    gradients, terms = [], []
    for scores in inputs:
        x = scores.double().requires_grad_()
        contribution = torch.dot(x[:end].softmax(-1).sum(0), scale)
        gradients.append(torch.autograd.grad(contribution, x)[0].float())
        terms.append(contribution.item())
    return math.fsum(terms), gradients


def _checks(value, gradients, reference):
    target, expected = reference
    if not value.isfinite() or any(g is None for g in gradients):
        return False, {"nonfinite_or_missing": True}
    error = abs(value.item() - target)
    loss_limit = 1e-5 * abs(target) + 1e-8
    absolute, relative = 0.0, 0.0
    for grad, ref in zip(gradients, expected, strict=True):
        diff = (grad.detach().cpu() - ref).abs().max().item()
        if not math.isfinite(diff):
            return False, {"nonfinite_or_missing": True}
        absolute = max(absolute, diff)
        # Scale by each layer's full gradient, including any padded zeros.
        relative = max(relative, diff / (2e-4 * ref.abs().max().item() + 1e-11))
    return error <= loss_limit and relative <= 1, {
        "loss_abs_error": error, "loss_limit": loss_limit,
        "max_grad_abs_error": absolute, "worst_grad_error_over_limit": relative,
    }


@torch.enable_grad()
def benchmark_router(config: RouterBenchmarkConfig, tiles=None) -> dict:
    """Compare full loss and input-gradient costs without mutating global RNG state."""
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    sizes = []
    for size in ([128, 4096] if tiles is None else tiles):
        if type(size) is not int or size <= 0:
            raise ValueError("Tile sizes must be positive integers")
        size = min(size, config.tokens)
        if size not in sizes:
            sizes.append(size)
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    # A fixed preference for early experts exercises genuinely uneven loads.
    bias = torch.linspace(0.5, -0.5, config.experts, device="cpu", dtype=torch.float32)
    inputs = [torch.randn(config.tokens, config.experts, device="cpu", dtype=torch.float32,
                          generator=rng).add_(bias) for _ in range(config.layers)]
    reference = _reference(inputs, config)
    scores = [x.to(device).requires_grad_() for x in inputs]
    mask = None
    if config.padding:
        mask = torch.arange(config.tokens, device=device) < config.tokens - config.padding
    estimated = config.valid_rows * config.top_k * config.experts * 8

    def check(value, grads):
        return _checks(value, grads, reference)

    candidates = [("one_hot", None), ("layerwise", None), ("compact", None)]
    candidates.extend(("recompute", size) for size in sizes)
    results = []
    with torch.autocast(device_type=device.type, enabled=False):
        for method, tile in candidates:
            row = dict(method=method, tile=tile, eligible=False)
            results.append(row)
            if method == "one_hot" and estimated > config.dense_limit_mib * _MIB:
                row.update(status="skipped", reason="int64 one-hot tensor exceeds dense limit")
                continue

            def objective(method=method, tile=tile):
                if method == "one_hot":
                    return _dense(scores, config, mask)
                if method == "layerwise":
                    return _eager(scores, config, mask)
                return router_load_balancing_loss(scores, config.top_k, mask, token_chunk_size=tile)

            try:
                row.update(measure_training_loss(config, scores, objective, check, tokens=config.valid_rows))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                row.update(status="out_of_memory")
            finally:
                for x in scores:
                    x.grad = None

    return {
        "benchmark": "router_load_balancing_fp32",
        "settings": asdict(config),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(),
        "valid_layer_rows": config.valid_rows,
        "score_bytes": config.tokens * config.layers * config.experts * 4,
        "dense_one_hot_bytes": estimated, "reference_loss": reference[0],
        "results": results, "recommendation": fastest_eligible(results),
    }


def main(argv=None):
    """Print all trials in JSON and fail when correctness or budget checks fail."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench router")
    parser.add_argument("--device", default="cpu")
    for key in ("layers", "tokens", "experts", "top_k", "padding", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(RouterBenchmarkConfig, key))
    parser.add_argument("--tile", type=int, action="append", help="Repeat to compare multiple row tile sizes")
    parser.add_argument("--dense-limit-mib", type=float, default=RouterBenchmarkConfig.dense_limit_mib,
                        help="Skip one-hot above this allocation size. Zero always skips it.")
    parser.add_argument("--budget-mib", type=float, help="Filter by measured extra CUDA allocation")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    output, sizes = args.pop("output"), args.pop("tile")
    if output and output.exists():
        parser.error("Choose a new output file")
    try:
        report = benchmark_router(RouterBenchmarkConfig(**args), sizes)
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if output:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(report["recommendation"] is None or any(r["status"] == "mismatch" for r in report["results"]))
