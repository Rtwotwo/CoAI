"""Choose a language-head loss using measured training time and allocation peaks.

This harness measures an FP32 linear layer without bias, followed by mean
cross entropy. Gradients for both the features and the projection are part of
the measurement. The independent CPU oracle processes row batches so that
a memory-constrained GPU never has to hold a dense reference result.

See https://arxiv.org/abs/2411.09009 for the memory cost of vocabulary
projections and https://pytorch.org/docs/stable/notes/cuda.html for allocator
and asynchronous execution semantics.
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from ..losses import linear_cross_entropy


_MIB = 1 << 20


@dataclass(frozen=True)
class LossBenchmarkConfig:
    """Synthetic shape and measurement policy for a single device.

    The budget refers to extra allocated bytes above resident input tensors.
    It is a selection constraint. A trial may exceed the requested value.
    CPU execution reports latency and correctness only.
    """

    tokens: int = 256
    vocab: int = 8192
    width: int = 128
    device: str = "cpu"
    budget_mib: float | None = None
    repeats: int = 5
    warmup: int = 1
    seed: int = 23
    include_dense: bool = False

    def __post_init__(self):
        counts = (self.tokens, self.vocab, self.width, self.repeats)
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Use positive integral dimensions and repetitions")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Use a nonnegative warmup count")
        device = torch.device(self.device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Choose a CPU or CUDA device")
        if self.budget_mib is not None:
            if not 0 < self.budget_mib < math.inf:
                raise ValueError("The allocation budget must be positive and finite")
            if device.type != "cuda":
                raise ValueError("Allocation budgets require CUDA peak measurements")

    @property
    def budget_bytes(self):
        return None if self.budget_mib is None else int(self.budget_mib * _MIB)


def _reference(x, weight, labels):
    """Differentiate native PyTorch cross entropy in bounded CPU row batches.

    Each row contributes exactly once to the global mean. The independent
    weight gradient is accumulated across row batches by autograd.
    """
    x = x.detach().requires_grad_()
    weight = weight.detach().requires_grad_()
    terms = []
    batch = max(1, (4 * _MIB) // weight.size(0))
    for start in range(0, len(x), batch):
        rows = slice(start, start + batch)
        scores = F.linear(x[rows], weight)
        loss = F.cross_entropy(scores, labels[rows], reduction="sum") / len(x)
        loss.backward()
        terms.append(loss.item())
        del scores, loss
    return math.fsum(terms), x.grad, weight.grad


def _errors(actual, reference):
    """Keep absolute error and reference magnitude for each independent check."""
    metrics = {}
    for name, output, expected in zip(("loss", "features_grad", "weight_grad"),
                                      actual, reference, strict=True):
        output = torch.as_tensor(output).detach().cpu()
        expected = torch.as_tensor(expected)
        if not (output.isfinite().all() and expected.isfinite().all()):
            return False, {name: {"nonfinite": True}}
        error = (output - expected).abs().amax().item()
        scale = expected.abs().amax().item()
        # Use a scale relative to the tensor, since per-token gradients
        # shrink as the batch grows and often contain exact zeros.
        limit = (1e-5 if name == "loss" else 2e-4) * scale + 1e-10
        metrics[name] = {"max_abs_error": error, "limit": limit, "passed": error <= limit}
    return all(item["passed"] for item in metrics.values()), metrics


def _candidates(config, tiles):
    if tiles is None:
        tiles = [(256, 4096), (1024, 4096), (2048, 4096), (128, config.vocab)]
    seen = set()
    for row_count, col_count in tiles:
        if any(type(n) is not int or n <= 0 for n in (row_count, col_count)):
            raise ValueError("Tile sizes must be positive integers")
        tile = min(config.tokens, row_count), min(config.vocab, col_count)
        if tile not in seen:
            seen.add(tile)
            yield tile


def _measure(config, tile, x, weight, labels, reference):
    device = x.device
    cuda = device.type == "cuda"
    durations, peaks = [], []
    for step in range(config.warmup + config.repeats):
        x.grad = weight.grad = None
        if cuda:
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        if tile is None:
            loss = F.cross_entropy(F.linear(x, weight), labels)
        else:
            loss = linear_cross_entropy(x, weight, labels, token_chunk_size=tile[0],
                                        vocab_chunk_size=tile[1])
        loss.backward()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = 1000 * (perf_counter() - start)
        if step >= config.warmup:
            durations.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        value = loss.detach()
        del loss
    passed, errors = _errors((value, x.grad, weight.grad), reference)
    peak = max(peaks) if cuda else None
    feasible = config.budget_bytes is None or peak <= config.budget_bytes
    latency = median(durations)
    return {
        "status": "ok" if passed else "mismatch",
        "eligible": passed and feasible,
        "loss": value.item() if value.isfinite() else None,
        "checks": errors,
        "peak_bytes": peak,
        "elapsed_ms": durations,
        "median_ms": latency,
        "tokens_per_second": 1000 * config.tokens / latency,
    }


def _select(results):
    """Never recommend a failed, skipped or over-budget measurement."""
    valid = [r for r in results if r["status"] == "ok" and r["eligible"]]
    if not valid:
        return None
    winner = min(valid, key=lambda r: r["median_ms"])
    return {k: winner[k] for k in ("method", "tile", "median_ms", "peak_bytes")}


@torch.enable_grad()
def benchmark_loss(config: LossBenchmarkConfig, tiles=None) -> dict:
    """Return a JSON-ready report and the fastest eligible configuration.

    A local generator leaves the caller's training RNG unchanged. Use a quiet
    device because CUDA peak counters cover all work on the selected device.
    The dense baseline is skipped when even its logits exceed the budget,
    unless include_dense is set. Failed CUDA allocations remain in the report.
    """
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    candidates = list(_candidates(config, tiles))
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float32, device="cpu")

    x = normal(config.tokens, config.width)
    weight = normal(config.vocab, config.width).div_(config.width ** .5)
    labels = torch.randint(config.vocab, (config.tokens,), generator=rng, device="cpu")
    with torch.autocast(device_type="cpu", enabled=False):
        reference = _reference(x, weight, labels)
    x, weight, labels = (t.to(device) for t in (x, weight, labels))
    x.requires_grad_()
    weight.requires_grad_()
    results = []
    with torch.autocast(device_type=device.type, enabled=False):
        for tile in [None, *candidates]:
            result = dict(method="dense" if tile is None else "tiled",
                          tile=None if tile is None else list(tile), eligible=False)
            results.append(result)
            lower_bound = 4 * (config.tokens * config.vocab if tile is None else math.prod(tile))
            if (config.budget_bytes is not None and lower_bound > config.budget_bytes
                    and not (tile is None and config.include_dense)):
                result.update(status="skipped", reason="score matrix exceeds allocation budget")
                continue
            try:
                result.update(_measure(config, tile, x, weight, labels, reference))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                result.update(status="out_of_memory")
            finally:
                x.grad = weight.grad = None

    return {
        "benchmark": "linear_cross_entropy_fp32",
        "settings": asdict(config),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "reference_loss": reference[0],
        "results": results,
        "recommendation": _select(results),
    }


def _tile_arg(raw):
    try:
        rows, cols = raw.lower().split("x")
        return int(rows), int(cols)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use ROWSxCOLUMNS") from error


def main(argv=None):
    """Return a failure status for any numerical mismatch or no viable trial."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench loss")
    parser.add_argument("--device", default="cpu")
    for key in ("tokens", "width", "vocab", "seed", "warmup", "repeats"):
        parser.add_argument("--" + key, type=int, default=getattr(LossBenchmarkConfig, key))
    parser.add_argument("--budget-mib", type=float, help="Filter by extra allocated CUDA memory")
    parser.add_argument("--include-dense", action="store_true", help="Try dense even above budget")
    parser.add_argument("--tile", action="append", type=_tile_arg, help="Repeat to compare several tiles")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    output, tiles = args.pop("output"), args.pop("tile")
    if output and output.exists():
        parser.error("Choose a new output file")
    try:
        config = LossBenchmarkConfig(**args)
        report = benchmark_loss(config, tiles)
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if output:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(report["recommendation"] is None or any(r["status"] == "mismatch" for r in report["results"]))
