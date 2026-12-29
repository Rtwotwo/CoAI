"""Compare FP32 Muon and NorMuon steps with a fixed gradient and FP64 oracle.

Shape reference for Kimi K2 MLA projection matrices:
https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/ab29892994e1d5398c0016a995123972df193461/config.json
Gram recurrence:
https://github.com/Dao-AILab/gram-newton-schulz/tree/e45d0aca7083cb275c9a303220c05c4abecd9187
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch

from ...optim import Muon, NorMuon
from ...optim.matrix.newton_schulz import _restart_schedule
from .training_benchmark import fastest_eligible, measure_steps


@dataclass(frozen=True)
class MuonBenchmarkConfig:
    """Evaluate one optimizer step on a rectangular weight, without a model."""

    rows: int = 64
    cols: int = 512
    optimizer: str = "muon"
    steps: int = 5
    rank: int | None = None
    device: str = "cpu"
    seed: int = 31
    warmup: int = 2
    repeats: int = 7
    budget_mib: float | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.rows, self.cols, self.steps, self.repeats)):
            raise ValueError("Dimensions, steps and repeats must be positive integers")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Warmup must be a nonnegative integer")
        if self.optimizer not in ("muon", "normuon"):
            raise ValueError("Choose muon or normuon")
        if self.rank is not None and (type(self.rank) is not int or not 1 <= self.rank <= min(self.rows, self.cols)):
            raise ValueError("Rank must be between one and the smaller matrix dimension")
        kind = torch.device(self.device).type
        if kind not in ("cpu", "cuda"):
            raise ValueError("Choose CPU or CUDA")
        if self.budget_mib is not None and (kind != "cuda" or not 0 < self.budget_mib < math.inf):
            raise ValueError("A positive allocation budget requires CUDA")

    @property
    def budget_bytes(self):
        return None if self.budget_mib is None else int(self.budget_mib * (1 << 20))


def _inputs(config):
    """A rank-constrained stress case shares a left factor across both moments."""
    rng = torch.Generator(device="cpu").manual_seed(config.seed)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, device="cpu", dtype=torch.float32)

    m, n, rank = config.rows, config.cols, config.rank
    initial = normal(m, n).mul_(.02)
    if rank is None:
        grad, velocity = normal(m, n), normal(m, n)
    else:
        factor = normal(m, rank) / math.sqrt(rank)
        grad = factor @ normal(rank, n)
        velocity = factor @ normal(rank, n)
    state = {"momentum": velocity}
    if config.optimizer == "normuon":
        state["row_square"] = normal(m, 1).square_().add_(.1).div_(max(m, n))
    return initial, grad, state


def _reference(config, gradient, initial_state):
    """Evaluate the direct quintic on CPU, independently of both backends.

    Return a parameter delta from the decayed initial weight. This avoids
    treating a large preexisting weight as the error scale of a small step.
    """
    g = gradient.double()
    velocity = .95 * initial_state["momentum"].double() + .05 * g
    state = {"momentum": velocity}
    direction = .05 * g + .95 * velocity if config.optimizer == "muon" else velocity
    x = direction / torch.linalg.vector_norm(direction).clamp_min(1e-7)
    if config.rows > config.cols:
        x = x.T
    for _ in range(config.steps):
        gram = x @ x.T
        # Distinct evaluation order from the measured implementations.
        once = gram @ x
        x = 3.4445 * x - 4.775 * once + 2.0315 * (gram @ once)
    if config.rows > config.cols:
        x = x.T
    if config.optimizer == "muon":
        delta = x * (-.02 * math.sqrt(max(1, config.rows / config.cols)))
    else:
        average = .95 * initial_state["row_square"].double() + .05 * x.square().mean(1, keepdim=True)
        state["row_square"] = average
        scaled = x / (average.sqrt() + 1e-8)
        delta = scaled * (-.004 * math.sqrt(x.numel()) / scaled.norm().clamp_min(1e-30))
    return delta, state


def _compare(actual, target):
    """Bound both relative Frobenius error and isolated elementwise drift."""
    diff = actual - target
    maximum = diff.abs().amax().item()
    relative = diff.norm().item() / max(target.norm().item(), 1e-12)
    limit = 1e-3 * target.abs().amax().item() + 1e-8
    if not (math.isfinite(maximum) and math.isfinite(relative)):
        return {"passed": False, "nonfinite": True}
    return {
        "max_abs_error": maximum, "max_abs_limit": limit,
        "relative_l2": relative, "relative_l2_limit": 2e-4,
        "passed": maximum <= limit and relative <= 2e-4,
    }


def _measure(config, backend, schedule, inputs, expected):
    initial, gradient, state = inputs
    delta, target_state = expected
    device = torch.device(config.device)
    cls = Muon if config.optimizer == "muon" else NorMuon
    parameter = torch.nn.Parameter(torch.empty_like(initial, device=device))
    parameter.grad = gradient.to(device=device, copy=True)
    optimizer = cls([parameter], ns_backend=backend, ns_restarts=schedule,
                    steps=config.steps, lr=.02, momentum=.95, weight_decay=.01)
    buffers = optimizer.state[parameter]
    for name, tensor in state.items():
        buffers[name] = torch.empty_like(tensor, device=device)

    def prepare():
        # Exclude reset transfers and persistent weight, gradient and state
        # from the measurement. Every repeat evaluates the same update.
        parameter.copy_(initial)
        for name, tensor in state.items():
            buffers[name].copy_(tensor)

    _, stats, feasible = measure_steps(config, device, prepare, optimizer.step)
    actual = parameter.cpu().double() - (1. - .02 * .01) * initial.double()
    checks = {"update": _compare(actual, delta)}
    for name, target in target_state.items():
        checks[name] = _compare(buffers[name].cpu().double(), target)
    checks["gradient"] = {"passed": torch.equal(parameter.grad.cpu(), gradient)}
    passed = all(item["passed"] for item in checks.values())
    return {
        **stats, "checks": checks, "status": "ok" if passed else "mismatch",
        "eligible": passed and feasible,
    }


@torch.no_grad()
def benchmark_muon(config: MuonBenchmarkConfig, schedules=None) -> dict:
    """Compare standard, restarted and uninterrupted Gram iterations.

    Custom schedules are sequences of completed iteration counts. Keep
    failed and over-budget measurements visible but out of the selection.
    The benchmark does not tune the optimizer or mutate global RNG state.
    """
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    candidates = [("standard", ())]
    for plan in ([None, ()] if schedules is None else schedules):
        pair = ("gram", _restart_schedule(config.steps, "gram", plan))
        if pair not in candidates:
            candidates.append(pair)
    with torch.autocast("cpu", enabled=False):
        inputs = _inputs(config)
        reference = _reference(config, inputs[1], inputs[2])
    results = []
    with torch.autocast(device.type, enabled=False):
        for backend, schedule in candidates:
            row = dict(method=backend, restarts=list(schedule), eligible=False)
            results.append(row)
            try:
                row.update(_measure(config, backend, schedule, inputs, reference))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                row.update(status="out_of_memory")
    resident = 2 * inputs[0].numel() + sum(t.numel() for t in inputs[2].values())
    return {
        "benchmark": "muon_step_fp32", "settings": asdict(config),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
        "resident_tensor_bytes": resident * 4,
        "results": results,
        "recommendation": fastest_eligible(results, options=("method", "restarts")),
    }


def _schedule(text):
    if text == "none":
        return ()
    try:
        return tuple(int(n) for n in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated steps or none") from error


def main(argv=None):
    """Run a synthetic optimizer step without loading model weights."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench muon")
    parser.add_argument("--optimizer", choices=("muon", "normuon"), default="muon")
    parser.add_argument("--device", default="cpu")
    for key in ("rows", "cols", "steps", "warmup", "repeats", "seed", "rank"):
        parser.add_argument("--" + key, type=int, default=getattr(MuonBenchmarkConfig, key))
    parser.add_argument("--restarts", action="append", type=_schedule,
                        help="Repeat to compare Gram schedules, e.g. --restarts 2 --restarts none")
    parser.add_argument("--budget-mib", type=float, help="Filter by measured extra CUDA allocation")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path, schedules = args.pop("output"), args.pop("restarts")
    if path and path.exists():
        parser.error("Choose a new output file")
    try:
        report = benchmark_muon(MuonBenchmarkConfig(**args), schedules)
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(report["recommendation"] is None or any(r["status"] == "mismatch" for r in report["results"]))
