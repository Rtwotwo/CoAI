"""Correctness-gated inference benchmarks for local operators and decoder snapshots."""

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import math
from statistics import median
import time
from typing import Callable

import torch
from torch import Tensor

from ... import ops as kernels
from ..backends.decoder import evaluation_mode


@dataclass(frozen=True)
class BenchmarkConfig:
    """One repeat measures a complete call, including any tensor preparation inside it."""

    device: str = "cpu"
    dtype: str = "float32"
    length: int = 128
    width: int = 64
    warmup: int = 3
    repeats: int = 10
    seed: int = 17

    def __post_init__(self):
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("Use float32, float16 or bfloat16")
        if torch.device(self.device).type not in ("cuda", "cpu"):
            raise ValueError("This benchmark supports CPU and CUDA devices")
        if any(type(v) is not int or v < 1 for v in (self.length, self.width, self.repeats)):
            raise ValueError("Invalid sequence or trial dimensions")
        if type(self.warmup) is not int or self.warmup < 0 or self.width % 2 or self.width > 256:
            raise ValueError("Use nonnegative warmup and an even width up to 256")


def _timings(fn, device, warmup, repeats):
    """Measure wall latency on CPU and stream elapsed time on CUDA."""
    for _ in range(warmup):
        fn()
    samples = []
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        with torch.cuda.device(device):
            stream.synchronize()
            for _ in range(repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(stream)
                fn()
                end.record(stream)
                end.synchronize()
                samples.append(start.elapsed_time(end))
    else:
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - start) / 1e6)
    ordered = sorted(samples)
    return dict(median_ms=median(samples), p95_ms=ordered[math.ceil(0.95 * repeats) - 1], samples_ms=samples)


def _tolerance(dtype: torch.dtype) -> float:
    """Use one numeric tolerance policy for kernel checks and replay diagnostics."""
    return {torch.float16: 0.008, torch.bfloat16: 0.06}.get(dtype, 5e-5)


def _error(observed: Tensor, expected: Tensor) -> float:
    """Fail before timing on shape, dtype, nonfinite or tolerance violations."""
    if not torch.isfinite(observed).all() or not torch.isfinite(expected).all():
        raise ValueError("Benchmark produced a nonfinite result")
    tolerance = _tolerance(observed.dtype)
    torch.testing.assert_close(observed, expected, rtol=tolerance, atol=tolerance)
    return float((observed.float() - expected.float()).abs().max())


class KernelHarness:
    """Compare eager PyTorch and explicit native CUDA implementations.

    CPU reports contain reference timings only. Cold compilation, random
    tensor creation and result validation occur outside the measured loops.
    """

    names = ("swiglu", "geglu", "rmsnorm", "rope", "xent", "gqa", "sparse", "paged", "kda", "gdn")

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)

    def _prepare(self, name: str) -> Callable[[str], Tensor]:
        cfg = self.config
        generator = torch.Generator(device=self.device).manual_seed(cfg.seed + self.names.index(name))

        def rand(*shape):
            return torch.randn(shape, device=self.device, dtype=self.dtype, generator=generator)

        n, d = cfg.length, cfg.width
        if name in ("kda", "gdn"):
            from ...nn.attn.linear import delta_scan

            q = torch.nn.functional.normalize(rand(1, n, 8, d).float(), dim=-1) * d ** -0.5
            k = torch.nn.functional.normalize(rand(1, n, 8, d).float(), dim=-1)
            v = rand(1, n, 8, d)
            decay = rand(1, n, 8, d if name == "kda" else 1).float().sigmoid()
            beta = rand(1, n, 8, 1).float().sigmoid()

            def recurrent(mode: str) -> Tensor:
                fn = kernels.cuda_delta_scan if mode == "cuda" else delta_scan
                output, _ = fn(q, k, v, decay, beta)
                return output.to(v.dtype)

            return recurrent
        if name in ("swiglu", "geglu"):
            gate, up = rand(n, 8 * d), rand(n, 8 * d)
            kind = "silu" if name == "swiglu" else "gelu_tanh"
            return lambda mode: kernels.gated_activation(gate, up, activation=kind, backend=mode)
        if name == "rmsnorm":
            x, y, w = rand(n, 8 * d), rand(n, 8 * d), rand(8 * d)
            return lambda mode: kernels.fused_add_rms_norm(x, y, w, backend=mode)[1]
        if name == "rope":
            x = rand(1, 8, n, d)
            angles = rand(1, n, d // 2).float()
            cos, sin = angles.cos(), angles.sin()
            return lambda mode: kernels.rotary_pairs(x, cos, sin, backend=mode)
        if name == "xent":
            logits = rand(n, d * 32)
            labels = torch.arange(n, device=self.device) % logits.size(-1)
            return lambda mode: kernels.token_cross_entropy(logits, labels, backend=mode, reduction="none")
        if name == "paged":
            count = (n + 15) // 16
            storage = rand(count, 2, 2, 16, d)
            pages = torch.arange(count, device=self.device, dtype=torch.int32).flip(0)[None]
            query = rand(1, 8, 1, d)
            return lambda mode: kernels.paged_causal_attention(query, storage, pages, n, backend=mode)

        query, key, value = rand(1, 8, n, d), rand(1, 2, n, d), rand(1, 2, n, d)
        layout = kernels.BlockLayout.local_global(n, 16, local=2) if name == "sparse" else None
        return lambda mode: kernels.grouped_causal_attention(query, key, value, layout=layout, backend=mode)

    @torch.inference_mode()
    def run(self, operators=None) -> dict:
        names = self.names if operators is None else tuple(operators)
        if not names or set(names) - set(self.names) or len(set(names)) != len(names):
            raise ValueError("Select a nonempty set of known operators without duplicates")
        cfg = self.config
        cuda = self.device.type == "cuda"
        rows = {}
        for name in names:
            call = self._prepare(name)
            reference = call("torch")
            if not torch.isfinite(reference).all():
                raise ValueError("Nonfinite reference output")
            row = {}
            if cuda:
                row["max_abs_error"] = _error(call("cuda"), reference)
            for mode in (("torch", "cuda") if cuda else ("torch",)):
                row[mode] = _timings(lambda: call(mode), self.device, cfg.warmup, cfg.repeats)
            rows[name] = row
        try:
            release = version("coai-core")
        except PackageNotFoundError:
            release = None
        return {
            "schema": 1, "distribution": release, "torch": str(torch.__version__),
            "cuda": torch.version.cuda if cuda else None,
            "device": torch.cuda.get_device_name(self.device) if cuda else "CPU",
            "timer": "cuda_event" if cuda else "perf_counter_ns",
            "config": asdict(cfg), "operators": rows,
        }


def compare_latency(current: dict, baseline: dict, *, limit: float = 0.15) -> dict:
    """Return relative median changes and regressions for matching workloads."""
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("Expected a nonnegative finite regression limit")
    for key in ("schema", "device", "torch", "cuda", "timer", "config"):
        if current[key] != baseline[key]:
            raise ValueError(f"Incompatible benchmark {key}")
    if current["operators"].keys() != baseline["operators"].keys():
        raise ValueError("Benchmarks must measure the same operators")
    changes = {}
    for name, row in current["operators"].items():
        for mode in (("torch", "cuda") if current["cuda"] else ("torch",)):
            before = baseline["operators"][name][mode]["median_ms"]
            after = row[mode]["median_ms"]
            if not all(0 < value < math.inf for value in (before, after)):
                raise ValueError("Invalid timing value")
            changes[f"{name}/{mode}"] = after / before - 1
    return {"relative_change": changes, "regressions": [k for k, v in changes.items() if v > limit]}


@torch.no_grad()
def verify_decoder(model, tokens: Tensor, *, chunk_sizes=(1, 7), oracle=None) -> dict:
    """Cross-check every suffix, final snapshot and branch against a full pass."""
    if tokens.ndim != 2 or tokens.size(1) < 2 or not tokens.numel() or not chunk_sizes:
        raise ValueError("Provide a batch with at least two tokens and one chunk size")
    reference = model if oracle is None else oracle
    with evaluation_mode(model), evaluation_mode(reference):
        expected = reference(tokens)
        full_error = _error(model(tokens), expected)
        trials = []
        for size in chunk_sizes:
            if type(size) is not int or size < 1:
                raise ValueError("Invalid chunk length")
            cache, parts = None, []
            for piece in tokens.split(size, dim=1):
                logits, cache = model.decode(piece, cache)
                parts.append(logits)
            if cache.length != tokens.size(1):
                raise AssertionError("Incorrect logical cache length")
            trials.append(dict(chunk_size=size, error=_error(torch.cat(parts, 1), expected)))
        split = tokens.size(1) // 2
        _, prefix = model.decode(tokens[:, :split])
        suffix = tokens[:, split:]
        first, _ = model.decode(suffix, prefix)
        changed = (suffix + 1) % model.config.vocab_size
        alternative, _ = model.decode(changed, prefix)
        if prefix.length != split:
            raise AssertionError("Decoder mutated the shared prefix")
        branch = reference(torch.cat((tokens[:, :split], changed), 1))
        return dict(full_error=full_error, chunks=trials, original_error=_error(first, expected[:, split:]),
                    branch_error=_error(alternative, branch[:, split:]))
