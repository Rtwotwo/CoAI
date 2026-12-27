"""Compare eager and CUDA requests for the complete Llama 4 top-1 MoE forward.

Reference for the input-weighted routing and shared expert (Transformers v4.57.3)
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from ..models.language.llama4.configuration_llama4 import Llama4TextConfig
from ..models.language.llama4.modeling_llama4 import Llama4TextMoe


_TOKENS = (1, 2, 4, 8, 9, 16)
_TOLERANCES = {"float32": 3e-5, "float16": 0.003, "bfloat16": 0.022}
_BACKENDS = ("eager", "cuda")
_MIB = 1 << 20


def _memory_plan(target, dtype, dim, width, experts, rows, streams, max_mib):
    """Check the largest case before constructing even the first module."""
    # Packed gate/up and down, three shared projections and the router.
    parameters = dim * (3 * width * (experts + 1) + experts)
    weights = parameters * dtype.itemsize
    # Budget 16 FP32 planes per axis for inputs, both retained forward
    # results, SwiGLU intermediates, indexing, oracle and FP32 comparisons.
    # Four extra columns cover per-token scores and 64-bit indices.
    workspace = 16 * 4 * streams * rows * (dim + width + experts + 4)
    estimate = weights + workspace
    limit = max_mib * _MIB
    if estimate > limit:
        raise ValueError(f"Estimated tensor bytes {estimate} exceed max_mib={max_mib} ({limit} bytes)")
    free = None
    if target.type == "cuda":
        if not torch.cuda.is_available() or torch.version.hip:
            raise RuntimeError("Expert decoding requires NVIDIA CUDA and a CUDA build of PyTorch")
        free, _ = torch.cuda.mem_get_info(target)
        # Leave headroom for the allocator, NVRTC and per-stream BLAS workspaces.
        available = free - max(free // 5, streams * 32 * _MIB)
        limit = min(limit, max(0, available))
        if estimate > limit:
            raise ValueError(f"Estimated tensor bytes {estimate} exceed the available CUDA budget {limit}")
    return dict(max_mib=max_mib, weight_bytes=weights, workspace_budget_bytes=workspace,
                estimated_peak_bytes=estimate, limit_bytes=limit, cuda_free_bytes=free)


def _make_layer(dim, width, experts, device, dtype, generator, expert_max_rows):
    # Attention is unused. A fixed valid head size also permits odd MoE widths.
    config = Llama4TextConfig(hidden_size=dim, intermediate_size=width, head_dim=2,
                              num_local_experts=experts, num_experts_per_tok=1, expert_backend="cuda",
                              expert_max_rows=expert_max_rows)
    with torch.device("meta"):
        layer = Llama4TextMoe(config).to(dtype=dtype)
    layer.to_empty(device=device).eval()
    # Fill the final storage in place. No host copy, FP32 bank or second model.
    for parameter in layer.parameters():
        fan_in = parameter.shape[1]  # [E, in, out] or [out, in]
        parameter.normal_(std=fan_in ** -0.5, generator=generator)
    return layer


def _cpu_oracle(layer, states):
    """Compute each input-weighted route directly, without grouped dispatch."""
    x = states[:, 0]
    logits = x @ layer.router.weight.T
    scores, ids = logits.topk(1, dim=-1)
    weighted = x * scores.sigmoid()
    routed = torch.empty_like(x)
    for i in range(len(x)):
        expert = ids[i, 0].item()
        gate, up = (weighted[i] @ layer.experts.gate_up_proj[expert]).chunk(2)
        routed[i] = (F.silu(gate) * up) @ layer.experts.down_proj[expert]
    shared = layer.shared_expert
    hidden = F.silu(x @ shared.gate_proj.weight.T) * (x @ shared.up_proj.weight.T)
    return (hidden @ shared.down_proj.weight.T + routed).view_as(states), logits


def _forward(layer, inputs, streams):
    if not streams:
        return [layer(inputs[0])]
    results = []
    for stream, states in zip(streams, inputs, strict=True):
        with torch.cuda.stream(stream):
            results.append(layer(states))
    return results


def _check(actual, expected, name, atol, rtol):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise RuntimeError(f"{name} shape or dtype mismatch")
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).abs().max().item()
    if not math.isfinite(error) or not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise RuntimeError(f"{name} failed correctness check (max absolute error {error})")
    return error


def _audit(layer, inputs, streams, atol, rtol):
    """Observe the eager submodule in untimed calls on the very same streams."""
    device = inputs[0].device
    results, effective = {}, {}
    for backend in _BACKENDS:
        layer.expert_backend = backend
        calls = []
        # Llama4TextMoe has two routes. Only eager calls layer.experts;
        # the native branch passes the packed parameters to cuda_routed_swiglu.
        with layer.experts.register_forward_hook(lambda *_: calls.append(1)):
            results[backend] = _forward(layer, inputs, streams)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if len(calls) not in (0, len(inputs)):
            raise RuntimeError("Inconsistent expert dispatch across streams")
        effective[backend] = "eager" if calls else "cuda"
    if effective["eager"] != "eager" or (device.type == "cpu" and effective["cuda"] != "eager"):
        raise RuntimeError("Unexpected Llama4TextMoe dispatch")

    counts = []
    error = logit_error = 0.0
    oracle_error = None
    for states, (ref, logits), (out, scores) in zip(inputs, results["eager"], results["cuda"], strict=True):
        error = max(error, _check(out, ref, "MoE output", atol, rtol))
        logit_error = max(logit_error, _check(scores, logits, "Router logits", 0, 0))
        if device.type == "cpu":
            expected, router = _cpu_oracle(layer, states)
            oracle_error = _check(ref, expected, "CPU oracle", atol, rtol)
            _check(logits, router, "CPU router", 0, 0)
        ids = logits.topk(1, dim=-1).indices.flatten().cpu()
        counts.append(torch.bincount(ids, minlength=logits.size(1)).tolist())
    return effective, dict(max_abs_error=error, max_logit_error=logit_error,
                           cpu_oracle_max_abs_error=oracle_error, expert_counts=counts)


def _measure(layer, inputs, streams, warmup, repeats, atol, rtol):
    device = inputs[0].device
    rows = len(inputs[0])
    effective, checks = _audit(layer, inputs, streams, atol, rtol)
    timings = {key: dict(effective_backend=value, milliseconds=[], incremental_peak_bytes=None)
               for key, value in effective.items()}
    for iteration in range(-warmup, repeats):
        for backend in (_BACKENDS if iteration % 2 == 0 else _BACKENDS[::-1]):
            stats = timings[backend]
            layer.expert_backend = backend
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if iteration >= 0:
                    baseline = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            outputs = _forward(layer, inputs, streams)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = (perf_counter() - start) * 1000
            if iteration >= 0:
                stats["milliseconds"].append(elapsed)
                if device.type == "cuda":
                    peak = torch.cuda.max_memory_allocated(device) - baseline
                    stats["incremental_peak_bytes"] = max(stats["incremental_peak_bytes"] or 0, peak)
            del outputs
    for stats in timings.values():
        stats["median_ms"] = median(stats["milliseconds"])

    fallback = None
    if effective["cuda"] == "eager":
        fallback = "cpu" if device.type == "cpu" else "eager_dispatch"
        if device.type == "cuda" and rows > layer.expert_max_rows:
            fallback = f"tokens_gt_{layer.expert_max_rows}"
    candidate = timings["cuda"]["median_ms"]
    speedup = timings["eager"]["median_ms"] / candidate if fallback is None and candidate > 0 else None
    return dict(tokens=rows, shape=list(inputs[0].shape), total_tokens=rows * len(inputs),
                timings=timings, fallback_reason=fallback, speedup=speedup, **checks)


@torch.inference_mode()
def benchmark_expert_decode(
    *, tokens=_TOKENS, dim=128, intermediate_size=256, experts=4, streams=1,
    device="cpu", dtype="float32", warmup=3, repeats=10, seed=203, max_mib=1024,
    atol=None, rtol=None, expert_max_rows=8,
):
    """Time a full top-1 Llama4TextMoe per stream on fixed synthetic sessions.

    Each stream receives [tokens, 1, dim]. A sample ends after all forwards
    finish. Ratios above one favor native routing. Fallbacks have no ratio.
    CPU runs an additional independent FP32 check on a single stream.
    CUDA resets peak allocation counters on the selected device each sample.
    """
    try:
        target = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid device {device!r}") from exc
    tokens = tuple(tokens)
    sizes = (dim, intermediate_size, experts, streams, repeats, max_mib, expert_max_rows, *tokens)
    if not tokens or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Use positive integer dimensions, token counts, streams, repeats and max_mib")
    if len(set(tokens)) != len(tokens) or type(warmup) is not int or warmup < 0:
        raise ValueError("Use distinct token counts and a nonnegative integer warmup")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Use an integer seed in [0, 2**63)")
    if target.type not in ("cpu", "cuda") or dtype not in _TOLERANCES:
        raise ValueError("Use CPU or CUDA with float32, float16 or bfloat16")
    if target.type == "cpu" and (streams != 1 or dtype != "float32"):
        raise ValueError("The CPU oracle requires one stream and float32")
    if max(dim + 31, intermediate_size + 31, max(tokens) * max(dim, intermediate_size, experts)) >= 2**31:
        raise ValueError("Activation sizes must fit in signed 32-bit indices")
    atol = _TOLERANCES[dtype] if atol is None else atol
    rtol = _TOLERANCES[dtype] if rtol is None else rtol
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("Use finite nonnegative tolerances")

    scalar = getattr(torch, dtype)
    memory = _memory_plan(target, scalar, dim, intermediate_size, experts, max(tokens), streams, max_mib)
    gpu = target.type == "cuda"
    workers = [torch.cuda.Stream(device=target) for _ in range(streams)] if streams > 1 else []
    if len(set(workers)) != len(workers):
        raise ValueError("Requested more independent streams than the CUDA stream pool provides")
    generator = torch.Generator(device=target).manual_seed(seed)
    with torch.autocast(target.type, enabled=False):
        layer = _make_layer(dim, intermediate_size, experts, target, scalar, generator, expert_max_rows)
        states = torch.randn((streams, max(tokens), 1, dim), device=target, dtype=scalar, generator=generator)
        if gpu:
            # Publish weights and inputs to all worker streams before the audit.
            torch.cuda.synchronize(target)
        measurements = [
            _measure(layer, [x[:n] for x in states], workers, warmup, repeats, atol, rtol)
            for n in tokens
        ]
    return dict(
        schema="coai.expert_decode.v1", scope="Llama4TextMoe.forward", shared_expert=True,
        weights="random_normal_fan_in", device=str(states.device), dtype=dtype,
        hardware=torch.cuda.get_device_name(target) if gpu else "cpu", torch=str(torch.__version__),
        cuda=torch.version.cuda, threads=torch.get_num_threads(), seed=seed, dim=dim,
        intermediate_size=intermediate_size, experts=experts, top_k=1, streams=streams,
        expert_max_rows=expert_max_rows,
        warmup=warmup, repeats=repeats, order="alternating_eager_first", atol=atol, rtol=rtol,
        memory=memory, measurements=measurements,
    )


def main(argv=None):
    """Print strict JSON and optionally create a new report after validation."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=_TOLERANCES, default="float32")
    parser.add_argument("--tokens", type=int, nargs="+", default=_TOKENS, help="One-token sessions per stream")
    for name, default in (("dim", 128), ("intermediate-size", 256), ("experts", 4), ("streams", 1),
                          ("warmup", 3), ("repeats", 10), ("seed", 203), ("max-mib", 1024)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--expert-max-rows", type=int, default=8,
                        help="Maximum flattened token rows eligible for native dispatch per forward")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output file")
    threads = torch.get_num_threads()
    try:
        if options["device"].startswith("cpu") and threads > 1:
            torch.set_num_threads(1)
        report = benchmark_expert_decode(**options)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
