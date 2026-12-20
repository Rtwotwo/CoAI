"""Measure one MLA suffix append against a tiled, expanded FP32 oracle.

These profiles use random weights and one attention module. No checkpoint
or other decoder layer is loaded. Published attention dimensions:
https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json
https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/ab29892994e1d5398c0016a995123972df193461/config.json
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import torch

from .training_benchmark import fastest_eligible, measure_steps


@dataclass(frozen=True)
class MLABenchmarkConfig:
    """Compare two cache representations under the same append workload.

    A CUDA budget includes the resident prefix and the allocation delta of
    the operation, excluding the weights and the supplied input tensors.
    """

    family: str = "tiny"
    backend: str = "eager"
    length: int = 128
    suffix: int = 1
    batch: int = 1
    device: str = "cpu"
    dtype: str = "float32"
    warmup: int = 2
    repeats: int = 7
    seed: int = 17
    budget_mib: float | None = None
    include_cuda: bool = False

    def __post_init__(self):
        if self.family not in ("tiny", "deepseek_v3", "kimi_k2"):
            raise ValueError("Unknown MLA family")
        if self.backend not in ("eager", "sdpa"):
            raise ValueError("Choose eager or sdpa")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("Unsupported MLA precision")
        if any(type(n) is not int or n < 1 for n in (self.batch, self.length, self.suffix, self.repeats)):
            raise ValueError("Lengths, batch and repeats must be positive integers")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Warmup must be a nonnegative integer")
        kind = torch.device(self.device).type
        if kind not in ("cpu", "cuda"):
            raise ValueError("Choose CPU or CUDA")
        if type(self.include_cuda) is not bool or (self.include_cuda and kind != "cuda"):
            raise ValueError("Comparing native MLA requires a CUDA device")
        if self.budget_mib is not None and (kind != "cuda" or not 0 < self.budget_mib < math.inf):
            raise ValueError("A positive allocation budget requires CUDA")

    @property
    def budget_bytes(self):
        return None if self.budget_mib is None else int(self.budget_mib * (1 << 20))


def _module(config):
    """Keep family-specific imports outside the package initialization path."""
    if config.family == "kimi_k2":
        from ..models.language.kimi_k2.modeling_kimi_k2 import (
            KimiK2Attention, KimiK2Config, KimiK2RotaryEmbedding,
        )
        cfg = KimiK2Config(attention_backend=config.backend)
        return KimiK2Attention(cfg, 0), KimiK2RotaryEmbedding(cfg)

    from ..models.language.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3Attention, DeepseekV3Config, DeepseekV3RotaryEmbedding,
    )
    options = {}
    if config.family == "tiny":
        options = dict(hidden_size=64, num_attention_heads=4, kv_lora_rank=16, q_lora_rank=24,
                       qk_nope_head_dim=12, qk_rope_head_dim=8, v_head_dim=8)
    cfg = DeepseekV3Config(attention_backend=config.backend, **options)
    return DeepseekV3Attention(cfg, 0), DeepseekV3RotaryEmbedding(cfg)


def _phases(phases, start, stop=None):
    return tuple(x[:, :, start:stop] for x in phases)


def _reference(layer, states, phases, offset, tile=128):
    """Merge unnormalized softmax sums for small expanded key blocks.

    This path has no cache, no absorbed projections and no SDPA dispatch.
    The first key is always visible, so the running maximum is finite after
    the first tile. Every suffix query includes its own key. Peak oracle KV
    workspace is bounded by the tile, even if the dense history cannot fit.
    """
    query = layer.project_queries(states[:, offset:], _phases(phases, offset))
    positions = torch.arange(offset, states.size(1), device=states.device)
    peak = query.new_full((*query.shape[:-1], 1), -torch.inf)
    mass = torch.zeros_like(peak)
    weighted = query.new_zeros((*query.shape[:-1], layer.config.v_head_dim))
    for start in range(0, states.size(1), tile):
        end = min(start + tile, states.size(1))
        keys, values = layer.project_keys_values(states[:, start:end], _phases(phases, start, end))
        scores = (query @ keys.transpose(-1, -2)) * layer.scaling
        visible = torch.arange(start, end, device=states.device) <= positions[:, None]
        scores.masked_fill_(~visible, -torch.inf)
        updated = torch.maximum(peak, scores.amax(-1, keepdim=True))
        rescale = (peak - updated).exp()
        weights = (scores - updated).exp()
        weighted = weighted * rescale + weights @ values
        mass = mass * rescale + weights.sum(-1, keepdim=True)
        peak = updated
        del keys, values
    return layer.o_proj((weighted / mass).transpose(1, 2).flatten(2))


def _prefix(layer, states, phases, tile=128):
    """Create a contiguous snapshot without computing irrelevant prompt logits.

    Build expanded K/V in tiles so setup never holds two full copies of a
    prompt. Exactly the same prefix is reused for each timed append.
    """
    cfg = layer.config
    if cfg.mla_cache != "expanded":
        return {"latent": layer.project_latent(states, phases)}
    shape = (states.size(0), cfg.num_attention_heads, states.size(1))
    key = states.new_empty(*shape, cfg.qk_head_dim)
    value = states.new_empty(*shape, cfg.v_head_dim)
    for start in range(0, states.size(1), tile):
        end = min(start + tile, states.size(1))
        k, v = layer.project_keys_values(states[:, start:end], _phases(phases, start, end))
        key[:, :, start:end].copy_(k)
        value[:, :, start:end].copy_(v)
        del k, v
    return {"key": key, "value": value}


def _check(actual, expected, precision):
    """Reject non-finite, directionally wrong or locally inaccurate outputs."""
    diff = actual.float() - expected
    l2 = (diff.norm() / expected.norm().clamp_min(1e-12)).item()
    delta = diff.abs().amax().item()
    peak = expected.abs().amax().item()
    tolerance = {"float32": 2e-5, "float16": .005, "bfloat16": .04}[precision]
    finite = all(math.isfinite(n) for n in (l2, delta, peak))
    passed = finite and l2 <= tolerance and delta <= tolerance * max(peak, 1e-6)
    return dict(passed=passed, relative_l2=l2 if finite else None, max_abs=delta if finite else None,
                reference_max_abs=peak if finite else None, tolerance=tolerance)


def _bytes(cache):
    return sum(t.numel() * t.element_size() for t in cache.values())


def _measure(config, layer, states, phases, reference):
    offset = config.length
    prefix = _prefix(layer, states[:, :offset], _phases(phases, 0, offset))
    resident = _bytes(prefix)
    inputs, angles = states[:, offset:], _phases(phases, offset)

    def append():
        return layer(inputs, angles, offset=offset, prefix=prefix, attention_mask=None,
                     use_cache=True, output_attentions=False)

    result, stats, _ = measure_steps(config, states.device, lambda: None, append)
    checks = _check(result.states, reference, config.dtype)
    working = None if stats["peak_bytes"] is None else resident + stats["peak_bytes"]
    fits = config.budget_bytes is None or working <= config.budget_bytes
    return {
        "status": "ok" if checks["passed"] else "mismatch",
        "checks": checks, "eligible": checks["passed"] and fits,
        "prefix_bytes": resident, "updated_cache_bytes": _bytes(result.cache),
        "working_bytes": working, **stats,
    }


@torch.inference_mode()
def benchmark_mla(config: MLABenchmarkConfig) -> dict:
    """Measure a single random-weight attention layer with fixed input data.

    The reference uses the original FP32 weights. Report low-precision
    rounding and projection reordering together. CUDA peak deltas include
    the new cache, attention output and intermediate allocations.
    """
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = getattr(torch, config.dtype)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(config.seed)
        layer, rotary = _module(config)
        cfg = layer.config
        states = torch.randn(config.batch, config.length + config.suffix, cfg.hidden_size, dtype=torch.float32)
    results = []
    with torch.autocast(device.type, enabled=False):
        layer = layer.eval().to(device=device, dtype=torch.float32)
        states = states.to(device)
        phases = rotary.to(device)(torch.arange(states.size(1), device=device)[None], torch.float32)
        reference = _reference(layer, states, phases, config.length)
        layer = layer.to(dtype)
        states = states.to(dtype)
        phases = tuple(x.to(dtype) for x in phases)
        methods = ("expanded", "latent", "latent_cuda") if config.include_cuda else ("expanded", "latent")
        for method in methods:
            layer.config = replace(cfg, mla_cache=method)
            row = dict(method=method, eligible=False)
            results.append(row)
            try:
                row.update(_measure(config, layer, states, phases, reference))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                row.update(status="out_of_memory")
    dims = ("hidden_size", "num_attention_heads", "kv_lora_rank", "q_lora_rank",
            "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    return {
        "benchmark": "mla_attention_append", "settings": asdict(config),
        "geometry": {key: getattr(cfg, key) for key in dims},
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
        "reference": "expanded_fp32_online_128", "results": results,
        "recommendation": fastest_eligible(results, options=("method", "working_bytes")),
    }


def main(argv=None):
    """Expose the measurement and its correctness checks through coai-bench."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench mla")
    parser.add_argument("--family", choices=("tiny", "deepseek_v3", "kimi_k2"), default="tiny",
                        help="One attention layer. The two full-width profiles need more memory.")
    parser.add_argument("--backend", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    for key in ("length", "suffix", "batch", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=getattr(MLABenchmarkConfig, key))
    parser.add_argument("--budget-mib", type=float, help="Resident prefix plus append peak on CUDA")
    parser.add_argument("--include-cuda", action="store_true",
                        help="Also time the native CUDA kernel on the same packed cache geometry")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output file")
    try:
        report = benchmark_mla(MLABenchmarkConfig(**args))
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(report["recommendation"] is None or any(r["status"] == "mismatch" for r in report["results"]))
