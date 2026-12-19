"""Reproducible attention prefill and one-token decode measurements.

Sources
-------
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://arxiv.org/abs/2412.06464
https://arxiv.org/abs/2510.26692

Each case receives the same synthetic [batch, time, width] hidden states.
Comparisons cover one complete mixer with projections and request-local
state. Different mechanisms have different weights and are checked against
their own oracles. Latency measurements say nothing about task accuracy.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch import Tensor, nn

from ..cache_utils import LayerCache
from ..models.language.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from ..models.language.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention, Qwen3_5TextRotaryEmbedding,
)
from ..nn.attention.linear import KimiDeltaAttention, QwenGatedDeltaNet
from .benchmark import _error, _timings, _tolerance


@dataclass(frozen=True)
class AttentionBenchmarkConfig:
    """Keep the residual width and value-head geometry fixed across mixers.

    Every head has width D = width / heads. Qwen GQA uses D/4 rotary
    coordinates. GDN shares keys across adjacent value heads. KDA has one
    key per value head and decays the memory along individual key channels.
    """

    lengths: tuple[int, ...] = (32, 128)
    batch: int = 1
    width: int = 64
    heads: int = 4
    kv_heads: int = 2
    chunk_size: int = 32
    repeats: int = 5
    warmup: int = 1
    seed: int = 17
    device: str = "cpu"
    dtype: str = "float32"

    def __post_init__(self):
        counts = (self.batch, self.width, self.heads, self.kv_heads, self.repeats, self.chunk_size)
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Batch, widths, head counts, chunk size and repeat count must be positive")
        if self.width % (8 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("Each head needs a multiple of 8 coordinates and equal KV grouping")
        if not self.lengths or any(type(n) is not int or n < 1 for n in self.lengths):
            raise ValueError("Specify positive prompt lengths")
        if len(set(self.lengths)) != len(self.lengths):
            raise ValueError("Prompt lengths must be unique")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("Warmup must be a nonnegative integer")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("Use float32, float16 or bfloat16")
        if torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("Choose CPU or CUDA")


class _Mixer(nn.Module):
    """Normalize all cache interfaces to a dictionary of compact tensors."""

    def __init__(self, name, cfg, *, reference=False):
        super().__init__()
        self.name = name
        dim = cfg.width // cfg.heads
        if name in ("gqa", "gqa_masked"):
            geometry = Qwen3_5TextConfig(
                hidden_size=cfg.width, num_attention_heads=cfg.heads, head_dim=dim,
                num_hidden_layers=1, layer_types=("full_attention",),
                num_key_value_heads=cfg.kv_heads, attention_backend="eager" if reference else "sdpa",
            )
            self.rotary = Qwen3_5TextRotaryEmbedding(geometry)
            self.layer = Qwen3_5Attention(geometry, 0)
        elif name in ("gdn", "gdn_single"):
            self.layer = QwenGatedDeltaNet(
                cfg.width, cfg.heads, key_heads=cfg.kv_heads, key_dim=dim, value_dim=dim,
                chunk_size=0 if reference else cfg.chunk_size,
                chunks_per_batch=1 if name.endswith("_single") else None,
            )
        elif name in ("kda", "kda_single"):
            self.layer = KimiDeltaAttention(
                cfg.width, cfg.heads, head_dim=dim, chunk_size=0 if reference else cfg.chunk_size,
                chunks_per_batch=1 if name.endswith("_single") else None,
            )
        else:
            raise ValueError(f"Unknown mixer {name!r}")

    def forward(self, x: Tensor, prefix=None, offset=0):
        """Rotate only the new suffix and leave the original snapshot intact."""
        if self.name in ("gqa", "gqa_masked"):
            end = offset + x.size(1)
            positions = torch.arange(offset, end, device=x.device)[None]
            phases = self.rotary(positions, x.dtype)
            # An all-visible key mask forces explicit right-aligned causality.
            # Both GQA runs reuse the exact same initial parameter values.
            mask = None
            if self.name == "gqa_masked":
                mask = torch.ones(x.size(0), end, dtype=torch.bool, device=x.device)
            result = self.layer(x, phases, offset=offset, prefix=prefix, attention_mask=mask,
                                use_cache=True, output_attentions=False)
            return result.states, result.cache
        cache = LayerCache({} if prefix is None else prefix, offset)
        return self.layer(x, cache), cache.current


def _checked(actual, expected, phase, *, start=None):
    """Attach the first bad token to a failing [batch, time, width] check."""
    try:
        return _error(actual, expected)
    except (AssertionError, ValueError) as error:
        if start is not None and actual.shape == expected.shape and actual.dtype == expected.dtype:
            tol = _tolerance(actual.dtype)
            good = torch.isclose(actual, expected, rtol=tol, atol=tol)
            good &= actual.isfinite() & expected.isfinite()
            bad = (~good).any(-1).transpose(0, 1).nonzero()
            if bad.numel():
                token, batch = bad[0].tolist()
                phase += f" token={start + token} batch={batch}"
        raise AssertionError(f"{phase} failed. {error}") from error


def _state_error(actual, expected, phase):
    if actual.keys() != expected.keys():
        raise AssertionError(f"{phase} cache entries differ. Got {list(actual)}, expected {list(expected)}")
    return {key: _checked(tensor, expected[key], f"{phase} cache={key}")
            for key, tensor in actual.items()}


def _state_bytes(state):
    return {key: value.numel() * value.element_size() for key, value in state.items()}


def _verify(candidate, reference, x):
    """Check the small oracle and replay a real suffix at the requested length.

    The eager GQA oracle sees at most 33 rows to avoid an accidental
    quadratic reference allocation on long prompts. Every measured length
    is separately checked with the actual mixer and its cached continuation.
    """
    length = x.size(1) - 1
    # Include two complete chunk systems in the serial delta comparison
    # for standard widths, even if the measured prompt has a partial tail.
    size = getattr(candidate.layer, "chunk_size", 0)
    limit = max(33, min(129, 2 * size + 1))
    probe = x[:, :limit]
    output, state = candidate(probe)
    expected, expected_state = reference(probe)
    checks = {
        "oracle_tokens": probe.size(1),
        "oracle_max_abs": _checked(output, expected, "oracle", start=0),
        "oracle_state_max_abs": _state_error(state, expected_state, "oracle"),
    }
    full, complete = candidate(x)
    prompt, prefix = candidate(x[:, :length])
    checks["prefill_max_abs"] = _checked(prompt, full[:, :length], "prefill", start=0)
    frozen = {k: value.clone() for k, value in prefix.items()}
    step, extended = candidate(x[:, length:], prefix, length)
    checks["step_max_abs"] = _checked(step, full[:, length:], "step", start=length)
    checks["step_state_max_abs"] = _state_error(extended, complete, "step")
    # Replay from the same snapshot with a changed token. This also detects
    # incorrect aliases between returned cache tensors and the parent branch.
    alternative = -x[:, length:]
    fork, branch = candidate(alternative, prefix, length)
    expected_fork, branch_state = candidate(torch.cat((x[:, :length], alternative), dim=1))
    checks["branch_max_abs"] = _checked(fork, expected_fork[:, length:], "branch", start=length)
    checks["branch_state_max_abs"] = _state_error(branch, branch_state, "branch")
    torch.testing.assert_close(prefix, frozen, rtol=0, atol=0)
    checks["retained_state_max_abs"] = _state_error(extended, complete, "retained")
    return checks, _state_bytes(prefix), _state_bytes(extended)


def _measure(fn, cfg, device, tokens):
    result = _timings(fn, device, cfg.warmup, cfg.repeats)
    result["tokens_per_second"] = 1000 * tokens / result["median_ms"]
    result["peak_bytes"] = None
    if device.type == "cuda":
        # A separate warmed operation isolates peak allocations from timers,
        # the oracle, other prompt lengths and an already resident prefix.
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        fn()
        torch.cuda.synchronize(device)
        result["peak_bytes"] = torch.cuda.max_memory_allocated(device) - before
    return result


def _case(candidate, reference, x, cfg):
    length = x.size(1) - 1
    checks, initial, extended = _verify(candidate, reference, x)
    prompt, suffix = x[:, :length], x[:, length:]
    prefill = _measure(lambda: candidate(prompt), cfg, x.device, cfg.batch * length)
    _, prefix = candidate(prompt)
    decode = _measure(lambda: candidate(suffix, prefix, length), cfg, x.device, cfg.batch)
    return dict(
        checks=checks, prefill=prefill, decode=decode, cache_tensors=initial,
        cache_bytes=sum(initial.values()), extended_bytes=sum(extended.values()),
        growth_bytes=sum(extended.values()) - sum(initial.values()),
    )


class AttentionHarness:
    """Measure the same prompts across families with independently verified outputs."""

    defaults = ("gqa", "gqa_masked", "gdn", "kda")
    names = defaults + ("gdn_single", "kda_single")

    def __init__(self, config: AttentionBenchmarkConfig):
        self.config = config

    @torch.inference_mode()
    def run(self, operators=None):
        cfg = self.config
        names = self.defaults if operators is None else tuple(operators)
        if not names or len(set(names)) != len(names) or set(names) - set(self.names):
            raise ValueError("Choose a nonempty list of unique attention operators")
        device, dtype = torch.device(cfg.device), getattr(torch, cfg.dtype)
        cuda = device.type == "cuda"
        if cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        rows = []
        with torch.random.fork_rng(devices=[]), torch.autocast(device.type, enabled=False):
            for name in names:
                # All parameters originate on CPU. Reset just the CPU generator
                # so changing the order never perturbs inputs or caller RNGs.
                torch.random.default_generator.manual_seed(cfg.seed)
                with torch.device("cpu"):
                    mixer = _Mixer(name, cfg)
                    oracle = _Mixer(name, cfg, reference=True)
                oracle.load_state_dict(mixer.state_dict())
                mixer.to(device=device, dtype=dtype).eval()
                oracle.to(device=device, dtype=dtype).eval()
                for length in cfg.lengths:
                    row = dict(operator=name, length=length, parameters=sum(p.numel() for p in mixer.parameters()))
                    x = None
                    try:
                        generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
                        x = torch.randn(cfg.batch, length + 1, cfg.width, generator=generator,
                                        dtype=torch.float32, device="cpu").to(device=device, dtype=dtype)
                        row.update(_case(mixer, oracle, x, cfg))
                        row["status"] = "ok"
                    except (AssertionError, ValueError) as error:
                        row.update(status="mismatch", reason=str(error)[:600])
                    except torch.cuda.OutOfMemoryError:
                        if not cuda:
                            raise
                        row["status"] = "out_of_memory"
                    finally:
                        del x
                    rows.append(row)
        return dict(
            schema="coai.attention.v1", settings=asdict(cfg), torch=str(torch.__version__),
            hardware=torch.cuda.get_device_name(device) if cuda else "cpu",
            cuda=torch.version.cuda if cuda else None, threads=torch.get_num_threads(),
            timer="cuda_event" if cuda else "perf_counter_ns",
            matmul_precision=torch.get_float32_matmul_precision(), results=rows,
        )


def main(argv=None):
    """Run the same experiment from the installed CLI or a checkout."""
    parser = argparse.ArgumentParser(prog="coai-bench attention", description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=AttentionBenchmarkConfig.lengths)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--operators", nargs="+", choices=AttentionHarness.names)
    parser.add_argument("--output", type=Path)
    for key in ("batch", "width", "heads", "kv_heads", "chunk_size", "repeats", "warmup", "seed"):
        parser.add_argument("--" + key.replace("_", "-"), type=int,
                            default=getattr(AttentionBenchmarkConfig, key))
    args = vars(parser.parse_args(argv))
    output, operators = args.pop("output"), args.pop("operators")
    args["lengths"] = tuple(args["lengths"])
    if output and output.exists():
        parser.error("Choose a new output file")
    try:
        report = AttentionHarness(AttentionBenchmarkConfig(**args)).run(operators)
    except ValueError as error:
        parser.error(str(error))
    data = json.dumps(report, indent=2, allow_nan=False)
    if output:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return int(any(row["status"] != "ok" for row in report["results"]))
