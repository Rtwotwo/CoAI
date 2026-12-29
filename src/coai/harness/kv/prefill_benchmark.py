"""Measure image/text admission, prompt latency and KV residency for one burst.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html

Every path processes the same burst from an empty store followed by one
replay. A repeated burst can still miss under pressure. Profile only in a
dedicated process. CUDA peak resets affect other users of the same device.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median

import torch

from ...models import AutoConfig, AutoModelForImageTextToText
from .prefill import PrefillRunner, kv_bytes_per_token
from .prefill_inputs import PREFILL_FAMILIES, encode_prompts
from .prefill_plan import PrefillLimits


def _workload(family, seed, lengths):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval()
        rows = []
        for i, n in enumerate(lengths):
            width = 32 if family in ("llama4", "llava_next", "mistral3", "ministral3_vl") and i % 3 == 0 else 16
            image = torch.rand(3, 16, width)
            question = torch.randint(24, 96, (n,)).tolist()
            rows.append([image, question])
        return model, rows


def _audit(model, rows):
    """Check logits, layer KV, rotary cursor and two appended text tokens."""
    prompts = encode_prompts(model.config, rows)
    device = model.embedding.weight.device
    errors = {"prefill": 0., "suffix": 0., "kv": 0.}
    suffix = torch.tensor([[37, 38]], device=device)
    checked = []

    def compare(name, actual, expected):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        errors[name] = max(errors[name], (expected - actual).abs().max().item())

    def consume(index, logits, cache):
        raw = {k: v.to(device) for k, v in prompts[index].items()}
        expected, reference = model.prefill(**raw)
        compare("prefill", logits, expected)
        torch.testing.assert_close(cache.key_mask, reference.key_mask)
        torch.testing.assert_close(cache.next_position, reference.next_position)
        for left, right in zip(cache.kv.layers, reference.kv.layers, strict=True):
            for key in ("key", "value"):
                compare("kv", left[key], right[key])
        actual, _ = model.decode(suffix, cache)
        wanted, _ = model.decode(suffix, reference)
        compare("suffix", actual, wanted)
        checked.append(index)

    return consume, checked, errors


def _summarize(samples):
    return {
        "median_elapsed_ms": median(s.elapsed_ms for s in samples),
        "median_ready_ms": median(row.ready_ms for s in samples for row in s.requests),
        "worst_ready_ms": max(row.ready_ms for s in samples for row in s.requests),
        "peak_incremental_bytes": max((g.incremental_peak_bytes for s in samples for g in s.groups
                                       if g.incremental_peak_bytes is not None), default=None),
        "samples": [s.to_dict() for s in samples],
    }


@torch.no_grad()
def benchmark_prefill(
    family="llama4", *, device="cpu", lengths=(12, 96, 16, 88, 14, 104, 10, 80),
    batch_size=4, max_kv_bytes=2 << 20, resident_bytes=1 << 20,
    max_bypass=4, repeats=3, seed=314, max_forward_tokens=None,
):
    """Compare paired FIFO, length-aware serial and batched cache traversals."""
    if family not in PREFILL_FAMILIES:
        raise ValueError("Expected a supported image-to-text family")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or available CUDA")
    if not lengths or any(type(x) is not int or not 1 <= x <= 4096 for x in lengths):
        raise ValueError("Expected positive question lengths up to 4096")
    if any(type(n) is not int or n < 1 for n in (repeats, resident_bytes)):
        raise ValueError("Expected positive repeats and resident bytes")
    limits = PrefillLimits(max_kv_bytes, max_batch_size=batch_size, max_bypass=max_bypass)
    model, rows = _workload(family, seed, lengths)
    model.to(device)
    variants = {
        "fifo_serial": PrefillRunner(model, replace(limits, max_bypass=0), resident_bytes=resident_bytes,
                                     batch_dense=False),
        "planned_serial": PrefillRunner(model, limits, resident_bytes=resident_bytes, batch_dense=False),
        "planned_batch": PrefillRunner(model, limits, resident_bytes=resident_bytes,
                                       max_forward_tokens=max_forward_tokens),
    }
    # Compare every policy with independent singletons before timing. Each
    # audit also warms the complete cold and repeated paths for that policy.
    audit = {}
    words = None
    for name, runner in variants.items():
        consume, checked, errors = _audit(model, rows)
        for _ in range(2):
            report = runner.run(rows, namespace="bench", consume=consume)
            if words is None:
                words = report.first_tokens
            if words != report.first_tokens or sorted(checked) != list(range(len(rows))):
                raise AssertionError("Incomplete or inconsistent prefill audit")
            checked.clear()
        audit[name] = errors
        runner.clear()
    samples = {key: {"cold": [], "replay": []} for key in variants}
    order = list(variants)
    for _ in range(repeats):
        for name in order:
            runner = variants[name]
            for stage in ("cold", "replay"):
                result = runner.run(rows, namespace="bench", measure_peak=True)
                if result.first_tokens != words:
                    raise AssertionError("Timed prefill changed the first text token")
                samples[name][stage].append(result)
            runner.clear()
        order = order[1:] + order[:1]
    return {
        "schema": "coai.prefill.v1", "family": family, "seed": seed, "torch": str(torch.__version__),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": str(model.embedding.weight.dtype), "synthetic": True, "question_lengths": list(lengths),
        "limits": asdict(limits), "resident_bytes": resident_bytes, "bytes_per_token": kv_bytes_per_token(model),
        "repeats": repeats, "audit_max_abs": audit, "max_forward_tokens": max_forward_tokens,
        "measurements": {key: {stage: _summarize(items) for stage, items in record.items()}
                         for key, record in samples.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=argparse.SUPPRESS)
    for flag in ("max-kv-bytes", "resident-bytes", "max-bypass", "batch-size", "repeats", "seed",
                 "max-forward-tokens"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    kwargs = vars(parser.parse_args(argv))
    path = kwargs.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = benchmark_prefill(**kwargs)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(report, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as out:
            out.write(data + "\n")
    print(data)
    return 0
