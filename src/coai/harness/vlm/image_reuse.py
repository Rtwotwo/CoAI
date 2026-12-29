"""Measure per-image visual KV reuse across interleaved Llama 3.2 Vision prompts.

The visual memory layout follows Meta's multimodal reference.
https://github.com/meta-llama/llama-models/blob/main/models/llama3/multimodal/model.py

Use the same target requests in every case. Only the resident set changes.
Keep CPU tile preparation, hashing, transfers and request assembly in the
prefill timer. Report independent suffix timings and a separate end-to-end
sample. All weights and normalized images are synthetic.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ...inference import MllamaImageCache
from ...models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from .cross_benchmark import _check, _check_cache
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure
from ..kv.precision_replay import _fp32_math


def _inputs(seed, tokens):
    """Reuse two pictures, introduce one, change order and include a text row."""
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 16, 32, generator=rng)
    b = torch.randn(3, 16, 16, generator=rng)
    c = torch.randn(3, 32, 16, generator=rng)
    prior = [[a, b, [3, 4]]]
    target = [[[1], b, a, [3], c, [5]], [a, [7], b, [9]], [[6, 8]]]
    suffix = torch.randint(3, 119, (len(target), tokens), generator=rng)
    return prior, target, suffix


def _forward_counts(module, fn):
    """Count real images and padded positions with hooks outside timing."""
    calls = []

    def record(_, inputs):
        ratios = inputs[1]
        calls.append((ratios.numel(), int(ratios.count_nonzero().item())))

    hook = module.register_forward_pre_hook(record)
    try:
        result = fn()
    finally:
        hook.remove()
    return result, {
        "calls": len(calls), "canvas_slots": sum(x for x, _ in calls),
        "encoded_images": sum(x for _, x in calls),
    }


def benchmark_image_reuse(
    *, device="cpu", tokens=64, chunk_size=128, warmup=1, repeats=3, seed=232,
):
    """Compare raw, empty, partially warm and fully warm image stores.

    A new store would otherwise become fully warm after its first iteration.
    Restore the prescribed resident set outside each timed prefill. Timings
    include no hooks or comparisons. The control is a normal packed forward
    from pixels. Assert active image columns and every text layer separately.
    """
    if (type(tokens) is not int or not 2 <= tokens <= 8186 or type(chunk_size) is not int
            or chunk_size <= 0 or type(repeats) is not int or repeats <= 0
            or type(warmup) is not int or warmup < 0):
        raise ValueError("Expected 2..8186 suffix tokens, positive chunk and repeats, nonnegative warmup")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Choose CPU or an available CUDA device")
    with _fp32_math(device), torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _run(device, tokens, chunk_size, warmup, repeats, seed)


def _run(device, tokens, chunk_size, warmup, repeats, seed):
    config = AutoConfig.for_model("mllama", text_query_chunk_size=chunk_size, cross_query_chunk_size=chunk_size)
    model = AutoModelForImageTextToText.from_config(config).to(device=device, dtype=torch.float32).eval()
    for name, weight in model.named_parameters():
        if "gate" in name and weight.ndim == 1:
            weight.fill_(0.55)
    processor = MllamaProcessor(config)
    harness = MultimodalHarness(model)
    prior, rows, continuation = _inputs(seed, tokens)
    suffix = continuation.to(device)

    def pixels(requests):
        return {name: value.to(device) for name, value in processor(requests).items()}

    # A full, independent teacher-forced sequence checks the final image
    # group at every continuation position, even when no image is visible.
    full = [row + [ids] for row, ids in zip(rows, continuation.tolist(), strict=True)]
    gold = model(**pixels(full))[:, -tokens - 1:].contiguous()
    baseline = harness.prepare(pixels(rows))
    cases = {}
    for mode, expected in (("raw", 5), ("empty", 3), ("partial", 1), ("warm", 0)):
        bank = MllamaImageCache(model, max_bytes=1 << 20)
        scope = "benchmark"

        def reset():
            bank.clear()
            if mode in ("partial", "warm"):
                bank.prepare(prior, namespace=scope)
            if mode == "warm":
                bank.prepare(rows, namespace=scope)

        def prefill():
            data = pixels(rows) if mode == "raw" else bank.prepare(rows, namespace=scope)
            return harness.prepare(data)

        reset()
        before = asdict(bank.info())
        prefix, vision = _forward_counts(model.model.vision_model, prefill)
        after = asdict(bank.info())
        counts = {name: after[name] - before[name] for name in ("hits", "misses", "coalesced")}
        if vision["encoded_images"] != expected or (mode != "raw" and (
            counts["misses"] != expected or sum(counts.values()) != 5
        )):
            raise AssertionError("Unexpected image execution trace")
        if not torch.equal(prefix.cache.last_route, baseline.cache.last_route):
            raise AssertionError("The final image group changed")
        checks = _check_cache(model, prefix, baseline, suffix)
        decoded, advanced = model.decode(suffix, prefix.cache)
        checks["full_boundary_error"] = _check(prefix.logits, gold[:, 0])
        checks["full_decode_error"] = _check(decoded, gold[:, 1:])
        if advanced.memory is not prefix.cache.memory:
            raise AssertionError("A text extension replaced its visual memory")
        del decoded, advanced

        def complete():
            state = prefill()
            return model.decode(suffix, state.cache)

        def suffix_only():
            return model.decode(suffix, prefix.cache)

        # The resident set for an empty or partial trial must be reinstated
        # on *every* timed call. Warmup follows the same rule.
        def measure(fn):
            return _measure(fn, device, warmup, repeats, setup=reset)

        cases[mode] = dict(
            vision=vision, accounting=counts, checks=checks,
            resident_bytes_before=before["tensor_bytes"], resident_bytes_after=after["tensor_bytes"],
            image_kv_bytes=prefix.cache.memory.kv_bytes, text_kv_bytes=prefix.cache.kv.nbytes,
            prefill=measure(prefill), suffix=_measure(suffix_only, device, warmup, repeats),
            total=measure(complete),
        )
        del prefix

    return dict(
        model_type=config.model_type, synthetic=True, torch=str(torch.__version__),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        dtype="float32", tf32=False, threads=torch.get_num_threads(), seed=seed, tokens=tokens,
        query_chunk=chunk_size, warmup=warmup, repeats=repeats, rows=len(rows),
        final_visible_tiles=baseline.cache.last_route.sum(1).tolist(), cases=cases,
    )


def main(argv=None):
    """Run offline with a single host thread and an optional new report path."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    for name in ("tokens", "chunk-size", "warmup", "repeats", "seed"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        payload = json.dumps(benchmark_image_reuse(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
