"""Compare restored and direct paged prefill after editing a question.

Prime a live image prompt outside the measurement. Both intervals start
at submission of the edit. The first ends after admission and the first
token, including one decode of the original. The total also includes
cancellation and all remaining tokens of the edit. Both CUDA peaks measure
extra allocated bytes above the live model, primed request and fixed pool.
Use a dedicated process when resetting peak counters.

https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoModelForImageTextToText
from .prefill_benchmark import _workload


def _prepare(family, seed, length, suffix, images, steps, page_size, device):
    """Size both reservations from the processor's combined image and text width."""
    model, rows = _workload(family, seed, (length,) * images)
    row = [image for image, _ in rows] + [rows[0][1]]
    prompt, = encode_prompts(model.config, [row])
    width = prompt["input_ids"].size(1)
    # The original must survive its second token even for a one-step edit.
    context = width + max(steps, 2)
    text = model.config.text_config
    if context > text.max_position_embeddings:
        config = replace(model.config, text_config=replace(text, max_position_embeddings=context))
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            model = AutoModelForImageTextToText.from_config(config).eval()
    (plan,), _ = model.plan_prefix(prompt, page_size)
    media_end = max(block.stop for block in plan.blocks if block.kind == "image")
    # A page touching the first edited native block can miss even when
    # its own tokens are unchanged. Keep all media in reusable full pages.
    unchanged = max(block.stop for block in plan.blocks if block.stop <= width - suffix)
    if unchanged // page_size * page_size < media_end:
        raise ValueError("Use a longer unchanged prefix or a smaller page size to match all images")
    model.to(device=device, dtype=torch.float32)
    pages = (context + page_size - 1) // page_size
    queued = sum(t.numel() * t.element_size() for t in prompt.values())
    limits = ContinuousLimits(
        max_kv_bytes=2 * pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=2, max_waiting=1, max_waiting_bytes=queued,
        max_prefill_tokens=width, max_decode_tokens=context,
    )
    return model, row, width, media_end, limits


def _requests(batches, width, matched, steps):
    """Validate delivery through cancellation, including every emitted score."""
    rows = {name: {"prompt_tokens": width, "tokens": [], "logprobs": [], "matched_tokens": []}
            for name in ("original", "edited")}
    for tick, batch in enumerate(batches):
        expected = ["original"] if tick == 0 else ["original", "edited"] if tick == 1 else ["edited"]
        if [event.request_id for event in batch] != expected:
            raise AssertionError(f"Unexpected requests at step {tick}")
        for event in batch:
            name = event.request_id
            row = rows[name]
            terminal = name == "edited" and tick == steps + 1
            if (event.index != len(row["tokens"]) or event.prompt_tokens != width
                    or event.finish_reason != ("length" if terminal else None)
                    or event.matched_tokens != (matched if name == "edited" else 0)):
                raise AssertionError(f"Unexpected history for request {name} at step {tick}")
            if not math.isfinite(event.logprob):
                raise AssertionError(f"Non-finite log probability for request {name}")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
            row["matched_tokens"].append(event.matched_tokens)
    return rows


def _start(device, measure):
    """Reset the peak once, after the original holds its live pages."""
    baseline = None
    if measure and device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    return (perf_counter() if measure else None), baseline


def _reading(device, start, baseline):
    """Read elapsed time and the cumulative peak from the same origin."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if start is None:
        return None, None
    elapsed = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) - baseline if baseline is not None else None
    return elapsed, peak


def _trace(model, row, width, media_end, limits, *, backend, direct, suffix, steps, page_size, measure):
    """Replay on a fresh pool. Preparation, cloning and the cold call are untimed."""
    device = model.embedding.weight.device
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=page_size,
                               share_prefix_pages=True, direct_suffix=direct)
    pool_bytes = engine.pool_bytes
    if pool_bytes != limits.max_kv_bytes:
        raise AssertionError("Expected the same complete page-aligned pool for both policies")
    *images, question = row
    edited = question[:-suffix] + [50 if token != 50 else 51 for token in question[-suffix:]]
    original = [image.clone() for image in images] + [question.copy()]
    replay = [image.clone() for image in images] + [edited]
    engine.submit("original", original, namespace="bench", max_new_tokens=max(3, steps + 1), stop_token_ids=())
    prime = engine.step()
    if engine.info().active != 1 or engine.last_step.prefill_tokens != width:
        raise AssertionError("Expected a live cold prompt before replay")

    start, baseline = _start(device, measure)
    engine.submit("edited", replay, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    first = engine.step()
    first_ms, first_peak = _reading(device, start, baseline)
    computed = engine.last_step.prefill_tokens
    pages = engine.page_info()
    live = engine.info()
    if not engine.cancel("original"):
        raise AssertionError("Expected to cancel the active original after replay admission")
    remaining = [engine.step() for _ in range(steps)]
    elapsed, peak = _reading(device, start, baseline)

    if live.active != 2 or live.waiting or live.waiting_bytes or live.resident_bytes:
        raise AssertionError("Expected both prompts to be live at replay admission")
    end, final = engine.info(), engine.page_info()
    if (not engine.idle or end.completed != 1 or end.cancelled != 1 or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or final.active_pages or final.borrowed_pages or final.idle_pages):
        raise AssertionError("Expected one cancellation and one completed edit with all pages released")
    matched = first[-1].matched_tokens
    if not media_end <= matched <= width - suffix or matched + computed != width:
        raise AssertionError("Expected a partial hit covering all images and only unchanged positions")
    for snapshot in (pages, final):
        if (snapshot.cold_forwards != 1 or snapshot.full_hits or snapshot.partial_hits != 1
                or snapshot.direct_hits != int(direct)
                or snapshot.direct_columns != (computed if direct else 0)
                or snapshot.restored_columns != (0 if direct else matched)):
            raise AssertionError("Inconsistent partial hit or suffix work counters")
    unit = kv_bytes_per_token(model)
    if (pages.active_pages + pages.borrowed_pages != pages.logical_pages
            or pages.active_pages * page_size * unit != live.active_kv_bytes
            or (2 * width + 1 - pages.borrowed_pages * page_size) * unit != live.used_kv_bytes):
        raise AssertionError("Inconsistent live page accounting")
    batches = [prime, first, *remaining]
    return {
        "elapsed_ms": elapsed, "first_step_ms": first_ms, "baseline_bytes": baseline,
        "first_incremental_peak_bytes": first_peak, "incremental_peak_bytes": peak,
        "pool_bytes": pool_bytes, "active_kv_bytes": live.active_kv_bytes,
        "used_kv_bytes": live.used_kv_bytes, "resident_bytes": live.resident_bytes,
        "matched_tokens": matched, "computed_tokens": computed,
        "restored_columns": pages.restored_columns, "direct_columns": pages.direct_columns,
        "first_pages": asdict(pages), "end_pages": asdict(final),
        "generated_tokens": sum(map(len, batches)), "completed": end.completed, "cancelled": end.cancelled,
        "requests": _requests(batches, width, matched, steps),
    }


def _check(sample, reference):
    """Compare each warm or measured run with the restored warmup."""
    difference = 0.
    for name, row in sample["requests"].items():
        expected = reference["requests"][name]
        if row["matched_tokens"] != expected["matched_tokens"]:
            raise AssertionError(f"Prefix matches differ for request {name}")
        if row["tokens"] != expected["tokens"]:
            raise AssertionError(f"Greedy tokens differ from restored prefill for request {name}")
        scores = torch.tensor(row["logprobs"], dtype=torch.float32)
        target = torch.tensor(expected["logprobs"], dtype=torch.float32)
        torch.testing.assert_close(scores, target, atol=3e-5, rtol=3e-5,
                                   msg=lambda msg: f"Logprobs differ for request {name}\n{msg}")
        difference = max(difference, float((scores - target).abs().max()))
    return difference


def _summary(backend, direct, samples):
    def peak(key):
        return max((s[key] for s in samples if s[key] is not None), default=None)

    return {
        "decode_backend": backend, "share_prefix_pages": True, "direct_suffix": direct,
        "median_first_step_ms": median(s["first_step_ms"] for s in samples),
        "median_elapsed_ms": median(s["elapsed_ms"] for s in samples),
        "peak_first_incremental_bytes": peak("first_incremental_peak_bytes"),
        "peak_incremental_bytes": peak("incremental_peak_bytes"),
        "samples": samples,
    }


@torch.no_grad()
def benchmark_paged_suffix(
    family="llama4", *, device="cpu", length=256, suffix=13, images=1, steps=3,
    page_size=16, repeats=3, seed=314,
):
    """Warm both policies on one seeded FP32 model, then alternate fresh engines.

    length and suffix count question tokens. The last suffix tokens change.
    Native block boundaries can make computed_tokens larger than suffix.
    Each edit emits its admission token followed by steps decode tokens.
    """
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("Expected a positive question length up to 4096")
    if type(suffix) is not int or not 1 <= suffix <= length:
        raise ValueError("Expected a positive edited suffix no longer than the question")
    if type(images) is not int or images not in (1, 2):
        raise ValueError("Expected one or two images")
    if type(page_size) is not int or not 1 <= page_size < 2**30:
        raise ValueError("Expected a positive integer page size below 2**30")
    if any(type(n) is not int or n < 1 for n in (steps, repeats)):
        raise ValueError("Expected positive integer steps and repeats")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or available CUDA")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError("Select CPU or available CUDA")

    model, row, width, media_end, limits = _prepare(family, seed, length, suffix, images, steps, page_size, device)
    backend = "paged_cuda" if device.type == "cuda" else "paged"

    def replay(name, *, measure):
        return _trace(model, row, width, media_end, limits, backend=backend, direct=name == "direct",
                      suffix=suffix, steps=steps, page_size=page_size, measure=measure)

    reference = replay("restored", measure=False)
    errors = {"restored": 0., "direct": _check(replay("direct", measure=False), reference)}
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            sample = replay(name, measure=True)
            errors[name] = max(errors[name], _check(sample, reference))
            samples[name].append(sample)
        order.reverse()
    return {
        "schema": "coai.paged_suffix.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "suffix": suffix, "images": images, "prompt_tokens": width,
        "media_end": media_end, "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": {name: _summary(backend, name == "direct", items) for name, items in samples.items()},
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="number of question tokens")
    parser.add_argument("--suffix", type=int, default=argparse.SUPPRESS, help="number of edited text tokens")
    parser.add_argument("--images", type=int, choices=(1, 2), default=argparse.SUPPRESS)
    for flag in ("steps", "page-size", "repeats", "seed"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark_paged_suffix(**args)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(result, allow_nan=False, indent=2)
    if path:
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data + "\n")
        except OSError as exc:
            parser.error(str(exc))
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
