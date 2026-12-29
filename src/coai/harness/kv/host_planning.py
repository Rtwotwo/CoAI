"""Compare model-device and host prefix planning for packed image edits.

Each fresh engine runs cold and warm bursts over the same text parent.
Re-prime the parent outside each clock so only vision projections persist.
submit_ms covers four submissions, step_ms their first shared admission,
and elapsed_ms both intervals plus parent cancellation and remaining decode.
Work counters, including completed and cancelled, accumulate within a pair.
The transfer audit counts explicit ATen copy payloads in separate untimed
replays of the four submissions and the admission step.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, kv_bytes_per_token
from ...inference import ContinuousBatcher
from coai.harness.kv import packed_suffix
from coai.harness.vlm import vision_suffix
from .prefix_planning import TransferProbe


_VISION_BYTES = 1 << 20
_PHASES = ("cold", "warm")


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _check_vision(before, after, warm):
    """Require exactly two resident images and no new tower work on reuse."""
    if after.max_bytes != _VISION_BYTES or not 0 < after.tensor_bytes <= _VISION_BYTES:
        raise AssertionError("Expected bounded vision retention")
    if warm:
        expected = replace(before, hits=before.hits + 4)
    else:
        if any(value for key, value in asdict(before).items() if key != "max_bytes"):
            raise AssertionError("Expected an empty vision cache before cold edits")
        expected = replace(before, images=2, tensor_bytes=after.tensor_bytes, misses=2,
                           coalesced=2, batches=1, peak_batch_images=2)
    if after != expected:
        raise AssertionError(f"Unexpected vision cache statistics {after}")


def _burst(engine, rows, markers, widths, *, steps, warm, measure, audit):
    """Keep prompt cloning, parent setup and transfer instrumentation off the clocks."""
    device = engine.model.embedding.weight.device
    parent, *names = rows
    edits = {}
    for name, marker in zip(names, markers, strict=True):
        text, pixels, tail = rows[name]
        edits[name] = [text[:-1] + [marker], pixels.clone(), tail.copy()]
    engine.submit(parent, [rows[parent][0].copy()], namespace="bench",
                  max_new_tokens=max(3, steps + 1), stop_token_ids=())
    prime = engine.step()
    if engine.info().active != 1 or engine.last_step.prefill_tokens != widths[parent]:
        raise AssertionError("Expected a live text parent before edit submission")
    before = engine.vision_info()

    def submit():
        for name, row in edits.items():
            engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())

    if measure:
        start = _clock(device)
        submit()
        submitted = _clock(device)
        first = engine.step()
        admitted = _clock(device)
    elif audit is not None:
        with TransferProbe() as submissions:
            submit()
        with TransferProbe() as admission:
            first = engine.step()
        audit.update(submit=submissions.report(), step=admission.report())
    else:
        submit()
        first = engine.step()

    iteration = engine.last_step
    live = engine.page_info()
    if not engine.cancel(parent):
        raise AssertionError("Expected to cancel the parent after admission")
    remaining = [engine.step() for _ in range(steps)]
    timing = {}
    if measure:
        finished = _clock(device)
        timing = {"submit_ms": (submitted - start) * 1000, "step_ms": (admitted - submitted) * 1000,
                  "elapsed_ms": (finished - start) * 1000}

    end, pages, vision = engine.info(), engine.page_info(), engine.vision_info()
    _check_vision(before, vision, warm)
    bursts = 2 if warm else 1
    count = len(edits)
    matched = (widths[parent] - 1) // live.page_size * live.page_size
    computed = sum(widths[name] - matched for name in edits)
    if (iteration.prefill_group != tuple(edits) or iteration.prefill_strategy != "packed_suffix"
            or iteration.prefill_tokens != computed or live.borrowed_pages * live.page_size != count * matched
            or live.active_pages + live.borrowed_pages != live.logical_pages
            or live.logical_pages != live.capacity_pages or live.idle_pages):
        raise AssertionError("Expected one packed admission sharing all complete text pages")
    if (pages.full_hits or pages.cold_forwards != bursts or pages.suffix_batches != bursts
            or pages.partial_hits != bursts * count or pages.direct_hits != bursts * count
            or pages.suffix_rows != bursts * count or pages.direct_columns != bursts * computed
            or pages.copied_columns != bursts * (widths[parent] + computed)
            or pages.restored_columns or pages.padding_columns or pages.cold_batches or pages.batched_rows
            or pages.evictions):
        raise AssertionError("Inconsistent shared page work")
    if (not engine.idle or end.completed != bursts * count or end.cancelled != bursts
            or end.waiting_bytes or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError("Expected all edits to finish and all KV pages to be released")
    batches = [prime, first, *remaining]
    return {
        **timing, "prefill_strategy": iteration.prefill_strategy, "matched_tokens": matched,
        "computed_tokens": computed, "generated_tokens": sum(map(len, batches)),
        "completed": end.completed, "cancelled": end.cancelled,
        "first_pages": asdict(live), "end_pages": asdict(pages),
        "vision_before": asdict(before), "vision": asdict(vision),
        "requests": packed_suffix._requests(batches, widths, matched, steps),
    }


def _validate(family, device, length, steps, page_size, repeats, seed):
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("Expected a positive shared text length up to 4096")
    if type(page_size) is not int or not 1 <= page_size <= length:
        raise ValueError("Choose a positive page size that fits in the shared text prefix")
    if any(type(n) is not int or n < 1 for n in (steps, repeats)):
        raise ValueError("Expected positive integer steps and repeats")
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("Expected a valid integer seed")
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("Select CPU or available CUDA") from exc
    if device.type == "cpu":
        return device
    if (device.type != "cuda" or not torch.cuda.is_available()
            or device.index is not None and device.index >= torch.cuda.device_count()):
        raise ValueError("Select CPU or available CUDA")
    return device


@torch.no_grad()
def benchmark_host_planning(
    family="llama4", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
):
    """Warm both policies, alternate timed pairs and audit both on fresh engines."""
    device = _validate(family, device, length, steps, page_size, repeats, seed)
    model, rows, widths, limits = vision_suffix._prepare(family, seed, length, steps, page_size, device)
    parent, *edits = rows.values()
    cold = [row[0][-1] for row in edits]
    used = {*model.config.media_ids, *cold, parent[0][-1]}
    markers = {"cold": cold, "warm": [i for i in range(24, 96) if i not in used][:len(edits)]}
    options = dict(decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                   page_size=page_size, share_prefix_pages=True, direct_suffix=True,
                   batch_suffix=True, batch_vision=True, vision_cache_bytes=_VISION_BYTES)

    def replay(name, *, measure=False, audit=None):
        engine = ContinuousBatcher(model, limits, **options, plan_on_cpu=name == "host")
        pair = {}
        for phase in _PHASES:
            pair[phase] = _burst(engine, rows, markers[phase], widths, steps=steps,
                                 warm=phase == "warm", measure=measure,
                                 audit=None if audit is None else audit[phase])
            if audit is not None and name == "host" and any(audit[phase]["submit"].values()):
                raise AssertionError(f"Unexpected host submit transfers during {phase} edits")
        if pair["warm"]["vision_before"] != pair["cold"]["vision"]:
            raise AssertionError("Expected the same retained projections before warm edits")
        cleared = replace(engine.vision_info(), images=0, tensor_bytes=0)
        if engine.clear_namespace("bench") or engine.vision_info() != cleared:
            raise AssertionError("Expected namespace cleanup to release all vision projections")
        return pair

    reference = replay("device")
    errors = {"device": 0., "host": 0.}

    def check(name, pair):
        for phase in _PHASES:
            error = packed_suffix._check(pair[phase], reference[phase])
            errors[name] = max(errors[name], error)

    check("host", replay("host"))
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            pair = replay(name, measure=True)
            check(name, pair)
            samples[name].append(pair)
        order.reverse()

    audit = {name: {phase: {} for phase in _PHASES} for name in errors}
    measurements = {}
    for name, items in samples.items():
        check(name, replay(name, audit=audit[name]))
        medians = {
            phase: {key: median(pair[phase][key] for pair in items)
                    for key in ("submit_ms", "step_ms", "elapsed_ms")}
            for phase in _PHASES
        }
        measurements[name] = {**options, "plan_on_cpu": name == "host", "medians": medians, "samples": items}

    return {
        "schema": "coai.host_planning.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "suffixes": list(vision_suffix._TAILS), "prompt_tokens": widths,
        "media_start": length + 1, "edit_markers": markers, "images": len(edits), "unique_images": 2,
        "image_shapes": [list(row[1].shape) for row in edits], "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": measurements, "transfer_audit": audit,
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=argparse.SUPPRESS, help="shared text tokens")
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
        result = benchmark_host_planning(**args)
        data = json.dumps(result, allow_nan=False, indent=2)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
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
