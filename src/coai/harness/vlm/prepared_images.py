"""Compare raw CPU images and reusable prepared images in packed edits.

Each sample uses a fresh engine. prepare_ms covers both unique images once
(zero for raw). Each burst measures four CPU submissions (submit_ms), their
first shared step (step_ms) and the whole burst through cancellation and
decode (elapsed_ms). total_ms adds preparation and both burst durations.
Parent priming, input cloning, statistics and validation are untimed.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, kv_bytes_per_token
from ...inference import ContinuousBatcher
from coai.harness.kv import packed_suffix
from coai.harness.vlm import vision_suffix
from ..kv.host_planning import _VISION_BYTES, _check_vision, _clock, _validate


def _burst(engine, rows, markers, widths, handles, *, steps, warm, clock):
    """Prime a live text parent, then time one packed admission and its decode."""
    parent, *names = rows
    edits = {}
    for i, (name, marker) in enumerate(zip(names, markers, strict=True)):
        text, pixels, tail = rows[name]
        image = handles[i % len(handles)] if handles else pixels.clone()
        edits[name] = [text[:-1] + [marker], image, tail.copy()]
    engine.submit(parent, [rows[parent][0].copy()], namespace="bench",
                  max_new_tokens=max(3, steps + 1), stop_token_ids=())
    prime = engine.step()
    if engine.info().active != 1 or engine.last_step.prefill_tokens != widths[parent]:
        raise AssertionError("Expected a live text parent before edit submission")
    before = engine.vision_info()

    start = clock()
    for name, row in edits.items():
        engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())
    submitted = clock()
    first = engine.step()
    admitted = clock()

    iteration, live = engine.last_step, engine.page_info()
    resumed = clock()
    cancelled = engine.cancel(parent)
    remaining = [engine.step() for _ in range(steps)]
    finished = clock()

    end, pages, vision = engine.info(), engine.page_info(), engine.vision_info()
    _check_vision(before, vision, warm)
    bursts = 2 if warm else 1
    matched = (widths[parent] - 1) // live.page_size * live.page_size
    computed = sum(widths[name] - matched for name in edits)
    if (iteration.prefill_group != tuple(edits) or iteration.prefill_strategy != "packed_suffix"
            or iteration.prefill_tokens != computed
            or live.borrowed_pages * live.page_size != len(edits) * matched
            or pages.suffix_batches != bursts or pages.direct_hits != bursts * len(edits)
            or pages.direct_columns != bursts * computed or pages.restored_columns or pages.padding_columns):
        raise AssertionError("Expected one packed admission sharing all complete text pages per burst")
    if (not cancelled or not engine.idle or end.completed != bursts * len(edits) or end.cancelled != bursts
            or end.waiting_bytes or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError("Expected all edits to finish and all KV pages to be released")
    batches = [prime, first, *remaining]
    return {
        "submit_ms": (submitted - start) * 1000, "step_ms": (admitted - submitted) * 1000,
        "elapsed_ms": ((admitted - start) + (finished - resumed)) * 1000,
        "prefill_strategy": iteration.prefill_strategy, "matched_tokens": matched,
        "computed_tokens": computed, "generated_tokens": sum(map(len, batches)),
        "completed": end.completed, "cancelled": end.cancelled,
        "first_pages": asdict(live), "end_pages": asdict(pages),
        "vision_before": asdict(before), "vision": asdict(vision),
        "requests": packed_suffix._requests(batches, widths, matched, steps),
    }


@torch.no_grad()
def benchmark_prepared_images(
    family="llama4", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
):
    """Warm both policies on one FP32 model and alternate their timed replays."""
    device = _validate(family, device, length, steps, page_size, repeats, seed)
    model, rows, widths, limits = vision_suffix._prepare(family, seed, length, steps, page_size, device)
    parent, *edits = rows.values()
    cold = [row[0][-1] for row in edits]
    used = {*model.config.media_ids, *cold, parent[0][-1]}
    markers = {"cold": cold, "warm": [i for i in range(24, 96) if i not in used][:len(edits)]}
    # The vision suffix workload alternates the same two CPU images in each burst.
    images = [row[1] for row in edits[:2]]
    budgets = {"raw": 0, "prepared": 32 << 20}
    options = dict(decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                   page_size=page_size, plan_on_cpu=True, share_prefix_pages=True, direct_suffix=True,
                   batch_suffix=True, batch_vision=True, vision_cache_bytes=_VISION_BYTES)

    def replay(name, *, measure=False):
        def clock():
            return _clock(device) if measure else 0.

        engine = ContinuousBatcher(model, limits, **options, max_prepared_image_bytes=budgets[name])
        handles = []
        prepare_ms = 0.
        if budgets[name]:
            start = clock()
            handles = [engine.prepare_image(image, namespace="bench") for image in images]
            prepare_ms = (clock() - start) * 1000

        info = engine.prepared_image_info()
        if (info.max_bytes != budgets[name] or info.images != len(handles) or info.prepared != len(handles)
                or info.uses or info.released
                or not 0 <= info.tensor_bytes <= info.max_bytes or bool(info.tensor_bytes) != bool(handles)):
            raise AssertionError("Unexpected prepared image accounting after setup")
        pair = {"prepare_ms": prepare_ms, "prepared_before": asdict(info)}
        for phase, tokens in markers.items():
            burst = _burst(engine, rows, tokens, widths, handles,
                           steps=steps, warm=phase == "warm", clock=clock)
            info = replace(info, uses=info.uses + len(edits)) if handles else info
            if engine.prepared_image_info() != info:
                raise AssertionError(f"Unexpected prepared image use during {phase} edits")
            pair[phase] = {**burst, "prepared": asdict(info)}
        if pair["warm"]["vision_before"] != pair["cold"]["vision"]:
            raise AssertionError("Expected the same retained projections before warm edits")
        pair["total_ms"] = prepare_ms + pair["cold"]["elapsed_ms"] + pair["warm"]["elapsed_ms"]

        cleared = replace(engine.vision_info(), images=0, tensor_bytes=0)
        if engine.clear_namespace("bench") or engine.vision_info() != cleared:
            raise AssertionError("Expected namespace cleanup to release all vision projections")
        after = engine.prepared_image_info()
        if after != replace(info, images=0, tensor_bytes=0, released=len(handles)):
            raise AssertionError("Expected namespace cleanup to release all prepared images")
        pair["prepared_after_clear"] = asdict(after)
        return pair

    reference = replay("raw")
    errors = dict.fromkeys(budgets, 0.)

    def check(name, pair):
        for phase in markers:
            error = packed_suffix._check(pair[phase], reference[phase])
            errors[name] = max(errors[name], error)

    check("prepared", replay("prepared"))
    samples = {name: [] for name in errors}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            pair = replay(name, measure=True)
            check(name, pair)
            samples[name].append(pair)
        order.reverse()

    measurements = {}
    for name, items in samples.items():
        medians = {key: median(pair[key] for pair in items) for key in ("prepare_ms", "total_ms")}
        for phase in markers:
            medians[phase] = {key: median(pair[phase][key] for pair in items)
                              for key in ("submit_ms", "step_ms", "elapsed_ms")}
        measurements[name] = {
            **options, "max_prepared_image_bytes": budgets[name], "prepared_images": bool(budgets[name]),
            "medians": medians, "samples": items,
        }

    return {
        "schema": "coai.prepared_images.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "suffixes": list(vision_suffix._TAILS), "prompt_tokens": widths,
        "media_start": length + 1, "edit_markers": markers,
        "images": len(edits), "unique_images": len(images),
        "image_shapes": [list(row[1].shape) for row in edits], "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors, "measurements": measurements,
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
        result = benchmark_prepared_images(**args)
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
