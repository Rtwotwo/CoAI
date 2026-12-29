"""Compare prepared images with and without reuse of verified image spans.

Each fresh engine registers two CPU images, then serves two batches of
multi-image questions. The first question supplies the shared text pages
and the others use packed suffix prefill. Only projections and prepared
images survive between batches. All image starts include native delimiters.

setup_ms includes engine construction and both registrations. total_ms adds
both batches from submission through the last decode. Fixture construction,
snapshots, checks and namespace cleanup are untimed. Separate replays count
tensor payload bytes passed to block_identity, including repeated reads.

https://docs.vllm.ai/en/latest/design/mm_processing/
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...generation.prefix.profiling import profile_prefix
from ...inference import ContinuousBatcher, ContinuousLimits
from ...models import AutoConfig, AutoModelForImageTextToText
from ..kv.host_planning import _PHASES, _VISION_BYTES, _clock, _validate
from .vision_suffix import _TAILS


_ORDERS = ((0, 1, 0), (1, 0), (0, 1), (1, 0, 1))
_MEDIA = ("image", "projection", "pixel_mask", "pixel_values", "pixel_attention_mask")
_POLICIES = {"prepared": False, "spans": True}


def _prepare(family, device, length, steps, page_size, seed):
    """Build native image expansions and reserve full independent decode histories."""
    config = AutoConfig.for_model(family)
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def tokens(n):
        return torch.randint(24, 96, (n,), generator=rng, device="cpu").tolist()

    # Normalized LLaVA inputs must be square. Masked encoders pad a
    # smaller rectangle to their fixed canvas. Other fixtures accept wide inputs.
    second = (16, 32)
    if family == "llava":
        second = (16, 16)
    elif family in ("idefics3", "smolvlm"):
        second = (8, 16)
    images = [torch.rand(3, *shape, generator=rng, device="cpu", dtype=torch.float32)
              for shape in ((16, 16), second)]
    native = encode_prompts(config, [[image] for image in images])
    sizes = [p["input_ids"].size(1) for p in native]
    # InternVL and Llama 4 project each tile (including the overview) independently.
    units = [p["pixel_values"].size(0) if family in ("internvl", "llama4") else 1 for p in native]
    prefix = tokens(length)
    markers = (i for i in range(24, 96) if i not in config.media_ids)
    questions, starts, widths = {}, {}, {}
    for shift, phase in enumerate(_PHASES):
        questions[phase], starts[phase] = {}, {}
        for i, (order, tail) in enumerate(zip(_ORDERS, _TAILS, strict=True)):
            name = f"q{i}"
            # Move one text token from the first gap to the leading text
            # on the warm pass. New markers force fresh plans at equal widths.
            parts = [prefix + [next(markers)] + tokens(2 * i + shift)]
            positions = []
            offset = len(parts[0])
            for j, image in enumerate(order):
                positions.append(offset)
                gap = 2 + i - shift if j == 0 else 3
                text = tokens(tail if j == len(order) - 1 else gap)
                parts.extend((image, text))
                offset += sizes[image] + len(text)
            questions[phase][name] = parts
            starts[phase][name] = positions
            if widths.setdefault(name, offset) != offset:
                raise AssertionError("Expected equal prompt widths across phases")

    capacity = max(widths.values()) + steps
    text = config.text_config
    if capacity > text.max_position_embeddings:
        config = replace(config, text_config=replace(text, max_position_embeddings=capacity))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
    model.to(device=device, dtype=torch.float32)

    # Leave room for padded media canvases and the longest row in every
    # slot, even when the shared text alone consumes 4096 tokens.
    count = len(widths)
    pages = count * ((capacity + page_size - 1) // page_size)
    limits = ContinuousLimits(
        max_kv_bytes=pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=count, max_waiting=count, max_waiting_bytes=32 << 20,
        max_prefill_tokens=count * max(widths.values()), max_decode_tokens=count * capacity,
    )
    return model, limits, images, questions, widths, starts, units


def _run(stage, operation, device, measure, audit):
    """Keep profiling out of both timed calls and their warmups."""
    if measure:
        start = _clock(device)
        result = operation()
        return result, (_clock(device) - start) * 1000
    if audit is None:
        return operation(), 0.
    with profile_prefix("cpu") as trace:
        result = operation()
    counts = trace.fingerprint_bytes
    audit[stage] = {"fingerprint_bytes": counts,
                    "media_bytes": sum(v for k, v in counts.items() if k in _MEDIA)}
    return result, 0.


def _requests(batches, widths, matched, steps):
    """Verify the full FIFO stream, including the first question's cold prefill."""
    rows = {name: {"prompt_tokens": width, "tokens": [], "logprobs": [], "matched_tokens": []}
            for name, width in widths.items()}
    for tick, events in enumerate(batches):
        if [event.request_id for event in events] != list(widths):
            raise AssertionError(f"Unexpected requests at step {tick}")
        for i, event in enumerate(events):
            row = rows[event.request_id]
            if (event.index != tick or event.prompt_tokens != row["prompt_tokens"]
                    or event.finish_reason != ("length" if tick == steps else None)
                    or event.matched_tokens != (matched if i else 0) or not math.isfinite(event.logprob)):
                raise AssertionError(f"Unexpected history for request {event.request_id} at step {tick}")
            row["tokens"].append(event.token_id)
            row["logprobs"].append(event.logprob)
            row["matched_tokens"].append(event.matched_tokens)
    return rows


def _burst(engine, prompts, widths, units, *, length, steps, warm, measure, audit):
    device = engine.model.embedding.weight.device
    before = engine.vision_info()

    def submit():
        for name, row in prompts.items():
            engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())

    _, submit_ms = _run("submit", submit, device, measure, audit)
    first, step_ms = _run("step", engine.step, device, measure, audit)
    admission, live = engine.last_step, engine.page_info()
    remaining, decode_ms = _run("decode", lambda: [engine.step() for _ in range(steps)], device, measure, audit)

    end, pages, vision = engine.info(), engine.page_info(), engine.vision_info()
    bursts = 2 if warm else 1
    suffixes = len(widths) - 1
    matched = length // live.page_size * live.page_size
    computed = sum(widths.values()) - suffixes * matched
    if (admission.prefill_group != tuple(prompts) or admission.prefill_strategy != "packed_suffix"
            or admission.prefill_tokens != computed or live.borrowed_pages * live.page_size != suffixes * matched
            or live.logical_pages != live.active_pages + live.borrowed_pages
            or pages.cold_forwards != bursts or pages.suffix_batches != bursts
            or pages.direct_hits != bursts * suffixes or pages.suffix_rows != bursts * suffixes
            or pages.direct_columns != bursts * (computed - next(iter(widths.values())))
            or pages.copied_columns != bursts * computed or pages.restored_columns or pages.padding_columns):
        raise AssertionError("Expected one cold question and one packed suffix batch sharing all complete text pages")
    if (not engine.idle or end.completed != bursts * len(widths) or end.cancelled or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError("Expected completed questions and no live or retained KV pages")

    # The first question repeats the square image before the projection
    # cache is populated. Every later occurrence must hit the cache.
    total = sum(units[index] for order in _ORDERS for index in order)
    if warm:
        expected = replace(before, hits=before.hits + total)
    else:
        if any(v for k, v in asdict(before).items() if k != "max_bytes"):
            raise AssertionError("Expected an empty vision cache before cold questions")
        expected = replace(before, images=sum(units), tensor_bytes=vision.tensor_bytes, misses=sum(units),
                           batches=1, peak_batch_images=sum(units), coalesced=units[0],
                           hits=total - sum(units) - units[0])
    if vision != expected or not 0 < vision.tensor_bytes <= vision.max_bytes == _VISION_BYTES:
        raise AssertionError(f"Unexpected vision cache statistics {vision}")

    batches = [first, *remaining]
    return {
        "submit_ms": submit_ms, "step_ms": step_ms, "decode_ms": decode_ms,
        "elapsed_ms": submit_ms + step_ms + decode_ms,
        "prefill_strategy": admission.prefill_strategy, "matched_tokens": matched, "computed_tokens": computed,
        "generated_tokens": sum(map(len, batches)), "completed": end.completed, "cancelled": end.cancelled,
        "first_pages": asdict(live), "end_pages": asdict(pages),
        "vision_before": asdict(before), "vision": asdict(vision),
        "requests": _requests(batches, widths, matched, steps),
    }


@torch.no_grad()
def benchmark_image_spans(
    family="llama4", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
):
    """Alternate paired FP32 runs and require exact results in every replay."""
    device = _validate(family, device, length, steps, page_size, repeats, seed)
    model, limits, images, questions, widths, starts, units = _prepare(
        family, device, length, steps, page_size, seed,
    )
    options = dict(decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                   page_size=page_size, plan_on_cpu=True, share_prefix_pages=True, direct_suffix=True,
                   batch_suffix=True, batch_vision=True, vision_cache_bytes=_VISION_BYTES,
                   max_prepared_image_bytes=32 << 20)

    def replay(name, *, measure=False, audit=None):
        def create():
            return ContinuousBatcher(model, limits, **options, reuse_image_spans=_POLICIES[name])

        engine, engine_ms = _run("engine", create, device, measure, audit)

        def prepare():
            return [engine.prepare_image(image, namespace="bench") for image in images]

        handles, prepare_ms = _run("prepare", prepare, device, measure, audit)
        info = engine.prepared_image_info()
        if (info.images != len(images) or info.prepared != len(images) or info.uses or info.released
                or not 0 < info.tensor_bytes <= info.max_bytes == options["max_prepared_image_bytes"]):
            raise AssertionError("Unexpected prepared image accounting after setup")
        pair = {"engine_ms": engine_ms, "prepare_ms": prepare_ms, "setup_ms": engine_ms + prepare_ms,
                "prepared_before": asdict(info)}
        for phase, rows in questions.items():
            prompts = {key: [handles[p] if isinstance(p, int) else p.copy() for p in parts]
                       for key, parts in rows.items()}
            pair[phase] = _burst(engine, prompts, widths, units, length=length, steps=steps, warm=phase == "warm",
                                 measure=measure, audit=None if audit is None else audit.setdefault(phase, {}))
            info = replace(info, uses=info.uses + sum(map(len, _ORDERS)))
            if engine.prepared_image_info() != info:
                raise AssertionError(f"Unexpected prepared image use during {phase} questions")
            pair[phase]["prepared"] = asdict(info)
        if pair["warm"]["vision_before"] != pair["cold"]["vision"]:
            raise AssertionError("Expected retained projections before warm questions")
        pair["total_ms"] = pair["setup_ms"] + sum(pair[p]["elapsed_ms"] for p in _PHASES)
        cleared = replace(engine.vision_info(), images=0, tensor_bytes=0)
        if engine.clear_namespace("bench") or engine.vision_info() != cleared:
            raise AssertionError("Expected namespace cleanup to release vision projections")
        after = engine.prepared_image_info()
        if after != replace(info, images=0, tensor_bytes=0, released=len(handles)):
            raise AssertionError("Expected namespace cleanup to release prepared images")
        pair["prepared_after_clear"] = asdict(after)
        pair["vision_after_clear"] = asdict(cleared)
        return pair

    reference = replay("prepared")
    errors = dict.fromkeys(_POLICIES, 0.)

    def check(name, pair):
        for phase in _PHASES:
            expected = reference[phase]["requests"]
            actual = pair[phase]["requests"]
            if list(actual) != list(expected):
                raise AssertionError(f"Request order differs for {phase} questions")
            for key, row in actual.items():
                baseline = expected[key]
                scores = zip(row["logprobs"], baseline["logprobs"], strict=True)
                error = max(abs(score - target) for score, target in scores)
                errors[name] = max(errors[name], error)
                if row != baseline:
                    raise AssertionError(f"Outputs differ for {phase} request {key}")
            for key in ("first_pages", "end_pages", "vision", "prepared"):
                if pair[phase][key] != reference[phase][key]:
                    raise AssertionError(f"Different {key} statistics for {phase} questions")

    check("spans", replay("spans"))
    samples = {name: [] for name in _POLICIES}
    order = list(samples)
    for _ in range(repeats):
        for name in order:
            pair = replay(name, measure=True)
            check(name, pair)
            samples[name].append(pair)
        order.reverse()

    measurements, audit = {}, {}
    for name, items in samples.items():
        audit[name] = {}
        check(name, replay(name, audit=audit[name]))
        if not audit[name]["prepare"]["media_bytes"]:
            raise AssertionError("Expected media fingerprinting during image preparation")
        medians = {key: median(pair[key] for pair in items)
                   for key in ("engine_ms", "prepare_ms", "setup_ms", "total_ms")}
        for phase in _PHASES:
            records = audit[name][phase]
            if bool(records["submit"]["media_bytes"]) == _POLICIES[name]:
                raise AssertionError(f"Unexpected media fingerprinting during {name} {phase} submissions")
            if records["step"]["media_bytes"] or records["decode"]["media_bytes"]:
                raise AssertionError("Unexpected media fingerprinting after submission")
            medians[phase] = {key: median(pair[phase][key] for pair in items)
                              for key in ("submit_ms", "step_ms", "decode_ms", "elapsed_ms")}
        measurements[name] = {**options, "reuse_image_spans": _POLICIES[name], "medians": medians, "samples": items}

    return {
        "schema": "coai.image_spans.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "prompt_tokens": widths, "suffixes": list(_TAILS),
        "image_order": {key: list(order) for key, order in zip(widths, _ORDERS, strict=True)},
        "media_starts": starts, "images": sum(map(len, _ORDERS)), "unique_images": len(images),
        "image_shapes": [list(image.shape) for image in images], "projection_units": units,
        "steps": steps, "page_size": page_size,
        "max_position_embeddings": model.config.text_config.max_position_embeddings,
        "limits": asdict(limits), "bytes_per_token": kv_bytes_per_token(model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": errors,
        "measurements": measurements, "fingerprint_audit": audit,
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
        result = benchmark_image_spans(**args)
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
