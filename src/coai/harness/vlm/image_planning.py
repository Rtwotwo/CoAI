"""Compare private and shared CPU queues for registered multi-image prompts.

Each fresh engine registers two images, submits four questions sharing text
pages, then runs suffix prefill and paged decode. total_ms sums these
stages including registration. Engine construction, fixture preparation,
snapshots and cleanup are untimed. waiting_bytes counts queue tensors alone.
retained_host_bytes adds the registry once. The separate submission audit
counts new media join tensors including geometry, excluding snapshot clones.
Its peak is the largest single prompt join.

https://docs.vllm.ai/en/latest/design/mm_processing/
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from statistics import median

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts, kv_bytes_per_token
from ...generation.prefix.batch import needs_row_forward
from ...generation.prefix.profiling import profile_prefix
from ...inference import ContinuousBatcher, ContinuousLimits, QueuedImageInfo
from ...models import AutoConfig, AutoModelForImageTextToText
from ..kv.host_planning import _VISION_BYTES, _clock, _validate
from .image_spans import _ORDERS, _requests
from .vision_suffix import _TAILS


_POLICIES = {"private": False, "shared": True}
_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_EMPTY = QueuedImageInfo(0, 0, 0, 0, 0, 0)
_OCCURRENCES = sum(map(len, _ORDERS))


@dataclass(frozen=True)
class _Workload:
    model: torch.nn.Module
    limits: ContinuousLimits
    images: list[torch.Tensor]
    rows: dict[str, list]
    widths: dict[str, int]
    media_bytes: dict[str, int]
    registry_bytes: int
    units: list[int]


def _prepare(family, device, length, steps, page_size, seed, dtype=torch.float32):
    """Use native raw prompts as an independent oracle for padded queue sizes."""
    config = AutoConfig.for_model(family)
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def tokens(n):
        return torch.randint(24, 96, (n,), device="cpu", generator=rng).tolist()

    # LLaVA requires square normalized inputs. Masked models pad both
    # orientations inside a fixed canvas. Pixtral pads to both axis maxima.
    shape = (16, 32)
    if family == "llava":
        shape = (16, 16)
    elif family in ("idefics3", "smolvlm"):
        shape = (8, 16)
    images = [torch.rand(3, *size, device="cpu", generator=rng, dtype=torch.float32)
              for size in (shape, shape[::-1])]
    singles = encode_prompts(config, [[image] for image in images])
    registry_bytes = sum(t.nbytes for prompt in singles for t in prompt.values())
    units = [p["pixel_values"].size(0) if family in ("llama4", "internvl") else 1 for p in singles]

    prefix = tokens(length)
    markers = (i for i in range(24, 96) if i not in config.media_ids)
    rows, widths, media_bytes = {}, {}, {}
    for i, (order, tail) in enumerate(zip(_ORDERS, _TAILS, strict=True)):
        name = f"q{i}"
        parts = [prefix + [next(markers)] + tokens(2 * i)]
        for j, index in enumerate(order):
            parts.extend((index, tokens(tail if j == len(order) - 1 else 2 + i)))
        rows[name] = parts
        raw = [images[p] if isinstance(p, int) else p for p in parts]
        prompt, = encode_prompts(config, [raw])
        widths[name] = prompt["input_ids"].size(1)
        media_bytes[name] = sum(t.nbytes for key, t in prompt.items() if key not in ("input_ids", "attention_mask"))

    capacity = max(widths.values()) + steps
    text = config.text_config
    if capacity > text.max_position_embeddings:
        config = replace(config, text_config=replace(text, max_position_embeddings=capacity))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
    # Set precision before sizing KV. Host image payloads stay in their
    # original dtype so both policies receive byte-identical inputs.
    model.to(device=device, dtype=dtype)

    # Reserve full independent histories before any page sharing.
    count = len(rows)
    pages = count * ((capacity + page_size - 1) // page_size)
    limits = ContinuousLimits(
        max_kv_bytes=pages * page_size * kv_bytes_per_token(model), resident_bytes=0,
        max_active=count, max_waiting=count, max_waiting_bytes=32 << 20,
        max_prefill_tokens=count * max(widths.values()), max_decode_tokens=count * capacity,
    )
    return _Workload(model, limits, images, rows, widths, media_bytes, registry_bytes, units)


def _queue_snapshot(engine, work, registered, shared):
    """Check live ownership before the first step retires waiting readers."""
    waiting = engine.info()
    prepared = engine.prepared_image_info()
    queued = engine.queued_image_info()
    media = sum(work.media_bytes.values())
    # Each token retains one int64 ID and one boolean visibility flag.
    text = 9 * sum(work.widths.values())
    expected = replace(_EMPTY, requests=len(work.rows), references=_OCCURRENCES,
                       images=len(work.images), avoided_bytes=media) if shared else _EMPTY
    if (queued != expected or waiting.waiting != len(work.rows) or waiting.active
            or waiting.waiting_bytes != text + media - expected.avoided_bytes):
        raise AssertionError(f"Unexpected waiting queue accounting: {waiting.waiting_bytes} bytes, {queued}")
    if prepared != replace(registered, uses=_OCCURRENCES):
        raise AssertionError("Unexpected prepared image use during submission")
    return {
        "waiting_bytes": waiting.waiting_bytes, "retained_host_bytes": waiting.waiting_bytes + prepared.tensor_bytes,
        "queued": asdict(queued), "prepared": asdict(prepared),
    }


def _replay(work, options, *, length, steps, measure=False, audit=None):
    """Run one complete replay. Only the untimed audit profiles submissions."""
    engine = ContinuousBatcher(work.model, work.limits, **options)
    device = work.model.embedding.weight.device
    shared = options["share_queued_images"]

    def timed(operation):
        if not measure:
            return operation(), 0.
        start = _clock(device)
        result = operation()
        return result, (_clock(device) - start) * 1000

    def register():
        return [engine.prepare_image(image, namespace="bench") for image in work.images]

    handles, prepare_ms = timed(register)
    registered = engine.prepared_image_info()
    if (registered.images != len(handles) or registered.prepared != len(handles) or registered.uses
            or registered.released or registered.tensor_bytes != work.registry_bytes
            or not 0 < registered.tensor_bytes <= registered.max_bytes == options["max_prepared_image_bytes"]):
        raise AssertionError("Unexpected registered image accounting")
    prompts = {key: [handles[p] if isinstance(p, int) else p.copy() for p in row]
               for key, row in work.rows.items()}

    def submit():
        for name, row in prompts.items():
            engine.submit(name, row, namespace="bench", max_new_tokens=steps + 1, stop_token_ids=())

    if audit is None:
        _, submit_ms = timed(submit)
    else:
        with profile_prefix("cpu") as trace:
            submit()
        submit_ms = 0.
        audit.update(media_assembly_bytes=trace.media_assembly_bytes, media_assembly_peak=trace.media_assembly_peak)
        sizes = work.media_bytes.values()
        expected = (0, 0) if shared else (sum(sizes), max(sizes))
        if (trace.media_assembly_bytes, trace.media_assembly_peak) != expected:
            raise AssertionError(f"Unexpected media assembly for share_queued_images={shared}: {audit}, expected {expected}")

    queue = _queue_snapshot(engine, work, registered, shared)
    first, step_ms = timed(engine.step)
    admission, live = engine.last_step, engine.page_info()
    if engine.info().waiting_bytes or engine.queued_image_info() != _EMPTY:
        raise AssertionError("Expected admission to release all waiting storage and references")
    remaining, decode_ms = timed(lambda: [engine.step() for _ in range(steps)])

    widths = work.widths
    matched = length // live.page_size * live.page_size
    suffixes = len(widths) - 1
    computed = sum(widths.values()) - suffixes * matched
    end, pages, vision = engine.info(), engine.page_info(), engine.vision_info()
    # Some native precision contracts require row-wise suffix execution.
    # It must still reuse exactly the same pages and write only the suffix.
    serial = needs_row_forward(work.model)
    strategy = "shared_pages" if serial else "packed_suffix"
    if (admission.prefill_group != tuple(widths) or admission.prefill_strategy != strategy
            or admission.prefill_tokens != computed or live.borrowed_pages * live.page_size != suffixes * matched
            or live.logical_pages != live.active_pages + live.borrowed_pages
            or pages.cold_forwards != 1 or pages.suffix_batches != int(not serial)
            or pages.suffix_rows != (0 if serial else suffixes)
            or pages.direct_hits != suffixes or pages.copied_columns != computed
            or pages.direct_columns != computed - next(iter(widths.values()))
            or pages.restored_columns or pages.padding_columns):
        raise AssertionError(f"Unexpected page sharing or suffix execution for {strategy}")
    if (not engine.idle or end.completed != len(widths) or end.cancelled or end.waiting_bytes
            or end.active_kv_bytes or end.used_kv_bytes or end.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError("Expected all questions to finish and release KV pages")
    total = sum(work.units[index] for order in _ORDERS for index in order)
    if (vision.misses != sum(work.units) or vision.images != vision.misses
            or vision.batches != (vision.misses if serial else 1)
            or vision.peak_batch_images != (1 if serial else vision.misses)
            or vision.coalesced != work.units[0] or vision.hits != total - vision.misses - vision.coalesced
            or not 0 < vision.tensor_bytes <= vision.max_bytes == _VISION_BYTES):
        raise AssertionError(f"Unexpected projection reuse: {vision}")

    if engine.clear_namespace("bench") or engine.vision_info() != replace(vision, images=0, tensor_bytes=0):
        raise AssertionError("Expected namespace cleanup to release vision projections")
    after = engine.prepared_image_info()
    if after != replace(registered, uses=_OCCURRENCES, images=0, tensor_bytes=0, released=len(handles)):
        raise AssertionError("Expected namespace cleanup to release prepared images")
    batches = [first, *remaining]
    return {
        "prepare_ms": prepare_ms, "submit_ms": submit_ms, "step_ms": step_ms, "decode_ms": decode_ms,
        "total_ms": prepare_ms + submit_ms + step_ms + decode_ms,
        **queue, "prepared_after_clear": asdict(after),
        "prefill_strategy": admission.prefill_strategy, "matched_tokens": matched, "computed_tokens": computed,
        "generated_tokens": sum(map(len, batches)), "completed": end.completed, "cancelled": end.cancelled,
        "first_pages": asdict(live), "end_pages": asdict(pages), "vision": asdict(vision),
        "requests": _requests(batches, widths, matched, steps),
    }


@torch.no_grad()
def benchmark_image_planning(
    family="llama4", *, device="cpu", length=128, steps=3, page_size=7, repeats=3, seed=314,
    dtype="float32",
):
    """Warm both policies, alternate timed runs and verify every replay exactly."""
    device = _validate(family, device, length, steps, page_size, repeats, seed)
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError("Choose float32, float16 or bfloat16")
    if device.type == "cuda" and dtype == "bfloat16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("The requested CUDA device does not support BF16")
    work = _prepare(family, device, length, steps, page_size, seed, _DTYPES[dtype])
    options = dict(decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                   page_size=page_size, plan_on_cpu=True, share_prefix_pages=True, direct_suffix=True,
                   batch_suffix=True, batch_vision=True, vision_cache_bytes=_VISION_BYTES,
                   max_prepared_image_bytes=32 << 20, reuse_image_spans=True)
    settings = {name: dict(options, share_queued_images=shared) for name, shared in _POLICIES.items()}
    reference = _replay(work, settings["private"], length=length, steps=steps)

    def checked(name, **kwargs):
        result = _replay(work, settings[name], length=length, steps=steps, **kwargs)
        for key, expected in reference["requests"].items():
            if result["requests"][key] != expected:
                raise AssertionError(f"Outputs differ for {name} request {key}")
        for key in ("first_pages", "end_pages", "vision", "prepared"):
            if result[key] != reference[key]:
                raise AssertionError(f"Different {key} statistics for {name} queue")
        return result

    checked("shared")
    samples = {name: [] for name in settings}
    order = list(settings)
    for _ in range(repeats):
        for name in order:
            samples[name].append(checked(name, measure=True))
        order.reverse()

    measurements, audit = {}, {}
    for name, items in samples.items():
        audit[name] = {}
        checked(name, audit=audit[name])
        medians = {key: median(item[key] for item in items)
                   for key in ("prepare_ms", "submit_ms", "step_ms", "decode_ms", "total_ms")}
        measurements[name] = {**settings[name], "medians": medians, "samples": items}

    return {
        "schema": "coai.image_planning.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(work.model.embedding.weight.dtype),
        "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "question_length": length, "prompt_tokens": work.widths, "suffixes": list(_TAILS),
        "image_order": {key: list(order) for key, order in zip(work.rows, _ORDERS, strict=True)},
        "images": _OCCURRENCES, "unique_images": len(work.images),
        "image_shapes": [list(image.shape) for image in work.images], "projection_units": work.units,
        "steps": steps, "page_size": page_size,
        "max_position_embeddings": work.model.config.text_config.max_position_embeddings,
        "limits": asdict(work.limits), "bytes_per_token": kv_bytes_per_token(work.model),
        "warmup": 1, "repeats": repeats, "max_logprob_error": dict.fromkeys(settings, 0.),
        "measurements": measurements, "assembly_audit": audit,
    }


def main(argv=None):
    """Emit strict JSON and refuse to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="float32")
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
        result = benchmark_image_planning(**args)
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
