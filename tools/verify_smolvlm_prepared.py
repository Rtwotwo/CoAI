"""Compare raw and prepared CPU images with the offline SmolVLM-256M replay.

Each trial starts a fresh engine with the same live text parent. prepare_ms
covers two prepare_image calls once per prepared trial and is zero for raw.
For each wave, submit_ms covers four submissions and step_ms covers the
first execution. first_step_ms includes both. elapsed_ms ends after the
last decode. total_ms adds preparation and both elapsed times, excluding
fixture construction, parent prefill, validation and namespace cleanup.

With --compare-spans both policies register both images. Only the second
reuses verified image spans. After timing, separate engines audit the
tensor payloads fingerprinted during registration and each submission.
Each policy's fingerprint_bytes.prepare covers both registrations. The
cold and warm entries cover submissions only, with totals by tensor kind
and media bytes per request. Counts exclude token lists, hash headers
and storage padding.

With --compare-queue both policies reuse image spans. The private queue
copies media and the shared queue retains registered images. Separate
untimed runs record queue_bytes.cold and queue_bytes.warm after all four
submissions and before the first step. total_bytes adds waiting_bytes and
prepared_bytes once per snapshot. queued_images reports live references
and avoided copies, which are already excluded from waiting_bytes.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.element_size.html
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

import torch

from coai import SmolVLMForConditionalGeneration
from coai.generation.prefix.profiling import profile_prefix
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from . import verify_smolvlm_planning as planning, verify_smolvlm_vision as vision
else:
    import verify_smolvlm_planning as planning
    import verify_smolvlm_vision as vision


_POLICIES = {"raw": dict(prepared=False), "prepared": dict(prepared=True)}
_SPAN_POLICIES = {"registered": dict(prepared=True, reuse_image_spans=False),
                  "spans": dict(prepared=True, reuse_image_spans=True)}
_QUEUE_POLICIES = {"private": dict(prepared=True, reuse_image_spans=True, share_queued_images=False),
                   "shared": dict(prepared=True, reuse_image_spans=True, share_queued_images=True)}
_MEDIA_KINDS = ("image", "projection", "pixel_mask", "pixel_values", "pixel_attention_mask")


def _options(device, prepared, *, reuse_image_spans=None, share_queued_images=None):
    options = dict(page_size=vision._PAGE_SIZE, decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                   share_prefix_pages=True, plan_on_cpu=True, direct_suffix=True, batch_suffix=True,
                   batch_vision=True, max_vision_batch_images=8, vision_cache_bytes=vision._CACHE_BYTES,
                   max_prepared_image_bytes=32 << 20 if prepared else 0)
    if reuse_image_spans is not None:
        options["reuse_image_spans"] = reuse_image_spans
    if share_queued_images is not None:
        options["share_queued_images"] = share_queued_images
    return options


def _media_bytes(counts):
    return sum(size for kind, size in counts.items() if kind in _MEDIA_KINDS)


def _prepare(engine, pixels):
    return {color: engine.prepare_image(image, namespace="colors") for color, image in pixels.items()}


def _rows(engine, cases, device, prepared, *, audit=None, queue_probe=False):
    """Build the same two CPU inputs outside the preparation timer or trace."""
    pixels = {color: vision._pixels(color) for color in ("red", "blue")}
    images = pixels
    prepare_ms = 0.
    if queue_probe:
        images = _prepare(engine, pixels)
    elif audit is not None:
        with profile_prefix("cpu") as trace:
            images = _prepare(engine, pixels)
        counts = trace.fingerprint_bytes
        audit["prepare"] = dict(by_kind=counts, media_bytes=_media_bytes(counts))
        if not audit["prepare"]["media_bytes"]:
            raise AssertionError("Expected media fingerprints during image registration")
    elif prepared:
        start = vision._clock(device)
        images = _prepare(engine, pixels)
        prepare_ms = 1000 * (vision._clock(device) - start)
    rows = {"parent": vision._row(cases["parent"])}
    for name, color in vision._COLORS.items():
        case = cases[name]
        rows[name] = [case["left"], images[color], case["right"]]
    return rows, prepare_ms


def _audit_submissions(engine, rows, names, reuse_image_spans):
    """Isolate each CPU submission so a single unexpected scan fails the audit."""
    counts = Counter()
    by_request = {}
    for name in names:
        with profile_prefix("cpu") as trace:
            planning._submit(engine, rows, (name,))
        counts.update(trace.fingerprint_bytes)
        size = by_request[name] = _media_bytes(trace.fingerprint_bytes)
        if (reuse_image_spans and size != 0) or (not reuse_image_spans and size <= 0):
            raise AssertionError(f"Unexpected media fingerprint bytes for {name}: {size}, {reuse_image_spans=}")
    return dict(by_kind=dict(counts), media_bytes=sum(by_request.values()), media_bytes_by_request=by_request)


def _audit_queue(engine, cases, names, prepared_bytes, shared):
    """Read the complete waiting wave before execution consumes its tensors."""
    info = engine.info()
    registry = engine.prepared_image_info().tensor_bytes
    queued = asdict(engine.queued_image_info())
    readers = len(names) if shared else 0
    # Each prompt owns an int64 input ID and a boolean mask per token.
    token_bytes = 9 * sum(cases[name]["prompt_tokens"] for name in names)
    if (info.waiting != len(names) or registry != prepared_bytes
            or queued["requests"] != readers or queued["references"] != readers
            or queued["images"] != (2 if shared else 0) or queued["retired_images"] or queued["retired_bytes"]
            or (info.waiting_bytes != token_bytes if shared else info.waiting_bytes <= token_bytes)
            or (queued["avoided_bytes"] <= 0 if shared else queued["avoided_bytes"] != 0)):
        raise AssertionError(f"Unexpected queue accounting for {names}: {info}, {registry=}, {queued}")
    return dict(waiting_bytes=info.waiting_bytes, prepared_bytes=registry,
                total_bytes=info.waiting_bytes + registry, queued_images=queued)


def _collect(events, names, steps):
    for step in steps:
        if [event.request_id for event in step] != ["parent", *names]:
            raise AssertionError(f"Expected the live parent and all four edits in order for {names}")
        events.extend(step)


def _wave(engine, rows, names, device, events):
    """Synchronize at each boundary and check the entire event order after timing."""
    start = vision._clock(device)
    planning._submit(engine, rows, names)
    submitted = vision._clock(device)
    first = engine.step()
    ready = vision._clock(device)
    rest = [engine.step() for _ in range(vision._STEPS - 1)]
    end = vision._clock(device)

    _collect(events, names, (first, *rest))
    return dict(submit_ms=1000 * (submitted - start), step_ms=1000 * (ready - submitted),
                first_step_ms=1000 * (ready - start), elapsed_ms=1000 * (end - start))


def _prepared_info(engine, prepared, uses, *, cleared=False):
    info = engine.prepared_image_info()
    count = 2 if prepared else 0
    live = 0 if cleared else count
    if (info.images != live or info.prepared != count or info.released != count - live
            or info.uses != (uses if prepared else 0)
            or not 0 <= info.tensor_bytes <= info.max_bytes or bool(info.tensor_bytes) != bool(live)):
        raise AssertionError(f"Unexpected prepared image accounting after {uses} edits, cleared={cleared}: {info}")
    return asdict(info)


def _run(model, cases, prepared, *, reuse_image_spans=None, share_queued_images=None, probe=False):
    device = model.embedding.weight.device
    options = _options(device, prepared, reuse_image_spans=reuse_image_spans, share_queued_images=share_queued_images)
    engine = ContinuousBatcher(model, ContinuousLimits(64 << 20, max_active=5), **options)
    sample = dict(pool_bytes=engine.pool_bytes)
    audit = {} if probe else None
    queue_probe = probe and share_queued_images is not None
    try:
        rows, prepare_ms = _rows(engine, cases, device, prepared, audit=audit, queue_probe=queue_probe)
        if probe:
            sample["queue_bytes" if queue_probe else "fingerprint_bytes"] = audit
        else:
            sample["prepare_ms"] = prepare_ms
        sample["initial_prepared"] = _prepared_info(engine, prepared, 0)
        engine.submit("parent", rows["parent"], namespace="colors",
                      max_new_tokens=vision._PARENT_STEPS, stop_token_ids=())
        events = list(engine.step())
        if [event.request_id for event in events] != ["parent"]:
            raise AssertionError("Expected one live parent before the first wave")
        sample["parent_vision"] = previous = asdict(engine.vision_info())
        if previous["images"] or previous["tensor_bytes"] or previous["batches"]:
            raise AssertionError("Expected a text-only parent and an empty vision cache")

        columns = edits = 0
        for index, (phase, names) in enumerate(vision._WAVES.items(), 1):
            if probe:
                if queue_probe:
                    planning._submit(engine, rows, names)
                    audit[phase] = _audit_queue(engine, cases, names, sample["initial_prepared"]["tensor_bytes"],
                                                share_queued_images)
                else:
                    audit[phase] = _audit_submissions(engine, rows, names, reuse_image_spans)
                _collect(events, names, [engine.step() for _ in range(vision._STEPS)])
                wave = {}
            else:
                wave = _wave(engine, rows, names, device, events)
            sample[phase] = wave
            edits += len(names)
            columns += sum(cases[name]["prompt_tokens"] - vision._PREFIX_TOKENS for name in names)
            pages = asdict(engine.page_info())
            if (pages["cold_forwards"] != 1 or pages["suffix_batches"] != index
                    or pages["suffix_rows"] != edits or pages["direct_hits"] != edits
                    or pages["partial_hits"] != edits or pages["full_hits"]
                    or pages["direct_columns"] != columns or pages["restored_columns"] or pages["padding_columns"]):
                raise AssertionError(f"Expected one packed suffix batch per wave, got {pages}")
            current = asdict(engine.vision_info())
            wave.update(pages=pages, vision_delta=vision._vision_delta(previous, current, phase))
            sample["cold_vision" if phase == "cold" else "vision"] = current
            previous = current
            handles = _prepared_info(engine, prepared, edits)
            if handles["tensor_bytes"] != sample["initial_prepared"]["tensor_bytes"]:
                raise AssertionError(f"Prepared image payload changed during {phase}")
            sample["cold_prepared" if phase == "cold" else "prepared"] = handles

        if not probe:
            sample["total_ms"] = prepare_ms + sample["cold"]["elapsed_ms"] + sample["warm"]["elapsed_ms"]
        sample["requests"], sample["max_logprob_error"] = vision._check_outputs(cases, events)
        for event in events:
            last = event.index + 1 == len(cases[event.request_id]["tokens"])
            if event.finish_reason != ("length" if last else None):
                raise AssertionError(f"Unexpected finish reason for {event.request_id} at {event.index}")
    finally:
        engine.clear_namespace("colors")

    info, pages, cleared = engine.info(), engine.page_info(), engine.vision_info()
    if (not engine.idle or info.completed != len(cases) or info.steps != vision._PARENT_STEPS or info.cancelled
            or info.waiting_bytes or info.active_kv_bytes or info.used_kv_bytes or info.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError(f"Unexpected request lifecycle or outstanding pages: {info}, {pages}")
    if asdict(cleared) != dict(sample["vision"], images=0, tensor_bytes=0):
        raise AssertionError(f"Unexpected vision accounting after cleanup: {cleared}")
    if queue_probe and any(asdict(engine.queued_image_info()).values()):
        raise AssertionError("Unexpected queued image accounting after cleanup")
    sample.update(released=asdict(info), cleared_vision=asdict(cleared),
                  cleared_prepared=_prepared_info(engine, prepared, edits, cleared=True))
    return sample


def _warmup(model, cases, policies=_POLICIES):
    """Compare the full unmasked vocabulary at every prediction before timed trials."""
    logits = {}
    for name in reversed(policies):
        chunks = []

        def collect(module, inputs, output):
            chunks.append(output.reshape(-1, output.size(-1)).clone())

        with model.lm_head.register_forward_hook(collect):
            _run(model, cases, **policies[name])
        logits[name] = torch.cat(chunks)

    rows = sum(len(case["tokens"]) for case in cases.values())
    if any(values.shape != (rows, model.config.vocab_size) for values in logits.values()):
        raise AssertionError("Expected a full vocabulary distribution for every generated token")
    first, second = policies
    error = (logits[first] - logits[second]).abs().max().item()
    if error != 0:
        raise AssertionError(f"{first} and {second} logits differ by up to {error}")
    return dict(rows=rows, vocab_size=model.config.vocab_size, max_abs_error=error)


def _check_pair(baseline, candidate):
    """All observable predictions, projection work and page counters must agree."""
    keys = ("requests", "pool_bytes", "parent_vision", "cold_vision", "vision", "released", "cleared_vision")
    if baseline["initial_prepared"]["images"] and candidate["initial_prepared"]["images"]:
        keys += ("initial_prepared", "cold_prepared", "prepared", "cleared_prepared")
    for key in keys:
        if baseline[key] != candidate[key]:
            raise AssertionError(f"Replay results differ for {key}")
    for phase in vision._WAVES:
        if baseline[phase]["pages"] != candidate[phase]["pages"]:
            raise AssertionError(f"Replay page counters differ for {phase}")


@torch.no_grad()
def replay(directory, reference, device, repeats, *, compare_spans=False, compare_queue=False):
    """Verify one local FP32 checkpoint, warm both paths and alternate the measured pairs."""
    if repeats < 1:
        raise ValueError("Use positive repeats")
    if compare_spans and compare_queue:
        raise ValueError("compare_spans and compare_queue are mutually exclusive")
    vision._validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    cases = reference["cases"]
    if compare_queue:
        policies, schema, audit_key = _QUEUE_POLICIES, "coai.smolvlm_prepared_queue.v1", "queue_bytes"
    elif compare_spans:
        policies, schema, audit_key = _SPAN_POLICIES, "coai.smolvlm_prepared_spans.v1", "fingerprint_bytes"
    else:
        policies, schema, audit_key = _POLICIES, "coai.smolvlm_prepared.v1", None
    logits = _warmup(model, cases, policies)
    results = {name: [] for name in policies}
    baseline, candidate = results.values()
    for iteration in range(repeats):
        for name in (reversed(results) if iteration % 2 else results):
            results[name].append(_run(model, cases, **policies[name]))
        _check_pair(baseline[-1], candidate[-1])

    measurements = {}
    for name, samples in results.items():
        options = _options(model.embedding.weight.device, **policies[name])
        summary = dict(**options, prepared_images=policies[name]["prepared"], samples=samples,
                       max_logprob_error=max(s["max_logprob_error"] for s in samples),
                       median_prepare_ms=median(s["prepare_ms"] for s in samples),
                       median_total_ms=median(s["total_ms"] for s in samples))
        for phase in vision._WAVES:
            summary[phase] = {"median_" + key: median(s[phase][key] for s in samples) for key in planning._TIMINGS}
        if audit_key:
            probe = _run(model, cases, **policies[name], probe=True)
            _check_pair(samples[0], probe)
            summary[audit_key] = probe[audit_key]
        measurements[name] = summary
    if compare_queue:
        for phase in vision._WAVES:
            private = measurements["private"]["queue_bytes"][phase]
            shared = measurements["shared"]["queue_bytes"][phase]
            if private["waiting_bytes"] - shared["waiting_bytes"] != shared["queued_images"]["avoided_bytes"]:
                raise AssertionError(f"Unexpected avoided queue bytes for {phase}")
    return dict(schema=schema, revision=vision.REVISION, sha256=vision.DIGESTS, dtype="float32",
                torch=str(torch.__version__), device=str(device), parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(device) if model.embedding.weight.is_cuda else None,
                prefix_tokens=vision._PREFIX_TOKENS, waves=vision._WAVES, steps=vision._STEPS,
                parent_steps=vision._PARENT_STEPS, warmup=1, warmup_logits=logits, repeats=repeats,
                measurements=measurements)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-spans", action="store_true",
                            help="Register both images in both policies and audit image span reuse")
    comparison.add_argument("--compare-queue", action="store_true",
                            help="Reuse image spans in both policies and audit queued image sharing")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.output.exists():
        parser.error("Use positive repeats and a new output path")
    torch.set_num_threads(1)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    options = {key: True for key in ("compare_spans", "compare_queue") if getattr(args, key)}
    report = replay(args.checkpoint, reference, args.device, args.repeats, **options)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
