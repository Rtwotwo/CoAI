"""Compare raw and prepared CPU images with the offline SmolVLM-256M replay.

Each trial starts a fresh engine with the same live text parent. prepare_ms
covers two prepare_image calls once per prepared trial and is zero for raw.
For each wave, submit_ms covers four submissions and step_ms covers the
first execution. first_step_ms includes both. elapsed_ms ends after the
last decode. total_ms adds preparation and both elapsed times, excluding
fixture construction, parent prefill, validation and namespace cleanup.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

import torch

from coai import SmolVLMForConditionalGeneration
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from . import verify_smolvlm_planning as planning, verify_smolvlm_vision as vision
else:
    import verify_smolvlm_planning as planning
    import verify_smolvlm_vision as vision


_POLICIES = {"raw": False, "prepared": True}


def _options(device, prepared):
    return dict(page_size=vision._PAGE_SIZE, decode_backend="paged_cuda" if device.type == "cuda" else "paged",
                share_prefix_pages=True, plan_on_cpu=True, direct_suffix=True, batch_suffix=True,
                batch_vision=True, max_vision_batch_images=8, vision_cache_bytes=vision._CACHE_BYTES,
                max_prepared_image_bytes=32 << 20 if prepared else 0)


def _rows(engine, cases, device, prepared):
    """Reuse the same two CPU inputs in either policy. Only the image slot changes."""
    pixels = {color: vision._pixels(color) for color in ("red", "blue")}
    images = pixels
    prepare_ms = 0.
    if prepared:
        start = vision._clock(device)
        images = {color: engine.prepare_image(image, namespace="colors") for color, image in pixels.items()}
        prepare_ms = 1000 * (vision._clock(device) - start)
    rows = {"parent": vision._row(cases["parent"])}
    for name, color in vision._COLORS.items():
        case = cases[name]
        rows[name] = [case["left"], images[color], case["right"]]
    return rows, prepare_ms


def _wave(engine, rows, names, device, events):
    """Synchronize at each boundary and check the entire event order after timing."""
    start = vision._clock(device)
    planning._submit(engine, rows, names)
    submitted = vision._clock(device)
    first = engine.step()
    ready = vision._clock(device)
    rest = [engine.step() for _ in range(vision._STEPS - 1)]
    end = vision._clock(device)

    for step in (first, *rest):
        if [event.request_id for event in step] != ["parent", *names]:
            raise AssertionError(f"Expected the live parent and all four edits in order for {names}")
        events.extend(step)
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


def _run(model, cases, prepared):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(model, ContinuousLimits(64 << 20, max_active=5), **_options(device, prepared))
    sample = dict(pool_bytes=engine.pool_bytes)
    try:
        rows, sample["prepare_ms"] = _rows(engine, cases, device, prepared)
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
            sample[phase] = wave = _wave(engine, rows, names, device, events)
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

        sample["total_ms"] = sample["prepare_ms"] + sample["cold"]["elapsed_ms"] + sample["warm"]["elapsed_ms"]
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
    sample.update(released=asdict(info), cleared_vision=asdict(cleared),
                  cleared_prepared=_prepared_info(engine, prepared, edits, cleared=True))
    return sample


def _warmup(model, cases):
    """Compare the full unmasked vocabulary at every prediction before timed trials."""
    logits = {}
    for name in reversed(_POLICIES):
        chunks = []

        def collect(module, inputs, output):
            chunks.append(output.reshape(-1, output.size(-1)).clone())

        with model.lm_head.register_forward_hook(collect):
            _run(model, cases, _POLICIES[name])
        logits[name] = torch.cat(chunks)

    rows = sum(len(case["tokens"]) for case in cases.values())
    if any(values.shape != (rows, model.config.vocab_size) for values in logits.values()):
        raise AssertionError("Expected a full vocabulary distribution for every generated token")
    error = (logits["raw"] - logits["prepared"]).abs().max().item()
    if error != 0:
        raise AssertionError(f"Raw and prepared logits differ by up to {error}")
    return dict(rows=rows, vocab_size=model.config.vocab_size, max_abs_error=error)


def _check_pair(raw, prepared):
    """All observable predictions, projection work and page counters must agree."""
    for key in ("requests", "pool_bytes", "parent_vision", "cold_vision", "vision", "released", "cleared_vision"):
        if raw[key] != prepared[key]:
            raise AssertionError(f"Raw and prepared results differ for {key}")
    for phase in vision._WAVES:
        if raw[phase]["pages"] != prepared[phase]["pages"]:
            raise AssertionError(f"Raw and prepared page counters differ for {phase}")


@torch.no_grad()
def replay(directory, reference, device, repeats):
    """Verify one local FP32 checkpoint, warm both paths and alternate the measured pairs."""
    if repeats < 1:
        raise ValueError("Use positive repeats")
    vision._validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    cases = reference["cases"]
    logits = _warmup(model, cases)
    results = {name: [] for name in _POLICIES}
    for iteration in range(repeats):
        for name in (reversed(results) if iteration % 2 else results):
            results[name].append(_run(model, cases, _POLICIES[name]))
        _check_pair(results["raw"][-1], results["prepared"][-1])

    measurements = {}
    for name, samples in results.items():
        options = _options(model.embedding.weight.device, _POLICIES[name])
        summary = dict(**options, prepared_images=_POLICIES[name], samples=samples,
                       max_logprob_error=max(s["max_logprob_error"] for s in samples),
                       median_prepare_ms=median(s["prepare_ms"] for s in samples),
                       median_total_ms=median(s["total_ms"] for s in samples))
        for phase in vision._WAVES:
            summary[phase] = {"median_" + key: median(s[phase][key] for s in samples) for key in planning._TIMINGS}
        measurements[name] = summary
    return dict(schema="coai.smolvlm_prepared.v1", revision=vision.REVISION, sha256=vision.DIGESTS, dtype="float32",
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
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.output.exists():
        parser.error("Use positive repeats and a new output path")
    torch.set_num_threads(1)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    report = replay(args.checkpoint, reference, args.device, args.repeats)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
