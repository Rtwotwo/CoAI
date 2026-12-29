"""Audit SmolVLM prefix planning against the frozen vision reference.

Both policies pack the same edits and retain the same two projections.
submit_ms covers all four submissions. step_ms covers the first step,
including the parent decode and edit admission. first_step_ms includes
both intervals. elapsed_ms also includes the remaining decode steps.
A separate untimed replay counts explicit ATen tensor copy payloads for
the submit and step intervals. These counters do not measure bus traffic.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

import torch

from coai import SmolVLMForConditionalGeneration
from coai.harness.kv.prefix_planning import TransferProbe
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from . import verify_smolvlm_vision as vision
else:
    import verify_smolvlm_vision as vision


_POLICIES = {"device": False, "host": True}
_TIMINGS = ("submit_ms", "step_ms", "first_step_ms", "elapsed_ms")


def _submit(engine, rows, names):
    for name in names:
        engine.submit(name, rows[name], namespace="colors", max_new_tokens=vision._STEPS, stop_token_ids=())


def _wave(engine, rows, names, device, events, *, probe, plan_on_cpu):
    """Keep dispatcher instrumentation completely outside the timed replays."""
    cuda = device.type == "cuda"
    if probe:
        with TransferProbe() as submit:
            _submit(engine, rows, names)
        with TransferProbe() as step:
            first = engine.step()
        wave = dict(submit=submit.report(), step=step.report())
        if plan_on_cpu and any(wave["submit"].values()):
            raise AssertionError(f"Host planning transferred tensors during submit for {names}: {wave['submit']}")
    else:
        if cuda:
            torch.cuda.synchronize(device)
            initial = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = vision._clock(device)
        _submit(engine, rows, names)
        submitted = vision._clock(device)
        first = engine.step()
        ready = vision._clock(device)
        first_peak = torch.cuda.max_memory_allocated(device) - initial if cuda else None
        wave = dict(submit_ms=1000 * (submitted - start), step_ms=1000 * (ready - submitted),
                    first_step_ms=1000 * (ready - start), first_incremental_peak_bytes=first_peak)

    if [event.request_id for event in first] != ["parent", *names]:
        raise AssertionError("Expected the live parent and all four edits in one admission")
    events.extend(first)
    for _ in range(vision._STEPS - 1):
        events.extend(engine.step())
    if not probe:
        end = vision._clock(device)
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
        wave.update(elapsed_ms=1000 * (end - start), peak_allocated_bytes=peak,
                    incremental_peak_bytes=peak - initial if cuda else None)
    return wave


def _run(model, cases, plan_on_cpu, *, probe=False):
    """Check the same full stream and resource lifecycle on every fresh engine."""
    device = model.embedding.weight.device
    engine = ContinuousBatcher(
        model, ContinuousLimits(64 << 20, max_active=5), page_size=vision._PAGE_SIZE,
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        share_prefix_pages=True, plan_on_cpu=plan_on_cpu, direct_suffix=True, batch_suffix=True,
        batch_vision=True, max_vision_batch_images=8, vision_cache_bytes=vision._CACHE_BYTES,
    )
    rows = {name: vision._row(case) for name, case in cases.items()}
    sample = dict(pool_bytes=engine.pool_bytes)
    try:
        engine.submit("parent", rows["parent"], namespace="colors",
                      max_new_tokens=vision._PARENT_STEPS, stop_token_ids=())
        events = list(engine.step())
        sample["parent_vision"] = previous = asdict(engine.vision_info())
        if previous["images"] or previous["tensor_bytes"] or previous["batches"]:
            raise AssertionError("Expected a text-only parent and an empty vision cache")
        columns = 0
        for index, (phase, names) in enumerate(vision._WAVES.items(), 1):
            wave = _wave(engine, rows, names, device, events, probe=probe, plan_on_cpu=plan_on_cpu)
            pages = asdict(engine.page_info())
            columns += sum(cases[name]["prompt_tokens"] - vision._PREFIX_TOKENS for name in names)
            if (pages["cold_forwards"] != 1 or pages["suffix_batches"] != index
                    or pages["suffix_rows"] != index * len(names) or pages["direct_hits"] != pages["suffix_rows"]
                    or pages["partial_hits"] != pages["direct_hits"] or pages["full_hits"]
                    or pages["direct_columns"] != columns or pages["restored_columns"] or pages["padding_columns"]):
                raise AssertionError(f"Expected one packed suffix batch per wave, got {pages}")
            current = asdict(engine.vision_info())
            delta = vision._vision_delta(previous, current, phase)
            sample[phase] = wave
            if not probe:
                wave.update(pages=pages, vision_delta=delta)
            sample["cold_vision" if phase == "cold" else "vision"] = current
            previous = current
        sample["requests"], sample["max_logprob_error"] = vision._check_outputs(cases, events)
    finally:
        engine.clear_namespace("colors")

    info, pages, cleared = engine.info(), engine.page_info(), engine.vision_info()
    if (not engine.idle or info.completed != len(cases) or info.cancelled or info.waiting_bytes
            or info.active_kv_bytes or info.used_kv_bytes or info.resident_bytes
            or pages.logical_pages or pages.active_pages or pages.borrowed_pages or pages.idle_pages):
        raise AssertionError(f"Unexpected request lifecycle or outstanding pages: {info}, {pages}")
    if cleared.images or cleared.tensor_bytes:
        raise AssertionError("Namespace retained image projections after cleanup")
    if probe:
        return {phase: sample[phase] for phase in vision._WAVES}
    sample.update(released=asdict(info), cleared_vision=asdict(cleared))
    return sample


@torch.no_grad()
def replay(directory, reference, device, repeats):
    """Load one verified FP32 model, warm both policies and alternate their order."""
    vision._validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    cases = reference["cases"]
    results = {name: [] for name in _POLICIES}
    for iteration in range(repeats + 1):
        for name in (results if iteration % 2 else reversed(results)):
            sample = _run(model, cases, _POLICIES[name])
            if iteration:
                results[name].append(sample)

    measurements = {}
    for name, samples in results.items():
        plan_on_cpu = _POLICIES[name]
        summary = dict(plan_on_cpu=plan_on_cpu, batch_vision=True, vision_cache_bytes=vision._CACHE_BYTES,
                       samples=samples, max_logprob_error=max(s["max_logprob_error"] for s in samples),
                       transfers=_run(model, cases, plan_on_cpu, probe=True))
        for phase in vision._WAVES:
            summary[phase] = {"median_" + key: median(s[phase][key] for s in samples) for key in _TIMINGS}
        measurements[name] = summary
    return dict(schema="coai.smolvlm_planning.v1", revision=vision.REVISION, sha256=vision.DIGESTS, dtype="float32",
                torch=str(torch.__version__), device=str(device), parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(device) if model.embedding.weight.is_cuda else None,
                prefix_tokens=vision._PREFIX_TOKENS, waves=vision._WAVES, steps=vision._STEPS,
                parent_steps=vision._PARENT_STEPS, warmup=1, repeats=repeats, measurements=measurements)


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
