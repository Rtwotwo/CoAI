"""Measure prefix reuse for multiple answer choices on synthetic visual inputs.

The benchmark runs a correctness gate before timing. It measures a full
evaluation request separately from warm reuse of an existing KV snapshot.
See https://arxiv.org/abs/2511.21631 for Qwen3-VL architecture details.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from ..models import AutoModelForImageTextToText, Qwen3VLConfig, Qwen3VLProcessor
from ..models.vision_language.qwen3_vl import Video
from .multimodal import MultimodalHarness


def _measure(fn, device, warmup, repeats, *, setup=None):
    """Run optional per-trial setup outside synchronized measurement boundaries."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        if setup is not None:
            setup()
        fn()
    durations = []
    peaks = []
    for _ in range(repeats):
        if setup is not None:
            setup()
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        output = fn()
        sync()
        durations.append(1000. * (time.perf_counter() - start))
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        del output
    return dict(milliseconds=durations, median_ms=statistics.median(durations),
                incremental_peak_bytes=max(peaks) if peaks else None)


def benchmark_multimodal(
    *, device="cpu", choices=4, text_length=16, answer_length=8, image_size=32,
    frames=2, chunk_size=4, warmup=1, repeats=3, seed=42,
):
    """Return reproducible geometry, cache accounting, agreement and raw timings.

    CPU timings use the caller's thread settings. CUDA values include host
    synchronization and exclude memory already allocated at each boundary.
    A zero frame count omits the video while keeping the image.
    """
    if (min(choices, text_length, answer_length, image_size, chunk_size, repeats) < 1
            or min(frames, warmup) < 0 or image_size % 8):
        raise ValueError("Use positive dimensions, complete 8-pixel cells and nonnegative warmup and frames")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device")
    rng = torch.Generator().manual_seed(seed)
    config = Qwen3VLConfig()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    processor = Qwen3VLProcessor(config)
    parts = [[1], torch.randn(3, image_size, image_size, generator=rng)]
    if frames:
        parts.append(Video(torch.randn(frames, 3, image_size, image_size, generator=rng)))
    parts.append(torch.randint(2, 120, (text_length,), generator=rng).tolist())
    prompt = processor([parts], device=device)
    candidates = torch.randint(2, 120, (1, choices, answer_length), generator=rng).to(device)
    harness = MultimodalHarness(model, chunk_size=chunk_size)
    report = harness.verify(prompt, candidates)
    result = dict(
        family=config.model_type, synthetic=True, seed=seed, torch=str(torch.__version__),
        device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        threads=torch.get_num_threads(), dtype=str(model.embedding.weight.dtype),
        choices=choices, answer_length=answer_length, text_length=text_length, frames=frames,
        image_size=image_size, chunk_size=chunk_size, warmup=warmup, repeats=repeats,
        agreement=report.to_dict(), timings={},
    )
    if not report.passed:
        return result
    timings = result["timings"]
    timings["teacher_force"] = _measure(lambda: harness.teacher_force(prompt, candidates), device, warmup, repeats)
    timings["prefill"] = _measure(lambda: harness.prepare(prompt), device, warmup, repeats)
    timings["prefill_and_score"] = _measure(
        lambda: harness.score(harness.prepare(prompt), candidates), device, warmup, repeats,
    )
    timings["prefill_and_score_shared"] = _measure(
        lambda: harness.score(harness.prepare(prompt), candidates, shared=True), device, warmup, repeats,
    )
    state = harness.prepare(prompt)
    timings["reuse_shared"] = _measure(
        lambda: harness.score(state, candidates, shared=True), device, warmup, repeats,
    )
    timings["reuse_only"] = _measure(lambda: harness.score(state, candidates), device, warmup, repeats)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    for name, default in (
        ("choices", 4), ("text-length", 16), ("answer-length", 8), ("image-size", 32),
        ("frames", 2), ("chunk-size", 4), ("warmup", 1), ("repeats", 3), ("seed", 42),
    ):
        parser.add_argument("--" + name, default=default, type=int)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    result = benchmark_multimodal(**options)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return int(not result["agreement"]["passed"])
