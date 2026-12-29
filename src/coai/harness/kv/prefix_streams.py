"""Measure immutable prompt reuse across independent text continuations.

CUDA ordering and allocator contracts
https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html

Scoring convention
https://github.com/EleutherAI/lm-evaluation-harness

All paths score the same right-padded choices on the same visual batch.
Only scoring is timed. Cold vision cost, prefix residency and numerical
verification are deliberately separated from this measurement.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ...generation import MultimodalPrefixCache
from ...models import AutoConfig, AutoModelForImageTextToText
from ..stream.live import _PROCESSORS
from ..vlm.multimodal import MultimodalHarness


@torch.no_grad()
def _workload(family, device, seed, batch, choices, width, text_tokens, expert_backend, expert_max_rows=8):
    """Build small local weights and ragged inputs without disturbing caller RNG."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        cfg = AutoConfig.for_model(family)
        if expert_backend == "cuda":
            text = replace(cfg.text_config, expert_backend="cuda", expert_max_rows=expert_max_rows)
            cfg = replace(cfg, text_config=text)
        model = AutoModelForImageTextToText.from_config(cfg).float().eval()
        if family == "mllama":
            # The released architecture initializes the residual gates to
            # zero. Exercise the actual cross-attention route in this probe.
            for name, weight in model.named_parameters():
                if "gate" in name and weight.ndim == 1:
                    weight.fill_(0.4)
        image_width = 32 if family == "llama4" else 16
        images = list(torch.rand(batch, 3, 16, image_width))
        # Reserved symbols differ across model families. An in-vocabulary
        # patch marker must never be mistaken for an ordinary answer word.
        vocabulary = torch.tensor([i for i in range(21, min(100, cfg.vocab_size)) if i not in cfg.media_ids])
        question = vocabulary[torch.randint(len(vocabulary), (batch, text_tokens))]
        rows = [ids[:text_tokens - i % 2].tolist() for i, ids in enumerate(question)]
        answers = vocabulary[torch.randint(len(vocabulary), (batch, choices, width))]
        lengths = torch.randint(1, width + 1, (batch, choices))
        lengths[0] = width
        if batch > 1:
            lengths[1, 0] = 1
        answers.masked_fill_(torch.arange(width) >= lengths[..., None], -100)

    model.to(device)
    processor = _PROCESSORS[family](cfg)
    if family == "paligemma":
        raw = processor(rows, images, device=device)
    elif family in ("gemma3", "loopvl"):
        raw = processor(rows, images=[[x] for x in images], device=device)
    else:
        raw = processor([[x, row] for x, row in zip(images, rows, strict=True)], device=device)
    return model, raw, answers.to(device), lengths.to(device)


def _prepare(harness, prompt, streams):
    """Populate a different stream's trie, then require a complete resident hit."""
    model = harness.model
    if not callable(getattr(model, "plan_prefix", None)):
        return harness.prepare(prompt)
    store = MultimodalPrefixCache(model, max_bytes=64 << 20, block_size=8)

    def populate():
        store.prefill(prompt, namespace="paired")

    if streams:
        # Only make the setup tensors ready here. The prefix store must
        # supply its own ordering from producer back to the calling stream.
        writer = streams[0]
        writer.wait_stream(torch.cuda.current_stream(prompt["input_ids"].device))
        with torch.cuda.stream(writer):
            populate()
    else:
        populate()
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="paired")
    if prefix.reuse.matched_tokens != prefix.reuse.valid_tokens:
        raise AssertionError("Expected a full cross-request hit before timing")
    # Returned snapshots must outlive the trie that produced them.
    store.clear()
    return prefix


def _check(scores, reference):
    torch.testing.assert_close(scores.lengths, reference.lengths)
    torch.testing.assert_close(scores.log_probs, reference.log_probs, atol=2e-5, rtol=3e-5)
    if not torch.equal(scores.best(), reference.best()):
        raise AssertionError("Candidate order changed the winning answer")
    return (scores.log_probs - reference.log_probs).abs().max().item()


def _sample(run, device, reference):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    scores = run()
    if cuda:
        torch.cuda.synchronize(device)
    duration = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) - before if cuda else None
    return {"ms": duration, "incremental_bytes": peak, "max_error": _check(scores, reference)}


@torch.inference_mode(False)
@torch.no_grad()
def benchmark_prefix_streams(
    family="llama4", *, device="cpu", streams=None, batch=2, choices=4,
    width=4, text_tokens=12, repeats=3, seed=596, expert_backend="eager", expert_max_rows=8,
):
    """Compare row selection, serial reads and side-stream reads of one prefix.

    A candidate column contains one continuation per image. CPU always uses
    zero side streams. CUDA defaults to at most two and accepts explicit
    zero for a serial comparison. Use a dedicated process because peak
    CUDA memory counters are reset for each timed sample.
    """
    if family not in _PROCESSORS:
        raise ValueError("Unknown live model family")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device")
    bounds = ((batch, 1, 8), (choices, 1, 32), (width, 1, 32), (text_tokens, 2, 256),
              (repeats, 1, 1000), (seed, 0, 2**63 - 1))
    if any(type(value) is not int or not low <= value <= high for value, low, high in bounds):
        raise ValueError("Invalid workload dimensions, repeat count or seed")
    cuda = device.type == "cuda"
    if streams is None:
        streams = min(choices, 2) if cuda else 0
    if type(streams) is not int or not 0 <= streams <= min(choices, 8) or streams and not cuda:
        raise ValueError("Use zero streams on CPU or up to eight CUDA streams bounded by the choice count")
    if expert_backend not in ("eager", "cuda") or (
        expert_backend == "cuda" and (not cuda or torch.version.hip or family != "llama4")
    ):
        raise ValueError("CUDA expert selection requires Llama 4 on NVIDIA CUDA")
    if type(expert_max_rows) is not int or expert_max_rows < 1 or (
        expert_max_rows != 8 and expert_backend != "cuda"
    ):
        raise ValueError("A nondefault positive expert_max_rows requires CUDA expert decoding")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with torch.autocast(device.type, enabled=False):
        return _measure(family, device, seed, batch, choices, width, text_tokens, streams,
                        repeats, expert_backend, expert_max_rows)


def _measure(family, device, seed, batch, choices, width, text_tokens, streams,
             repeats, expert_backend, expert_max_rows):
    model, prompt, answers, lengths = _workload(
        family, device, seed, batch, choices, width, text_tokens, expert_backend, expert_max_rows,
    )
    device = answers.device
    cuda = device.type == "cuda"
    workers = tuple(torch.cuda.Stream(device=device) for _ in range(streams))
    harness = MultimodalHarness(model, chunk_size=batch)
    prefix = _prepare(harness, prompt, workers)
    reference = harness.teacher_force(prompt, answers, lengths)
    if not torch.isfinite(reference.log_probs).all():
        raise FloatingPointError("Full teacher forcing produced a non-finite score")
    runs = {
        "fork": lambda: harness.score(prefix, answers, lengths),
        "borrow": lambda: harness.score_borrowed(prefix, answers, lengths),
    }
    if workers:
        runs["side_streams"] = lambda: harness.score_borrowed(prefix, answers, lengths, streams=workers)
    # Warm all policies, validate every sample and rotate which path runs first.
    records = {}
    for name, run in runs.items():
        records[name] = {"warmup_max_error": _check(run(), reference), "samples": []}
    for iteration in range(repeats):
        order = list(runs)
        start = iteration % len(order)
        for name in order[start:] + order[:start]:
            records[name]["samples"].append(_sample(runs[name], device, reference))
    for record in records.values():
        samples = record["samples"]
        record["median_ms"] = median(item["ms"] for item in samples)
        record["peak_increment_bytes"] = max(item["incremental_bytes"] for item in samples) if cuda else None
    return {
        "schema": "coai.prefix_streams.v1", "family": family, "weights": "tiny random float32",
        "device": str(device), "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "seed": seed, "streams": streams, "batch": batch, "choices": choices, "width": width,
        "text_tokens": text_tokens, "expert_backend": expert_backend, "repeats": repeats,
        "expert_max_rows": expert_max_rows if expert_backend == "cuda" else None,
        "active_tokens": int(lengths.sum()), "winners": reference.best().tolist(),
        "prefix": asdict(prefix.statistics), "kv_bytes": prefix.statistics.kv_bytes,
        "resident_hit": prefix.reuse is not None, "measurements": records,
    }


def main(argv=None):
    """Run a single family and optionally save an exclusive JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(_PROCESSORS), default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--streams", type=int)
    parser.add_argument("--expert-backend", choices=("eager", "cuda"), default="eager")
    parser.add_argument("--expert-max-rows", type=int, default=8)
    for name, default in (("batch", 2), ("choices", 4), ("width", 4), ("text-tokens", 12),
                          ("repeats", 3), ("seed", 596)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output file")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark_prefix_streams(**options)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(result, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as file:
            file.write(data + "\n")
    print(data)
    return 0
